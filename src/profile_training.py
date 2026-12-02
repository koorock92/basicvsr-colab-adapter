"""以相同八個 clips 測量 BasicVSR；不改動正式 checkpoint 或資料游標。"""

import argparse
import copy
import json
from pathlib import Path
import statistics
import time

import torch
from torch.utils.data import DataLoader, Subset

from paired_data import PairedShard, shuffled_order


def load_samples(args, config, state):
    """只讀已在 /content 的 shard，不在測速期間重新搬 Drive 資料。"""
    manifest = json.loads((Path(args.shards) / "manifest.json").read_text())
    epoch, position, offset = state["cursor"]
    order = shuffled_order(len(manifest["train_shards"]), config["seed"], epoch)
    name = manifest["train_shards"][order[position]]["name"]
    shard = Path(args.cache) / name
    if not (shard / "READY.json").is_file():
        raise RuntimeError(f"Profile requires an already cached shard: {shard}")

    dataset = PairedShard(
        shard,
        args.lr,
        epoch,
        position,
        config["seed"],
        offset,
        config["gt_size"],
        config["flip_sequence"],
    )
    loader = DataLoader(
        Subset(dataset, range(min(32, len(dataset)))),
        batch_size=None,
        num_workers=args.workers,
        pin_memory=True,
        **({"prefetch_factor": 4} if args.workers else {}),
    )
    samples = []
    waits = []
    iterator = iter(loader)
    for _ in range(min(32, len(dataset))):
        started = time.perf_counter()
        row = next(iterator)
        waits.append(time.perf_counter() - started)
        if len(samples) < config["effective_batch"]:
            samples.append(row)
    dataset.close()
    del iterator, loader
    print(
        "DATA_PROFILE "
        + json.dumps(
            {
                "workers": args.workers,
                "decoder": "pillow",
                "samples": len(waits),
                "first_sample_seconds": waits[0],
                "steady_seconds_per_clip": statistics.mean(waits[8:]),
                "eight_clip_wait_seconds": statistics.mean(waits[8:]) * 8,
            }
        ),
        flush=True,
    )
    return samples


def measure_candidate(args, config, state, samples, microbatch, train_flow=False):
    from basicsr.archs.basicvsr_arch import BasicVSR
    from basicsr.losses.basic_loss import CharbonnierLoss

    # 每個候選從完全相同的權重與 optimizer 狀態開始。
    torch.cuda.empty_cache()
    model = BasicVSR(config["num_feat"], config["num_block"]).cuda()
    model.load_state_dict(state["params"])
    ema = copy.deepcopy(model).eval()
    for parameter in ema.parameters():
        parameter.requires_grad_(False)
    normal = [p for name, p in model.named_parameters() if "spynet" not in name]
    flow = [p for name, p in model.named_parameters() if "spynet" in name]
    for parameter in flow:
        parameter.requires_grad_(train_flow)
    optimizer = torch.optim.Adam(
        [{"params": normal}, {"params": flow}], lr=config["lr"], betas=config["betas"]
    )
    optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
    criterion = CharbonnierLoss(loss_weight=1, reduction="mean")
    torch.cuda.reset_peak_memory_stats()
    timings = []
    losses = []
    try:
        for trial in range(args.warmup + args.steps):
            torch.cuda.synchronize()
            started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            gpu_events = []
            stacking_seconds = 0.0
            total_loss = 0.0
            for start in range(0, len(samples), microbatch):
                rows = samples[start : start + microbatch]
                stack_started = time.perf_counter()
                lq = torch.stack([row["lq"] for row in rows])
                gt = torch.stack([row["gt"] for row in rows])
                stacking_seconds += time.perf_counter() - stack_started
                transfer_start, compute_start, compute_end = [
                    torch.cuda.Event(enable_timing=True) for _ in range(3)
                ]
                transfer_start.record()
                lq, gt = lq.cuda(), gt.cuda()
                compute_start.record()
                loss = criterion(model(lq), gt) * (len(rows) / len(samples))
                loss.backward()
                compute_end.record()
                total_loss += loss.detach().item()
                gpu_events.append((transfer_start, compute_start, compute_end))
                del lq, gt, loss
            if not torch.stack(
                [
                    torch.isfinite(p.grad).all()
                    for p in model.parameters()
                    if p.grad is not None
                ]
            ).all():
                raise RuntimeError("Non-finite profile gradients")
            optimizer.step()
            with torch.no_grad():
                for target, source in zip(ema.parameters(), model.parameters()):
                    target.mul_(config["ema_decay"]).add_(
                        source, alpha=1 - config["ema_decay"]
                    )
            torch.cuda.synchronize()
            row = {
                "seconds": time.perf_counter() - started,
                "stacking_seconds": stacking_seconds,
                "transfer_gpu_seconds": sum(a.elapsed_time(b) for a, b, c in gpu_events)
                / 1000,
                "forward_backward_gpu_seconds": sum(
                    b.elapsed_time(c) for a, b, c in gpu_events
                )
                / 1000,
            }
            if trial >= args.warmup:
                timings.append(row)
                losses.append(total_loss)
            print(
                f"PROFILE_PROGRESS microbatch={microbatch} flow={train_flow} "
                f'trial={trial+1}/{args.warmup+args.steps} seconds={row["seconds"]:.3f}',
                flush=True,
            )
        result = {
            "microbatch": microbatch,
            "flow_trainable": train_flow,
            "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
            "losses": losses,
            **{key: statistics.mean(row[key] for row in timings) for key in timings[0]},
        }
        print("COMPUTE_PROFILE " + json.dumps(result), flush=True)
        return result
    finally:
        del model, ema, optimizer
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    for name in ("config", "checkpoint", "shards", "cache", "lr", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("This profiling run requires the allocated T4")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = json.loads(Path(args.config).read_text())
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    samples = load_samples(args, config, state)
    results = []
    for microbatch in (1, 2, 4):
        try:
            results.append(measure_candidate(args, config, state, samples, microbatch))
        except torch.cuda.OutOfMemoryError:
            print(f"PROFILE_OOM microbatch={microbatch}", flush=True)
            torch.cuda.empty_cache()
    best = min(results, key=lambda row: row["seconds"])
    # 第 5000 步後會解凍 SPyNet，也檢查這個階段的顯存。
    flow_check = measure_candidate(
        args, config, state, samples, best["microbatch"], True
    )
    report = {
        "gpu": torch.cuda.get_device_name(0),
        "checkpoint_update": state["update"],
        "effective_batch": config["effective_batch"],
        "precision": config["precision"],
        "candidates": results,
        "flow_check": flow_check,
        "recommended_microbatch": best["microbatch"],
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2))
    print("PROFILE_SAVED " + str(args.output), flush=True)


if __name__ == "__main__":
    main()
