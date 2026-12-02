"""Official BasicVSR modules with explicit accumulation, staged sampling, resume.

Updates are optimizer steps, not microbatches. Data cursors commit only at update
boundaries. This adapter uses its own full checkpoint schema, not BasicSR .state.
"""

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from paired_data import PairedShard, shuffled_order
from staging import Stager, save_checkpoint
from precision import check_precision_branch, keep_spynet_fp32
from performance_options import reuse_mirrored_flow, compile_trunks
from validation_history import (
    empty as empty_history,
    record as record_validation,
    recover as recover_validation,
)


def sample_stream(
    shards, lr, manifest, cache, cursor, config, workers, prefetch_ahead=2
):
    # 只等待目前要讀的 shard；後面兩份使用背景執行緒搬移。
    stage = Stager(shards, cache)
    epoch, position, offset = cursor
    try:
        while True:
            order = shuffled_order(len(manifest["train_shards"]), config["seed"], epoch)
            if position == len(order):
                epoch, position, offset = epoch + 1, 0, 0
                continue
            name = manifest["train_shards"][order[position]]["name"]
            with stage.lock:
                stage.protected = {name}
            hr = stage.get(name)
            for ahead in range(1, prefetch_ahead + 1):
                if position + ahead < len(order):
                    stage.prefetch(
                        manifest["train_shards"][order[position + ahead]]["name"]
                    )
            dataset = PairedShard(
                hr,
                lr,
                epoch,
                position,
                config["seed"],
                offset,
                config["gt_size"],
                config["flip_sequence"],
            )
            g = torch.Generator().manual_seed(config["seed"] + epoch * 1000 + position)
            loader = DataLoader(
                dataset,
                batch_size=None,
                num_workers=workers,
                pin_memory=True,
                generator=g,
                **(
                    {"prefetch_factor": 4, "persistent_workers": True}
                    if workers
                    else {}
                ),
            )
            try:
                for row in loader:
                    yield row
            finally:
                del loader
                dataset.close()
            position, offset = position + 1, 0
    finally:
        stage.close()


def microbatches(stream, count, size):
    done = 0
    while done < count:
        rows = [next(stream) for _ in range(min(size, count - done))]
        done += len(rows)
        yield (
            torch.stack([r["lq"] for r in rows]),
            torch.stack([r["gt"] for r in rows]),
            tuple(int(v) for v in rows[-1]["cursor"]),
            len(rows),
        )


def update_lr(optimizer, update, config):
    # BasicSR advances schedulers only when current_iter > 1.
    ratio = (1 + math.cos(math.pi * (update - 1) / config["total_updates"])) / 2
    for group, multiplier in zip(optimizer.param_groups, [1, config["flow_lr_mul"]]):
        base = config["lr"] * multiplier
        group["lr"] = config["eta_min"] + (base - config["eta_min"]) * ratio


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--shards", required=True)
    p.add_argument("--lr", required=True, help="Already-staged local LR LMDB")
    p.add_argument("--cache", default="/content/basicvsr_cache/hr")
    p.add_argument("--vid4", required=True)
    p.add_argument("--spynet", required=True)
    p.add_argument("--output", required=True)
    # T4 實測：每次 4 clips、累積 2 次，effective batch 仍為 8。
    p.add_argument("--microbatch", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--stop-after", type=int, default=300)
    resume_options = p.add_mutually_exclusive_group()
    resume_options.add_argument("--resume", action="store_true")
    resume_options.add_argument(
        "--initialize-from",
        help="Create a separate precision branch from a complete checkpoint",
    )
    p.add_argument("--cudnn-benchmark", action="store_true")
    p.add_argument("--reuse-mirror-flow", action="store_true")
    p.add_argument("--channels-last", action="store_true")
    p.add_argument("--compile-trunks", action="store_true")
    p.add_argument(
        "--allow-crop-change",
        action="store_true",
        help="Explicitly initialize a separate crop experiment",
    )
    p.add_argument(
        "--amp-flow",
        action="store_true",
        help="Allow SPyNet convolutions to use AMP too",
    )
    p.add_argument("--require-t4", action="store_true")
    p.add_argument("--validate-at-end", action="store_true")
    p.add_argument(
        "--save-every", type=int, default=100, help="Operational checkpoint cadence"
    )
    a = p.parse_args()
    if a.save_every < 1:
        raise ValueError("save-every must be positive")
    if a.microbatch < 1 or 8 % a.microbatch:
        raise ValueError("microbatch must divide effective batch 8")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if a.require_t4 and "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("This test is restricted to T4")
    for path in (a.lr, a.cache, a.vid4):
        if "/drive/" in str(Path(path).resolve()).replace("\\", "/"):
            raise ValueError(f"Training inputs must be staged locally: {path}")
    config = json.loads(Path(a.config).read_text())
    manifest_bytes = (Path(a.shards) / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if sum(s["samples"] for s in manifest["train_shards"]) != 64612:
        raise ValueError("Expected all 64612 training clips")
    if config["precision"] not in ("fp32", "amp"):
        raise ValueError("Precision must be fp32 or amp")
    use_amp = config["precision"] == "amp"
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=True)
    from basicsr.archs.basicvsr_arch import BasicVSR
    from basicsr.losses.basic_loss import CharbonnierLoss
    from evaluate import evaluate
    import basicsr

    source = Path(basicsr.__file__).resolve().parents[1]
    actual = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != config["basicsr_commit"]:
        raise ValueError(f"BasicSR version mismatch: {actual}")
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    torch.backends.cudnn.benchmark = a.cudnn_benchmark
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = BasicVSR(config["num_feat"], config["num_block"], a.spynet).cuda()
    if a.channels_last:
        model.to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval()
    if use_amp and not a.amp_flow:
        keep_spynet_fp32(model)
    if a.reuse_mirror_flow:
        reuse_mirrored_flow(model)
    if a.compile_trunks:
        compile_trunks(model)
    for v in ema.parameters():
        v.requires_grad_(False)
    normal = [v for k, v in model.named_parameters() if "spynet" not in k]
    flow = [v for k, v in model.named_parameters() if "spynet" in k]
    optimizer = torch.optim.Adam(
        [{"params": normal}, {"params": flow}],
        lr=config["lr"],
        betas=config["betas"],
        weight_decay=0,
    )
    criterion = CharbonnierLoss(loss_weight=1, reduction="mean")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp, init_scale=1024)
    identity = {
        "config": config,
        "hr_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "lr_preparation": json.loads((Path(a.lr) / "preparation.json").read_text()),
        "lr_checksum": json.loads((Path(a.lr) / "verified.json").read_text()),
    }
    last = output / "checkpoints/last.pt"
    cursor, update, best = (1, 0, 0), 0, -float("inf")
    training_seconds = 0.0
    history = empty_history()
    initialized_from = None
    if a.initialize_from and last.exists():
        raise RuntimeError("Precision branch already exists; use --resume")
    if a.resume or a.initialize_from:
        # 續訓會恢復 optimizer 與資料位置，不是只載入模型權重。
        state_path = last if a.resume else Path(a.initialize_from)
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if a.initialize_from:
            check_precision_branch(state["identity"], identity, a.allow_crop_change)
            initialized_from = {
                "checkpoint": str(state_path),
                "update": state["update"],
                "precision": state["identity"]["config"]["precision"],
                "source_gt_size": state["identity"]["config"]["gt_size"],
                "target_gt_size": config["gt_size"],
            }
            save_checkpoint(output / "checkpoints/source_state.pt", state)
        elif state["identity"] != identity:
            raise ValueError("Resume config/data identity mismatch")
        else:
            initialized_from = state.get("initialized_from")
        model.load_state_dict(state["params"])
        ema.load_state_dict(state["params_ema"])
        optimizer.load_state_dict(state["optimizer"])
        update, cursor, best = (
            state["update"],
            tuple(state["cursor"]),
            state["best_psnr"],
        )
        training_seconds = state.get("training_seconds", 0.0)
        if use_amp and a.resume:
            scaler.load_state_dict(state["amp_scaler"])
        elif use_amp and state.get("amp_scaler"):
            scaler.load_state_dict(state["amp_scaler"])
        history = state.get("validation_history") or recover_validation(
            state_path.parent.parent / "evaluation", update, best
        )
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        print(f"RESUMED update={update} cursor={cursor}", flush=True)
    elif last.exists():
        raise RuntimeError("Existing run: use --resume, never overwrite")
    (output / "config").mkdir(exist_ok=True)
    (output / "config/baseline.json").write_text(json.dumps(config, indent=2))
    environment = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "microbatch": a.microbatch,
        "precision": config["precision"],
        "spynet_precision": "amp" if use_amp and a.amp_flow else "fp32",
        "reuse_mirror_flow": a.reuse_mirror_flow,
        "channels_last": a.channels_last,
        "compile_trunks": a.compile_trunks,
        "cudnn_benchmark": a.cudnn_benchmark,
        "workers": a.workers,
        "prefetch_factor": 4,
        "shard_prefetch_ahead": 2,
        "shard_prefetch_mib_s": 0,
        "save_every": a.save_every,
        "basicsr_commit": actual,
        "adapter_commit": subprocess.check_output(
            [
                "git",
                "-C",
                str(Path(__file__).resolve().parents[1]),
                "rev-parse",
                "HEAD",
            ],
            text=True,
        ).strip(),
    }
    (output / f"config/environment_at_{update}.json").write_text(
        json.dumps(environment, indent=2)
    )
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (output / f"config/pip_freeze_at_{update}.txt").write_text(freeze)
    stop = [False]
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.__setitem__(0, True))
    stream = sample_stream(a.shards, a.lr, manifest, a.cache, cursor, config, a.workers)

    def payload():
        # last.pt 與兩種 best.pt 都使用同一份完整續訓格式。
        return {
            "schema": 1,
            "params": model.state_dict(),
            "params_ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "update": update,
            "cursor": cursor,
            "best_psnr": best,
            "identity": identity,
            "environment": environment,
            "best_ssim": history["best_ssim"],
            "validation_history": history,
            "training_seconds": training_seconds,
            "amp_scaler": scaler.state_dict(),
            "initialized_from": initialized_from,
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
        }

    target = min(config["total_updates"], update + a.stop_after)
    if a.resume or a.initialize_from:
        for key in ("psnr", "ssim"):
            path = output / f"checkpoints/best_{key}.pt"
            if history["best_" + key + "_update"] == update and not path.exists():
                save_checkpoint(path, payload())
    print(
        "RUN_START "
        + json.dumps(
            {
                "update": update,
                "target": target,
                "total_updates": config["total_updates"],
                "best_psnr": history["best_psnr"],
                "best_ssim": history["best_ssim"],
                "last_validation": history["last_validation"],
                "checkpoint": update if a.resume or a.initialize_from else 0,
                "precision": config["precision"],
            }
        ),
        flush=True,
    )
    torch.cuda.reset_peak_memory_stats()
    writer = SummaryWriter(str(output / "tensorboard"), purge_step=update + 1)
    run_start_update, run_training_seconds = update, 0.0
    progress = tqdm(
        total=target,
        initial=update,
        desc="BasicVSR session updates",
        file=sys.stdout,
        mininterval=5,
        dynamic_ncols=True,
    )
    with (output / "metrics.jsonl").open("a", buffering=1) as log:
        last_saved = False
        try:
            while update < target and not stop[0]:
                last_saved = False
                started = time.monotonic()
                next_update = update + 1
                for param in flow:
                    param.requires_grad_(next_update >= config["fix_flow"])
                update_lr(optimizer, next_update, config)
                # AMP 溢位時重試同一批資料，不前移游標，也不虛增更新步數。
                rows = [next(stream) for _ in range(config["effective_batch"])]
                for amp_retry in range(8):
                    optimizer.zero_grad(set_to_none=True)
                    loss_value = 0
                    for lq, gt, next_cursor, count in microbatches(
                        iter(rows), config["effective_batch"], a.microbatch
                    ):
                        lq, gt = lq.cuda(), gt.cuda()
                        with torch.cuda.amp.autocast(enabled=use_amp):
                            prediction = model(lq)
                        # Charbonnier loss 使用 FP32，保留小數值的穩定性。
                        loss = criterion(prediction.float(), gt) * (
                            count / config["effective_batch"]
                        )
                        if not torch.isfinite(loss):
                            save_checkpoint(last, payload())
                            raise RuntimeError("Non-finite loss; update not committed")
                        scaler.scale(loss).backward()
                        loss_value += loss.detach().item()
                        del lq, gt, loss, prediction
                    scaler.unscale_(optimizer)
                    finite_gradients = torch.stack(
                        [
                            torch.isfinite(parameter.grad).all()
                            for parameter in model.parameters()
                            if parameter.grad is not None
                        ]
                    ).all()
                    if finite_gradients:
                        scaler.step(optimizer)
                        scaler.update()
                        break
                    if not use_amp:
                        save_checkpoint(last, payload())
                        raise RuntimeError("Non-finite gradients; update not committed")
                    # GradScaler 偵測到溢位會跳過 optimizer.step 並降低 scale。
                    scaler.step(optimizer)
                    scaler.update()
                    tqdm.write(
                        f"AMP_RETRY update={next_update} retry={amp_retry+1} scale={scaler.get_scale()}"
                    )
                else:
                    save_checkpoint(last, payload())
                    raise RuntimeError("AMP remained unstable after eight retries")
                update, cursor = next_update, next_cursor
                with torch.no_grad():
                    for target_param, source_param in zip(
                        ema.parameters(), model.parameters()
                    ):
                        target_param.mul_(config["ema_decay"]).add_(
                            source_param, alpha=1 - config["ema_decay"]
                        )
                torch.cuda.synchronize()
                record = {
                    "event": "train",
                    "update": update,
                    "loss": loss_value,
                    "seconds": time.monotonic() - started,
                    "lr": optimizer.param_groups[0]["lr"],
                    "cursor": cursor,
                    "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                    "precision": config["precision"],
                    "microbatch": a.microbatch,
                    "amp_scale": scaler.get_scale() if use_amp else None,
                    "amp_retries": amp_retry,
                }
                training_seconds += record["seconds"]
                run_training_seconds += record["seconds"]
                mean_seconds = run_training_seconds / (update - run_start_update)
                record.update(
                    training_seconds=training_seconds,
                    session_eta_seconds=mean_seconds * (target - update),
                    full_eta_seconds=mean_seconds * (config["total_updates"] - update),
                )
                log.write(json.dumps(record) + "\n")
                for key in ("loss", "lr", "seconds", "peak_gib"):
                    writer.add_scalar("train/" + key, record[key], update)
                progress.set_postfix(
                    loss=f"{loss_value:.5f}", lr=f'{record["lr"]:.2e}', refresh=False
                )
                progress.update(1)
                if update == 1 or update % 10 == 0 or update == target:
                    tqdm.write("TRAIN " + json.dumps(record), file=sys.stdout)
                # Match official VideoRecurrentModel: validation uses raw net_g.
                if update % config["validate_every"] == 0 or (
                    a.validate_at_end and update == target
                ):
                    # PSNR / SSIM 只在完整 Vid4 驗證後更新，不用訓練 loss 推估。
                    # Save before validation so validation OOM cannot lose updates.
                    save_checkpoint(last, payload())
                    result = evaluate(model, a.vid4)
                    improved = record_validation(history, result, update)
                    best = history["best_psnr"]
                    validation = {
                        "event": "validation",
                        "update": update,
                        "dataset": "Vid4",
                        "weights": "params",
                        **result,
                    }
                    log.write(json.dumps(validation) + "\n")
                    for key in ("psnr", "ssim"):
                        writer.add_scalar("validation/Vid4/" + key, result[key], update)
                    for seq, metrics in result["sequences"].items():
                        for key in ("psnr", "ssim"):
                            writer.add_scalar(
                                "validation/Vid4/" + seq + "/" + key,
                                metrics[key],
                                update,
                            )
                    writer.flush()
                    progress.set_postfix(
                        loss=f"{loss_value:.5f}",
                        psnr=f'{result["psnr"]:.3f}',
                        ssim=f'{result["ssim"]:.4f}',
                    )
                    tqdm.write("VALIDATION " + json.dumps(validation), file=sys.stdout)
                    folder = output / "evaluation"
                    folder.mkdir(exist_ok=True)
                    (folder / f"vid4_{update}_params.json").write_text(
                        json.dumps(result, indent=2)
                    )
                    for key in ("psnr", "ssim"):
                        if improved[key]:
                            save_checkpoint(
                                output / f"checkpoints/best_{key}.pt", payload()
                            )
                    save_checkpoint(last, payload())
                    last_saved = True
                if (
                    update == 1
                    or update == run_start_update + 1
                    or update % a.save_every == 0
                    or update == target
                    or stop[0]
                ) and not last_saved:
                    save_checkpoint(last, payload())
                    last_saved = True
                if update % 5000 == 0:
                    save_checkpoint(
                        output / f"checkpoints/update_{update}.pt", payload()
                    )
            if update and (stop[0] or update == target) and not last_saved:
                save_checkpoint(last, payload())
        finally:
            progress.close()
            writer.close()
            stream.close()
    print(f"RUN_COMPLETE update={update} checkpoint={last}", flush=True)


if __name__ == "__main__":
    main()
