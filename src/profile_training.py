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


def measure_candidate(
    args,
    config,
    state,
    samples,
    microbatch,
    train_flow=False,
    amp=False,
    autotune=False,
    validate=False,
    reuse_flow=False,
    amp_flow=False,
    channels_last=False,
    operator_trace=None,
    compiled_trunks=False,
):
    from basicsr.archs.basicvsr_arch import BasicVSR
    from basicsr.losses.basic_loss import CharbonnierLoss

    # 每個候選從完全相同的權重與 optimizer 狀態開始。
    torch.cuda.empty_cache()
    torch.backends.cudnn.benchmark = autotune
    model = BasicVSR(config["num_feat"], config["num_block"]).cuda()
    model.load_state_dict(state["params"])
    if channels_last:
        model.to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval()
    if amp and not amp_flow:
        from precision import keep_spynet_fp32

        keep_spynet_fp32(model)
    if reuse_flow:
        from performance_options import reuse_mirrored_flow

        reuse_mirrored_flow(model)
    if compiled_trunks:
        from performance_options import compile_trunks

        compile_trunks(model)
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
    scaler = torch.cuda.amp.GradScaler(enabled=amp, init_scale=1024)
    torch.cuda.reset_peak_memory_stats()
    timings = []
    losses = []
    flow_events = []

    def flow_started(module, inputs):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        flow_events.append([event, None])

    def flow_finished(module, inputs, output):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        flow_events[-1][1] = event

    model.spynet.register_forward_pre_hook(flow_started)
    model.spynet.register_forward_hook(flow_finished)
    try:
        total_trials = args.warmup + args.steps + int(operator_trace is not None)
        for trial in range(total_trials):
            flow_events.clear()
            operator_trial = operator_trace is not None and trial == total_trials - 1
            if operator_trial:
                profiler = torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ],
                    record_shapes=True,
                )
                profiler.start()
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
                with torch.cuda.amp.autocast(enabled=amp):
                    prediction = model(lq)
                # Charbonnier 的 eps 很小，loss 保留 FP32，避免半精度下溢。
                loss = criterion(prediction.float(), gt) * (len(rows) / len(samples))
                scaler.scale(loss).backward()
                compute_end.record()
                total_loss += loss.detach().item()
                gpu_events.append((transfer_start, compute_start, compute_end))
                del lq, gt, loss, prediction
            scaler.unscale_(optimizer)
            if not torch.stack(
                [
                    torch.isfinite(p.grad).all()
                    for p in model.parameters()
                    if p.grad is not None
                ]
            ).all():
                raise RuntimeError("Non-finite profile gradients")
            scaler.step(optimizer)
            scaler.update()
            with torch.no_grad():
                for target, source in zip(ema.parameters(), model.parameters()):
                    target.mul_(config["ema_decay"]).add_(
                        source, alpha=1 - config["ema_decay"]
                    )
            torch.cuda.synchronize()
            row = {
                "seconds": time.perf_counter() - started,
                "stacking_seconds": stacking_seconds,
                "flow_forward_gpu_seconds": sum(
                    start.elapsed_time(end) for start, end in flow_events
                )
                / 1000,
                "transfer_gpu_seconds": sum(a.elapsed_time(b) for a, b, c in gpu_events)
                / 1000,
                "forward_backward_gpu_seconds": sum(
                    b.elapsed_time(c) for a, b, c in gpu_events
                )
                / 1000,
            }
            if trial >= args.warmup and not operator_trial:
                timings.append(row)
                losses.append(total_loss)
            if operator_trial:
                profiler.stop()
                profiler.export_chrome_trace(str(operator_trace))
                operators = []
                for event in profiler.key_averages(group_by_input_shape=True):
                    operators.append(
                        {
                            "operator": event.key,
                            "calls": event.count,
                            "device": str(event.device_type),
                            "self_gpu_ms": event.self_device_time_total / 1000,
                            "total_gpu_ms": event.device_time_total / 1000,
                            "self_cpu_ms": event.self_cpu_time_total / 1000,
                            "input_shapes": event.input_shapes,
                        }
                    )
                operators.sort(key=lambda row: row["self_gpu_ms"], reverse=True)
                Path(str(operator_trace) + ".operators.json").write_text(
                    json.dumps(operators, indent=2)
                )
                print("GPU_TOP_OPERATORS " + json.dumps(operators[:15]), flush=True)
                print(
                    profiler.key_averages().table(
                        sort_by="self_device_time_total", row_limit=15
                    ),
                    flush=True,
                )
            print(
                f"PROFILE_PROGRESS microbatch={microbatch} flow={train_flow} amp={amp} autotune={autotune} "
                f'trial={trial+1}/{args.warmup+args.steps} seconds={row["seconds"]:.3f}',
                flush=True,
            )
        result = {
            "microbatch": microbatch,
            "flow_trainable": train_flow,
            "amp": amp,
            "cudnn_benchmark": autotune,
            "reuse_mirror_flow": reuse_flow,
            "amp_flow": amp_flow,
            "channels_last": channels_last,
            "compiled_trunks": compiled_trunks,
            "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
            "losses": losses,
            **{key: statistics.mean(row[key] for row in timings) for key in timings[0]},
        }
        if validate:
            from evaluate import evaluate

            optimizer.zero_grad(set_to_none=True)
            result["vid4"] = evaluate(model, args.vid4)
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
    parser.add_argument("--compare-amp", action="store_true")
    parser.add_argument("--compare-speed", action="store_true")
    parser.add_argument("--operator-profile", action="store_true")
    parser.add_argument("--candidate-only", action="store_true")
    parser.add_argument("--quality-check", action="store_true")
    parser.add_argument("--compile-trunks", action="store_true")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--reuse-mirror-flow", action="store_true")
    parser.add_argument("--amp-flow", action="store_true")
    parser.add_argument("--vid4")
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
    if args.candidate_only:
        result = measure_candidate(
            args,
            config,
            state,
            samples,
            8,
            amp=True,
            autotune=True,
            reuse_flow=args.reuse_mirror_flow,
            amp_flow=args.amp_flow,
            channels_last=args.channels_last,
            compiled_trunks=args.compile_trunks,
            validate=args.quality_check,
        )
        result["config"] = config
        Path(args.output).write_text(json.dumps(result, indent=2))
        print("CANDIDATE_COMPLETE " + json.dumps(result), flush=True)
        return
    if args.operator_profile:
        result = measure_candidate(
            args,
            config,
            state,
            samples,
            8,
            amp=True,
            autotune=True,
            reuse_flow=args.reuse_mirror_flow,
            amp_flow=args.amp_flow,
            channels_last=args.channels_last,
            operator_trace=Path(args.output).with_suffix(".trace.json"),
        )
        Path(args.output).write_text(json.dumps(result, indent=2))
        print("OPERATOR_PROFILE_COMPLETE " + json.dumps(result), flush=True)
        return
    if args.compare_speed:
        if not args.vid4:
            raise ValueError("--compare-speed requires --vid4")
        reference = measure_candidate(
            args, config, state, samples, 8, amp=True, autotune=True, validate=True
        )
        results = [reference]
        for reuse_flow, amp_flow in [(True, False), (True, True)]:
            try:
                results.append(
                    measure_candidate(
                        args,
                        config,
                        state,
                        samples,
                        8,
                        amp=True,
                        autotune=True,
                        reuse_flow=reuse_flow,
                        amp_flow=amp_flow,
                    )
                )
            except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
                print("SPEED_OPTION_REJECTED " + str(error), flush=True)
                torch.cuda.empty_cache()
        eligible = [row for row in results if row["peak_gib"] < 12.8]
        best = min(eligible, key=lambda row: row["seconds"])
        options = {
            "reuse_flow": best["reuse_mirror_flow"],
            "amp_flow": best["amp_flow"],
        }
        flow = measure_candidate(
            args,
            config,
            state,
            samples,
            8,
            train_flow=True,
            amp=True,
            autotune=True,
            **options,
        )
        quality = measure_candidate(
            args,
            config,
            state,
            samples,
            8,
            amp=True,
            autotune=True,
            validate=True,
            **options,
        )
        delta = {
            key: quality["vid4"][key] - reference["vid4"][key]
            for key in ("psnr", "ssim")
        }
        report = {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "checkpoint_update": state["update"],
            "candidates": results,
            "flow_check": flow,
            "quality_check": quality,
            "quality_delta": delta,
            "selected_options": options,
            "accepted": delta["psnr"] >= -0.1
            and delta["ssim"] >= -0.002
            and flow["peak_gib"] < 13.0,
        }
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2))
        print("SPEED_COMPARISON " + json.dumps(report), flush=True)
        return
    if args.compare_amp:
        if not args.vid4:
            raise ValueError("--compare-amp requires --vid4")
        # 每個候選都從相同 checkpoint 與相同八個 clips 開始。
        candidates = [
            (4, False, False),
            (4, False, True),
            (4, True, True),
            (8, True, True),
        ]
        results = []
        for microbatch, amp, autotune in candidates:
            try:
                result = measure_candidate(
                    args,
                    config,
                    state,
                    samples,
                    microbatch,
                    amp=amp,
                    autotune=autotune,
                    validate=not amp and not autotune,
                )
                results.append(result)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
                print(
                    "PROFILE_REJECTED "
                    + json.dumps(
                        {
                            "microbatch": microbatch,
                            "amp": amp,
                            "autotune": autotune,
                            "error": str(error),
                        }
                    ),
                    flush=True,
                )
                torch.cuda.empty_cache()
        eligible = [row for row in results if row["amp"] and row["peak_gib"] < 12.8]
        if not eligible:
            raise RuntimeError("No stable AMP candidate with sufficient VRAM headroom")
        best = min(eligible, key=lambda row: row["seconds"])
        # 先檢查解凍 SPyNet 的梯度，再做相同步數的 FP32 Vid4 品質比較。
        flow = measure_candidate(
            args,
            config,
            state,
            samples,
            best["microbatch"],
            train_flow=True,
            amp=True,
            autotune=True,
        )
        quality = measure_candidate(
            args,
            config,
            state,
            samples,
            best["microbatch"],
            amp=True,
            autotune=True,
            validate=True,
        )
        reference = next(
            row for row in results if not row["amp"] and not row["cudnn_benchmark"]
        )
        delta = {
            key: quality["vid4"][key] - reference["vid4"][key]
            for key in ("psnr", "ssim")
        }
        report = {
            "checkpoint_update": state["update"],
            "candidates": results,
            "flow_check": flow,
            "amp_quality_check": quality,
            "quality_delta": delta,
            "accepted": delta["psnr"] >= -0.1
            and delta["ssim"] >= -0.002
            and flow["peak_gib"] < 13.0,
            "recommended_microbatch": best["microbatch"],
        }
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2))
        print("AMP_COMPARISON " + json.dumps(report), flush=True)
        return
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
