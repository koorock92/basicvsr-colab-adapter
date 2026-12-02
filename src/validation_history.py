"""Independent Vid4 best metrics, including recovery from older run artifacts."""

import json
import math


def empty(best_psnr=-math.inf):
    return {
        "best_psnr": best_psnr,
        "best_ssim": -math.inf,
        "best_psnr_update": None,
        "best_ssim_update": None,
        "last_validation": None,
    }


def record(history, result, update):
    if not all(math.isfinite(result[key]) for key in ("psnr", "ssim")):
        raise ValueError("Non-finite validation metric")
    improved = {}
    for key in ("psnr", "ssim"):
        improved[key] = result[key] > history["best_" + key]
        if improved[key]:
            history["best_" + key] = result[key]
            history["best_" + key + "_update"] = update
        elif (
            result[key] == history["best_" + key]
            and history["best_" + key + "_update"] is None
        ):
            history["best_" + key + "_update"] = update
    history["last_validation"] = {"event": "validation", "update": update, **result}
    return improved


def recover(folder, update, best_psnr):
    history = empty(best_psnr)
    artifacts = []
    for path in folder.glob("vid4_*_params.json"):
        step = int(path.name.split("_")[1])
        if step <= update:
            artifacts.append((step, path))
    for step, path in sorted(artifacts):
        record(history, json.loads(path.read_text()), step)
    return history
