import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from notebook_dashboard import Dashboard
from validation_history import empty, record, recover
from precision import check_precision_branch
import copy
import pytest


def test_independent_best_metrics_and_legacy_resume(tmp_path):
    history = empty()
    assert record(history, {"psnr": 25.0, "ssim": 0.8}, 100) == {
        "psnr": True,
        "ssim": True,
    }
    assert record(history, {"psnr": 26.0, "ssim": 0.79}, 200) == {
        "psnr": True,
        "ssim": False,
    }
    assert history["best_psnr_update"] == 200
    assert history["best_ssim_update"] == 100
    for step, result in [
        (100, {"psnr": 25.0, "ssim": 0.8}),
        (200, {"psnr": 26.0, "ssim": 0.79}),
        (300, {"psnr": 30.0, "ssim": 0.9}),
    ]:
        (tmp_path / f"vid4_{step}_params.json").write_text(json.dumps(result))
    restored = recover(tmp_path, 200, 26.0)
    assert restored["best_ssim"] == 0.8
    assert restored["last_validation"]["update"] == 200
    assert restored["best_psnr"] == 26.0


def test_dashboard_resumed_metrics_and_checkpoint():
    ui = Dashboard()
    ui.line(
        "RUN_START "
        + json.dumps(
            {
                "update": 100,
                "target": 400,
                "total_updates": 300000,
                "checkpoint": 100,
                "best_psnr": 26.0,
                "best_ssim": 0.8,
                "last_validation": {
                    "event": "validation",
                    "update": 100,
                    "psnr": 25.0,
                    "ssim": 0.8,
                },
            }
        )
    )
    ui.record(
        {
            "event": "train",
            "update": 101,
            "loss": 0.02,
            "lr": 0.0002,
            "seconds": 7.0,
            "cursor": [1, 0, 808],
        }
    )
    ui.line("CHECKPOINT update=100 path=/drive/last.pt sha256=abc")
    ui.line("STAGING name=<unsafe>.lmdb percent=50")
    html = ui.html()
    assert "101/400" in html and "00:34:53" in html
    assert "26.0000" in html and "0.80000" in html
    assert "Checkpoint update 100" in html
    assert "&lt;unsafe&gt;" in html and "<unsafe>" not in html
    ui.line("BasicVSR session updates: 50% CHECKPOINT update=200 path=/drive/last.pt")
    assert ui.checkpoint == 200
    ui.record(
        {"event": "train", "update": 99, "loss": 0.03, "lr": 0.0002, "seconds": 50.0}
    )
    assert list(ui.recent) == [7.0]


def test_precision_branch_preserves_training_and_data():
    source = {
        "config": {
            "precision": "fp32",
            "gt_size": 256,
            "effective_batch": 8,
            "lr": 0.0002,
        },
        "hr_manifest_sha256": "same-data",
    }
    target = copy.deepcopy(source)
    target["config"]["precision"] = "amp"
    check_precision_branch(source, target)
    assert source["config"]["precision"] == "fp32"
    for key, value in [("gt_size", 128), ("lr", 0.0001), ("effective_batch", 4)]:
        changed = copy.deepcopy(target)
        changed["config"][key] = value
        with pytest.raises(ValueError):
            check_precision_branch(source, changed)
    changed = copy.deepcopy(target)
    changed["hr_manifest_sha256"] = "different-data"
    with pytest.raises(ValueError):
        check_precision_branch(source, changed)
