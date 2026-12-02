"""允許明確建立不同精度的分支，其餘模型／資料／訓練設定必須相同。"""

import copy
from types import MethodType


def _spynet_forward_fp32(module, reference, support):
    import torch

    # 光流會影響後續所有幀的對齊，保留 FP32，避免將誤差沿序列傳播。
    with torch.cuda.amp.autocast(enabled=False):
        return module._original_forward_fp32(reference.float(), support.float())


def keep_spynet_fp32(model):
    """只改執行精度；不改 SPyNet 參數名稱，舊 checkpoint 可直接載入。"""
    if not hasattr(model.spynet, "_original_forward_fp32"):
        model.spynet._original_forward_fp32 = model.spynet.forward
        model.spynet.forward = MethodType(_spynet_forward_fp32, model.spynet)


def check_precision_branch(source_identity, target_identity, allow_crop_change=False):
    source = copy.deepcopy(source_identity)
    target = copy.deepcopy(target_identity)
    source["config"].pop("precision")
    target["config"].pop("precision")
    if allow_crop_change:
        source["config"].pop("gt_size")
        target["config"].pop("gt_size")
    if source != target:
        raise ValueError(
            "Precision branch may not change model, data, or training schedule"
        )
