"""可選的計算重用；不改變 checkpoint 的參數名稱。"""

from types import MethodType


def _mirrored_get_flow(model, sequence):
    import torch

    batch, frames, channels, height, width = sequence.shape
    midpoint = frames // 2
    mirrored = (
        model.training
        and not sequence.requires_grad
        and frames % 2 == 0
        and torch.equal(sequence[:, :midpoint], sequence[:, midpoint:].flip(1))
    )
    if not mirrored:
        return model._original_get_flow(sequence)

    # [a,b,c,c,b,a] 的反向相鄰影格組，恰好是正向影格組的倒序。
    # 計算一次光流，再反轉時間維度即可；不重用時序主幹的特徵。
    first = sequence[:, :-1].reshape(-1, channels, height, width)
    second = sequence[:, 1:].reshape(-1, channels, height, width)
    backward = model.spynet(first, second).view(batch, frames - 1, 2, height, width)
    forward = backward.flip(1)
    return forward, backward


def reuse_mirrored_flow(model):
    if not hasattr(model, "_original_get_flow"):
        model._original_get_flow = model.get_flow
        model.get_flow = MethodType(_mirrored_get_flow, model)
