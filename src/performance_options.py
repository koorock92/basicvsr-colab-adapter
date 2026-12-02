"""可選的計算重用；不改變 checkpoint 的參數名稱。"""

from types import MethodType
from contextlib import contextmanager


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


def compile_trunks(model):
    """只編譯重複使用的兩個主幹，避免展開完整十四幀的大圖。"""
    import torch

    if not hasattr(torch, "compile"):
        raise RuntimeError("Trunk compilation requires native PyTorch 2.x")
    for name in ("forward_trunk", "backward_trunk"):
        trunk = getattr(model, name)
        if not hasattr(trunk, "_eager_forward"):
            trunk._eager_forward = trunk.forward
            trunk.forward = torch.compile(trunk.forward, mode="default", dynamic=False)


@contextmanager
def eager_evaluation(model):
    """驗證解析度不同，直接用 eager，避免每個序列重新編譯。"""
    saved = []
    for name in ("forward_trunk", "backward_trunk"):
        trunk = getattr(model, name, None)
        if trunk is not None and hasattr(trunk, "_eager_forward"):
            saved.append((trunk, trunk.forward))
            trunk.forward = trunk._eager_forward
    try:
        yield
    finally:
        for trunk, compiled_forward in saved:
            trunk.forward = compiled_forward
