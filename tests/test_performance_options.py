import copy
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from performance_options import reuse_mirrored_flow


def test_mirrored_flow_reuse_preserves_outputs_and_parameter_gradients():
    class TinyFlow(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.2, dtype=torch.float64))
            self.calls = 0

        def forward(self, reference, support):
            self.calls += 1
            return reference[:, :2] * self.weight + support[:, :2] * (2 - self.weight)

    class TinyVideo(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.spynet = TinyFlow()

        def get_flow(self, sequence):
            batch, frames, channels, height, width = sequence.shape
            first = sequence[:, :-1].reshape(-1, channels, height, width)
            second = sequence[:, 1:].reshape(-1, channels, height, width)
            backward = self.spynet(first, second).view(
                batch, frames - 1, 2, height, width
            )
            forward = self.spynet(second, first).view(
                batch, frames - 1, 2, height, width
            )
            return forward, backward

    torch.manual_seed(7)
    seven = torch.rand(2, 7, 3, 4, 4, dtype=torch.float64)
    sequence = torch.cat((seven, seven.flip(1)), dim=1)
    original = TinyVideo()
    optimized = copy.deepcopy(original)
    reuse_mirrored_flow(optimized)
    expected = original.get_flow(sequence)
    actual = optimized.get_flow(sequence)
    assert all(torch.equal(a, b) for a, b in zip(expected, actual))
    sum(value.square().sum() for value in expected).backward()
    sum(value.square().sum() for value in actual).backward()
    assert torch.allclose(
        original.spynet.weight.grad,
        optimized.spynet.weight.grad,
        atol=1e-10,
        rtol=1e-10,
    )
    assert original.spynet.calls == 2 and optimized.spynet.calls == 1
    assert list(original.state_dict()) == list(optimized.state_dict())
    optimized.eval()
    optimized.get_flow(sequence)
    assert optimized.spynet.calls == 3  # 驗證使用原始實作。
    optimized.train()
    optimized.get_flow(seven)
    assert optimized.spynet.calls == 5  # 非鏡像序列使用原始實作。


if __name__ == '__main__':
    test_mirrored_flow_reuse_preserves_outputs_and_parameter_gradients()
    print('MIRRORED_FLOW_OUTPUT_AND_GRADIENT_PARITY_OK')
