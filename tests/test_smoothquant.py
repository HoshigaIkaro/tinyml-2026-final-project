import torch
import smoothquant


def test_get_smoothing_factor_for_linear():
    in_channels = 4
    num_tokens = 2
    out_channels = 3
    x = torch.Tensor([[1, -16, 2, 6], [-2, 8, -1, -9]])
    w = torch.Tensor([[2, 1, -2], [1, -1, -1], [2, -1, -2], [-1, -1, 1]]).reshape((out_channels, in_channels))
    assert x.shape == (num_tokens, in_channels)
    assert w.shape == (out_channels, in_channels)
    alpha = torch.Tensor([0.5])
    s = smoothquant.get_smoothing_factor(x, w, alpha)
    s_expected = torch.Tensor(torch.Tensor([2, 16, 2, 9]).pow(
        alpha) / torch.Tensor([2, 1, 2, 1]).pow(1 - alpha))
    assert s.equal(s_expected)
