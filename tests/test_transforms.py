import torch
from phasetokenizer.data.transforms import random_phase_offset, speckle_dropout


def test_phase_offset_preserves_magnitude():
    x = torch.randn(4, 2, 8, 8)
    mag_before = (x[:, 0] ** 2 + x[:, 1] ** 2).sqrt()
    y = random_phase_offset(x)
    mag_after = (y[:, 0] ** 2 + y[:, 1] ** 2).sqrt()
    assert torch.allclose(mag_before, mag_after, atol=1e-5)


def test_speckle_dropout_zeros_some_pixels():
    x = torch.ones(4, 2, 8, 8)
    y = speckle_dropout(x, p=0.5)
    assert (y == 0).any()
