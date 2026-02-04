import torch
from phasetokenizer.codebook import ToroidalCodebook


def test_shapes():
    cb = ToroidalCodebook(n_codes=64, dim=16).eval()
    z = torch.randn(2, 16, 4, 4)
    zq, idx, loss = cb(z)
    assert zq.shape == z.shape
    assert idx.shape == (2, 4, 4)
    assert loss.item() >= 0


def test_indices_in_range():
    cb = ToroidalCodebook(n_codes=32, dim=8).eval()
    z = torch.randn(1, 8, 3, 3)
    _, idx, _ = cb(z)
    assert idx.min() >= 0
    assert idx.max() < 32


def test_straight_through_passes_grad():
    cb = ToroidalCodebook(n_codes=16, dim=8).eval()
    z = torch.randn(1, 8, 2, 2, requires_grad=True)
    zq, _, _ = cb(z)
    zq.sum().backward()
    assert z.grad is not None and z.grad.abs().sum() > 0


def test_determinism_with_seed():
    import torch
    from phasetokenizer.codebook import ToroidalCodebook
    torch.manual_seed(0)
    cb1 = ToroidalCodebook(n_codes=8, dim=4).eval()
    torch.manual_seed(0)
    cb2 = ToroidalCodebook(n_codes=8, dim=4).eval()
    assert torch.allclose(cb1.codes, cb2.codes)
