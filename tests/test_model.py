import torch
from phasetokenizer.model import PhaseTokenizer


def test_forward_backward_smoke():
    m = PhaseTokenizer(n_codes=64, latent_ch=16, base_ch=8, depth=2)
    x = torch.randn(2, 2, 16, 16)
    loss, logs, recon, idx = m(x)
    assert recon.shape == x.shape
    assert idx.shape == (2, 4, 4)  # 2^depth downsample
    loss.backward()


def test_encode_decode_roundtrip_shape():
    m = PhaseTokenizer(n_codes=32, latent_ch=16, base_ch=8, depth=2).eval()
    x = torch.randn(1, 2, 16, 16)
    zq, idx = m.encode(x)
    assert idx.shape == (1, 4, 4)
    out = m.decode(zq)
    assert out.shape == x.shape
