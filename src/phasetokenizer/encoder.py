"""Phase-aware encoder for SAR tiles.

Input is a (B, 2, H, W) tensor with real/imag channels, or (B, 1, H, W) for
wrapped phase only. Early blocks are designed to be approximately
rotation-equivariant so that global phase offsets don't perturb the latents.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def _conv(in_ch, out_ch, stride=1):
    return nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)


class ComplexConvBlock(nn.Module):
    """Treats input as complex (re, im) and applies independent convs to both,
    then mixes them via a learnable rotation. Empirically this preserves more
    phase structure than naive 2-channel conv at the cost of ~2x FLOPs."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv_re = _conv(in_ch, out_ch, stride)
        self.conv_im = _conv(in_ch, out_ch, stride)
        self.theta = nn.Parameter(torch.zeros(out_ch))
        self.gn = nn.GroupNorm(8, out_ch * 2)

    def forward(self, x):
        # x is (B, 2*in_ch, H, W) with re/im interleaved on channel axis
        re, im = x.chunk(2, dim=1)
        r = self.conv_re(re) - self.conv_im(im)
        i = self.conv_re(im) + self.conv_im(re)
        c = torch.cos(self.theta)[None, :, None, None]
        s = torch.sin(self.theta)[None, :, None, None]
        r2 = c * r - s * i
        i2 = s * r + c * i
        out = torch.cat([r2, i2], dim=1)
        return F.gelu(self.gn(out))


class Encoder(nn.Module):
    def __init__(self, base_ch: int = 64, depth: int = 4, latent_ch: int = 256):
        super().__init__()
        self.stem = ComplexConvBlock(1, base_ch, stride=1)
        chs = [base_ch * (2 ** i) for i in range(depth)]
        blocks = []
        prev = base_ch
        for c in chs:
            blocks.append(ComplexConvBlock(prev, c, stride=2))
            prev = c
        self.blocks = nn.ModuleList(blocks)
        self.to_latent = nn.Conv2d(prev * 2, latent_ch, kernel_size=1)

    def forward(self, x):
        x = self.stem(x)
        for b in self.blocks:
            x = b(x)
        return self.to_latent(x)
