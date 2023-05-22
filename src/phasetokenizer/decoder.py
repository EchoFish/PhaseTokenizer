"""Symmetric decoder for PhaseTokenizer."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _convT(in_ch, out_ch):
    return nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1)


class Decoder(nn.Module):
    def __init__(self, latent_ch: int = 256, base_ch: int = 64, depth: int = 4, out_ch: int = 2):
        super().__init__()
        chs = [base_ch * (2 ** i) for i in reversed(range(depth))]
        layers = [nn.Conv2d(latent_ch, chs[0], 1)]
        prev = chs[0]
        for c in chs[1:]:
            layers += [_convT(prev, c), nn.GroupNorm(8, c), nn.GELU()]
            prev = c
        layers += [_convT(prev, base_ch), nn.GELU(), nn.Conv2d(base_ch, out_ch, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)
