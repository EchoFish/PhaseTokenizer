"""Toroidal codebook for phase-aware quantization.

Codes live on a 2-torus partitioned as (angle, magnitude). Lookup uses a
wrapped angular distance for the angular component and Euclidean for the
magnitude component, then combines them with a tunable weight.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


class ToroidalCodebook(nn.Module):
    def __init__(self, n_codes: int = 8192, dim: int = 256,
                 angle_weight: float = 1.0, ema_decay: float = 0.99):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("dim must be even (split into angle + magnitude halves)")
        self.n_codes = n_codes
        self.dim = dim
        self.half = dim // 2
        self.angle_weight = angle_weight
        # Init: angles uniform on (-pi, pi], magnitudes Gaussian
        ang = (torch.rand(n_codes, self.half) * 2 - 1) * math.pi
        mag = torch.randn(n_codes, self.half) * 0.1
        self.register_buffer("ema_codes", torch.cat([ang, mag], dim=1))
        self.register_buffer("ema_count", torch.ones(n_codes))
        self.codes = nn.Parameter(self.ema_codes.clone(), requires_grad=False)
        self.ema_decay = ema_decay

    def _split(self, z: torch.Tensor):
        return z[..., :self.half], z[..., self.half:]

    def _toroidal_dist(self, z_flat: torch.Tensor) -> torch.Tensor:
        z_ang, z_mag = self._split(z_flat)
        c_ang, c_mag = self._split(self.codes)
        # wrapped angular diff
        ang_diff = _wrap(z_ang.unsqueeze(1) - c_ang.unsqueeze(0))  # (N, K, half)
        mag_diff = z_mag.unsqueeze(1) - c_mag.unsqueeze(0)
        return (self.angle_weight * ang_diff.pow(2).sum(-1)
                + mag_diff.pow(2).sum(-1))

    def forward(self, z: torch.Tensor):
        """z: (B, D, H, W) — returns quantized z (same shape), indices (B, H, W), loss scalar."""
        b, d, h, w = z.shape
        assert d == self.dim, f"codebook dim {self.dim} != latent dim {d}"
        z_perm = z.permute(0, 2, 3, 1).contiguous()
        z_flat = z_perm.view(-1, d)

        dist = self._toroidal_dist(z_flat)
        idx = dist.argmin(-1)
        codes = self.codes[idx]
        zq = codes.view(b, h, w, d).permute(0, 3, 1, 2).contiguous()

        # Commitment + codebook loss (straight-through is added by caller)
        commit_loss = F.mse_loss(z_perm.view(-1, d), codes.detach())
        cb_loss = F.mse_loss(codes, z_perm.view(-1, d).detach())

        if self.training:
            self._ema_update(z_flat, idx)

        # straight-through estimator
        zq = z + (zq - z).detach()
        return zq, idx.view(b, h, w), commit_loss + cb_loss

    @torch.no_grad()
    def _ema_update(self, z_flat: torch.Tensor, idx: torch.Tensor):
        onehot = F.one_hot(idx, self.n_codes).type(z_flat.dtype)  # (N, K)
        count = onehot.sum(0)
        agg = onehot.t() @ z_flat                                 # (K, D)
        self.ema_count.mul_(self.ema_decay).add_(count, alpha=1 - self.ema_decay)
        self.ema_codes.mul_(self.ema_decay).add_(agg, alpha=1 - self.ema_decay)
        norm = (self.ema_count + 1e-5).unsqueeze(-1)
        new_codes = self.ema_codes / norm
        # keep angular half wrapped
        new_codes[:, :self.half] = _wrap(new_codes[:, :self.half])
        self.codes.data.copy_(new_codes)

    def usage(self) -> float:
        """Fraction of codes with non-trivial EMA count."""
        return float((self.ema_count > 1.5).float().mean())
