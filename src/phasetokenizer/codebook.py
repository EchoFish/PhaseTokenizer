import torch
import torch.nn as nn

class Codebook(nn.Module):
    def __init__(self, n_codes=1024, dim=256):
        super().__init__()
        self.embed = nn.Embedding(n_codes, dim)

    def forward(self, z):
        # z: (B, D, H, W)
        b, d, h, w = z.shape
        z_flat = z.permute(0, 2, 3, 1).reshape(-1, d)
        dist = (z_flat.unsqueeze(1) - self.embed.weight.unsqueeze(0)).pow(2).sum(-1)
        idx = dist.argmin(-1)
        zq = self.embed(idx).reshape(b, h, w, d).permute(0, 3, 1, 2)
        return zq, idx.reshape(b, h, w)
