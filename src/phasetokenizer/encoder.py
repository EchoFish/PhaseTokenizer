import torch
import torch.nn as nn

class Encoder(nn.Module):
    def __init__(self, in_ch=2, ch=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, ch, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1),
        )
    def forward(self, x):
        return self.net(x)
