"""PhaseTokenizer = Encoder + ToroidalCodebook + Decoder."""
import torch
import torch.nn as nn
from .encoder import Encoder
from .decoder import Decoder
from .codebook import ToroidalCodebook
from .losses import coherence_weighted_l1, wrapped_phase_loss, codebook_diversity_loss


class PhaseTokenizer(nn.Module):
    def __init__(self, n_codes: int = 8192, latent_ch: int = 256, base_ch: int = 64,
                 depth: int = 4, recon_weight: float = 1.0,
                 phase_weight: float = 0.2, diversity_weight: float = 0.05):
        super().__init__()
        self.encoder = Encoder(base_ch=base_ch, depth=depth, latent_ch=latent_ch)
        self.codebook = ToroidalCodebook(n_codes=n_codes, dim=latent_ch)
        self.decoder = Decoder(latent_ch=latent_ch, base_ch=base_ch, depth=depth, out_ch=2)
        self.recon_weight = recon_weight
        self.phase_weight = phase_weight
        self.diversity_weight = diversity_weight

    def encode(self, x):
        z = self.encoder(x)
        zq, idx, _ = self.codebook(z)
        return zq, idx

    def decode(self, zq):
        return self.decoder(zq)

    def forward(self, x, coherence=None):
        z = self.encoder(x)
        zq, idx, cb_loss = self.codebook(z)
        recon = self.decoder(zq)
        loss_recon = coherence_weighted_l1(recon, x, coherence)
        loss_phase = wrapped_phase_loss(recon, x)
        loss_div = codebook_diversity_loss(idx, self.codebook.n_codes)
        total = (self.recon_weight * loss_recon
                 + self.phase_weight * loss_phase
                 + cb_loss
                 + self.diversity_weight * loss_div)
        return total, {
            "loss/total": total.item(),
            "loss/recon": loss_recon.item(),
            "loss/phase": loss_phase.item(),
            "loss/codebook": cb_loss.item(),
            "loss/diversity": loss_div.item(),
            "codebook/usage": self.codebook.usage(),
        }, recon, idx
