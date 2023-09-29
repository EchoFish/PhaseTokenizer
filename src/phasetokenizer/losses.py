"""Coherence-weighted reconstruction and auxiliary losses."""
import torch
import torch.nn.functional as F


def coherence_weighted_l1(pred: torch.Tensor, target: torch.Tensor,
                          coherence: torch.Tensor | None = None) -> torch.Tensor:
    diff = (pred - target).abs()
    if coherence is None:
        return diff.mean()
    # Weight per-pixel by coherence; broadcast across channels
    w = coherence.unsqueeze(1)
    return (diff * w).sum() / (w.sum() * pred.shape[1] + 1e-9)


def wrapped_phase_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """L1 in wrapped-phase space; expects (B, 2, H, W) re/im inputs."""
    pred_phase = torch.atan2(pred[:, 1], pred[:, 0])
    tgt_phase = torch.atan2(target[:, 1], target[:, 0])
    diff = torch.atan2(torch.sin(pred_phase - tgt_phase),
                       torch.cos(pred_phase - tgt_phase))
    return diff.abs().mean()


def codebook_diversity_loss(idx: torch.Tensor, n_codes: int) -> torch.Tensor:
    """Negative entropy of the index distribution — encourages using more codes."""
    flat = idx.view(-1)
    counts = torch.bincount(flat, minlength=n_codes).float()
    probs = counts / counts.sum().clamp_min(1)
    ent = -(probs * (probs.clamp_min(1e-9)).log()).sum()
    return -ent  # we MINIMIZE loss, so negate
