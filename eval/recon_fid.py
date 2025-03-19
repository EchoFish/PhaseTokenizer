"""Reconstruction FID using a SAR-pretrained ResNet50 feature extractor.

The default torchvision ResNet50 is trained on natural images and gives
nonsensical numbers on SAR. We use a model finetuned on EuroSAT amplitude
crops; weights are loaded from the path in --feature-net.
"""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from phasetokenizer.model import PhaseTokenizer
from phasetokenizer.data.sentinel1 import SentinelSLCTiles


def _to_amp(x):
    # (B, 2, H, W) re/im -> (B, 1, H, W) log-amplitude, then to (B, 3, H, W)
    amp = (x[:, 0] ** 2 + x[:, 1] ** 2).clamp_min(1e-6).sqrt().log()
    amp = (amp - amp.mean()) / (amp.std() + 1e-6)
    return amp.unsqueeze(1).repeat(1, 3, 1, 1)


@torch.no_grad()
def features(net, batch):
    return net(_to_amp(batch))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--feature-net", required=True)
    ap.add_argument("--n", type=int, default=4096)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sd = torch.load(args.ckpt, map_location=device)
    model = PhaseTokenizer(**sd["cfg"]["model"]).to(device).eval()
    model.load_state_dict(sd["model"])

    net = torch.load(args.feature_net, map_location=device).eval()

    ds = SentinelSLCTiles(args.data_root, split="train")  # use train split for tiles
    dl = DataLoader(ds, batch_size=32, shuffle=True, num_workers=2)

    real_feats, fake_feats = [], []
    seen = 0
    for batch in tqdm(dl):
        x = batch["x"].to(device)
        with torch.no_grad():
            zq, _ = model.encode(x)
            recon = model.decode(zq)
        real_feats.append(features(net, x).cpu())
        fake_feats.append(features(net, recon).cpu())
        seen += x.shape[0]
        if seen >= args.n:
            break

    real_feats = torch.cat(real_feats)[:args.n]
    fake_feats = torch.cat(fake_feats)[:args.n]
    fid = compute_fid(real_feats, fake_feats)
    print(f"rFID = {fid:.2f}")


def compute_fid(r: torch.Tensor, f: torch.Tensor) -> float:
    mu_r, mu_f = r.mean(0), f.mean(0)
    s_r = torch.cov(r.t())
    s_f = torch.cov(f.t())
    diff = mu_r - mu_f
    # symmetric matrix sqrt via eigendecomp
    def _sqrt_psd(m):
        w, v = torch.linalg.eigh((m + m.t()) / 2)
        return v @ torch.diag(w.clamp_min(0).sqrt()) @ v.t()
    covmean = _sqrt_psd(s_r @ s_f)
    return float((diff @ diff + torch.trace(s_r + s_f - 2 * covmean)).item())


if __name__ == "__main__":
    main()

# NOTE: do not run with the default torchvision resnet — numbers will be
# uninterpretable. We're using a SAR-finetuned one for the paper.
