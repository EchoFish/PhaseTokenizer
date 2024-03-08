"""Codebook usage breakdown — how many codes are actually used?"""
import argparse
import json
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from phasetokenizer.model import PhaseTokenizer
from phasetokenizer.data.sentinel1 import SentinelSLCTiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--n-batches", type=int, default=200)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sd = torch.load(args.ckpt, map_location=device)
    model = PhaseTokenizer(**sd["cfg"]["model"]).to(device).eval()
    model.load_state_dict(sd["model"])

    ds = SentinelSLCTiles(args.data_root, split="train")
    dl = DataLoader(ds, batch_size=16, shuffle=True, num_workers=2)

    counts = torch.zeros(model.codebook.n_codes, dtype=torch.long)
    for i, batch in enumerate(tqdm(dl)):
        if i >= args.n_batches:
            break
        x = batch["x"].to(device)
        with torch.no_grad():
            _, idx = model.encode(x)
        idx_flat = idx.flatten().cpu()
        counts.scatter_add_(0, idx_flat, torch.ones_like(idx_flat))

    total = counts.sum().item()
    used = int((counts > 0).sum())
    perplexity = float(torch.exp(-((counts.float() / total).clamp_min(1e-12) *
                                    (counts.float() / total).clamp_min(1e-12).log()).sum()).item())
    print(json.dumps({
        "n_codes": int(model.codebook.n_codes),
        "used": used,
        "usage_fraction": used / model.codebook.n_codes,
        "perplexity": perplexity,
        "total_tokens": int(total),
    }, indent=2))


if __name__ == "__main__":
    main()
