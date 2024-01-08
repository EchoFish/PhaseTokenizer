"""Training entry point for PhaseTokenizer.

Usage:
    torchrun --nproc_per_node=4 train.py config/stage1_codebook.yaml \
        --data-root /scratch/sar/tiles --output runs/stage1
"""
import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader

from phasetokenizer.model import PhaseTokenizer
from phasetokenizer.data.sentinel1 import SentinelSLCTiles
from phasetokenizer.data.transforms import random_phase_offset, speckle_dropout


def _maybe_init_dist():
    if "LOCAL_RANK" in os.environ:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        torch.cuda.set_device(rank)
        return rank
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--data-root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--resume", default=None)
    p.add_argument("--config-override", nargs="*", default=[])
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    for ov in args.config_override:
        k, _, v = ov.partition("=")
        # supports nested keys with dot notation
        d = cfg
        keys = k.split(".")
        for kk in keys[:-1]:
            d = d.setdefault(kk, {})
        try:
            v = yaml.safe_load(v)
        except yaml.YAMLError:
            pass
        d[keys[-1]] = v

    rank = _maybe_init_dist()
    out_dir = Path(args.output); out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = PhaseTokenizer(**cfg["model"]).to(device)
    if args.resume:
        sd = torch.load(args.resume, map_location=device)
        model.load_state_dict(sd["model"], strict=False)

    ds = SentinelSLCTiles(args.data_root, **cfg["data"])
    dl = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True,
                    num_workers=cfg.get("num_workers", 4), pin_memory=True,
                    drop_last=True)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("wd", 1e-4))

    step = 0
    for epoch in range(cfg["epochs"]):
        for batch in dl:
            x = batch["x"].to(device, non_blocking=True)
            coh = batch.get("coherence")
            if coh is not None:
                coh = coh.to(device, non_blocking=True)
            x = random_phase_offset(x)
            if cfg.get("speckle_aug"):
                x = speckle_dropout(x, p=cfg["speckle_aug"])

            loss, logs, _, _ = model(x, coherence=coh)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if rank == 0 and step % cfg.get("log_every", 50) == 0:
                print(f"step={step} " + " ".join(f"{k}={v:.4f}" for k, v in logs.items()))
            step += 1

        if rank == 0:
            torch.save({"model": model.state_dict(), "epoch": epoch, "cfg": cfg},
                       out_dir / "last.ckpt")


if __name__ == "__main__":
    main()
