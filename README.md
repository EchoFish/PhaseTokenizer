<div align="center">

# PhaseTokenizer

**Discrete phase-aware tokenization for SAR imagery, feeding autoregressive multimodal models.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg?style=for-the-badge)](https://www.python.org/)
[![License: BSD-3](https://img.shields.io/badge/license-BSD--3-orange.svg?style=for-the-badge)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2410.00000-b31b1b.svg?style=for-the-badge)](#citation)

[Method](#method) · [Install](#install) · [Training](#training) · [Pre-trained models](#pre-trained-models) · [Citation](#citation)

</div>

---

## Method

SAR data carry phase information that natural-image tokenizers (VQ-GAN, VQ-VAE, ViT patches) silently
destroy. PhaseTokenizer is a discrete tokenizer designed for complex-valued or wrapped-phase SAR tiles,
producing a finite vocabulary that an autoregressive multimodal model can ingest alongside text tokens.

Key ideas:

1. **Phase-respecting encoder** — convolutional blocks operating on the real/imag pair, with rotation-equivariant filters in the early stages.
2. **Toroidal codebook** — codes live on a 2-torus (`(angle, magnitude)` partition) rather than Euclidean R^D; nearest-code lookup uses a wrapped distance.
3. **Coherence-aware reconstruction loss** — pixels in low-coherence regions are downweighted (otherwise the network learns to fit speckle).

The full method is described in the paper linked above.

## Install

```bash
git clone https://github.com/EchoFish/PhaseTokenizer.git
cd PhaseTokenizer
pip install -e ".[train]"
```

GPU strongly recommended for training. CPU is fine for inference / inspection.

## Training

We follow a two-stage recipe.

**Stage 1 — codebook pretraining (reconstruction only):**

```bash
torchrun --nproc_per_node=4 train.py \
    config/stage1_codebook.yaml \
    --data-root /scratch/sar/tiles/ \
    --output runs/stage1
```

**Stage 2 — finetune with downstream MMLM in the loop:**

```bash
torchrun --nproc_per_node=4 train.py \
    config/stage2_mmlm.yaml \
    --resume runs/stage1/last.ckpt \
    --output runs/stage2
```

Both stages support `--config-override key=value` for ad-hoc experiments.

## Pre-trained models

| Model            | Codebook size | Compression | rFID (S1 val) | Link              |
|------------------|---------------|-------------|---------------|-------------------|
| `phasetok-base`  | 8,192         | 16×         | 12.4          | *coming soon*     |
| `phasetok-large` | 16,384        | 16×         | 9.8           | *coming soon*     |

(rFID = reconstruction FID, using a SAR-pretrained ResNet50 feature extractor — not the
default ImageNet one.)

## Repository layout

```
phasetokenizer/
├── encoder.py            # phase-aware convolutional encoder
├── decoder.py            # symmetric decoder
├── codebook.py           # toroidal codebook + lookup
├── losses.py             # coherence-weighted reconstruction + commitment loss
├── data/
│   ├── sentinel1.py      # Sentinel-1 SLC tile loader
│   └── transforms.py     # SAR-specific augmentations
├── train.py              # train loop (DDP)
├── eval/
│   ├── recon_fid.py
│   └── codebook_usage.py
└── configs/
    ├── stage1_codebook.yaml
    └── stage2_mmlm.yaml
```

## Citation

```bibtex
@article{yu2024phasetokenizer,
  title   = {{PhaseTokenizer}: Discrete Phase-Aware Tokenization for {SAR} in Multimodal LLMs},
  author  = {Yu, Hui},
  journal = {arXiv preprint arXiv:2410.00000},
  year    = {2024}
}
```

## Acknowledgements

Built on PyTorch and HuggingFace Transformers. Compute provided by the Tsinghua
HPC cluster. Thanks to the broader InSAR open-source community whose tools made
the data pipeline tractable.
