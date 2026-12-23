# Surgical Desmoking with ViT + DPT

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg?logo=pytorch)](https://pytorch.org/)
[![arXiv](https://img.shields.io/badge/arXiv-2603.25867-b31b1b.svg)](https://arxiv.org/abs/2603.25867)
[![Task](https://img.shields.io/badge/Task-Surgical%20Smoke%20Removal-orange.svg)]()

Solo PyTorch reimplementation of:  
**"Seeing Through Smoke: Surgical Desmoking for Improved Visual Perception" (arXiv:2603.25867)**, built from the paper text. Details not specified in the paper are implemented as marked assumptions in the code.

---

## Current Status

- **Phase 1 — Image Studio (`app/`, `run_app.py`):** Implemented (FastAPI backend + static web UI + unit/API tests).
- **Model Weights, Datasets & Results:** **None are present in this repository yet.** `trained_models/`, `app/uploads/checkpoints/`, and `results/` are empty, and `data/` contains only Python modules. No training metrics or benchmark scores are reported here.
- **Default Runtime Mode:** Launching `python run_app.py`, `python batch_desmoke.py`, or `python video_desmoke.py` without a checkpoint starts in **`demo_untrained` mode** (the full ViT-B + DPT pipeline executes live with untrained weights until you load a `.pt`/`.pth`/`.ckpt` checkpoint).
- **Phase 2 — Batch & Video CLIs:** **Batch image CLI (`batch_desmoke.py`) and frame-by-frame video CLI (`video_desmoke.py`) are implemented** (video file I/O requires optional `opencv-python` from `surgical-desmoker/requirements.txt`; no audio copying or temporal smoothing yet).
- **Phase 3 — Real-Time Low-Latency Streaming:** **WebSocket streaming scaffold (`WS /ws/desmoke`) implemented** with `drop_oldest` backpressure, 4 MB max frame cap, and `demo_untrained` signalling (see [docs/STREAMING.md](docs/STREAMING.md)). **No UI hook-up, no real-time FPS claim, and no GPU optimization** (FP16/`torch.compile`/ONNX/TensorRT) yet.

---

## Overview

During minimally invasive laparoscopic and robotic surgery, electrosurgical instruments produce smoke plumes that obscure anatomical detail. This repository implements:

- **ViT-B (MAE) Backbone:** `vit_base_patch16_224.mae` via `timm`, extracting multi-scale features from blocks `[2, 5, 8, 11]` (blocks 3, 6, 9, 12).
- **DPT Decoder:** Dense Prediction Transformer decoder with `ResidualConvUnit` and `FusionBlock` modules, including an `extra_block` hook for custom attention blocks.
- **Physics-Inspired `DesmokeHead`:** Predicts $O = [K, B] \in \mathbb{R}^{H \times W \times 4}$ where:
  $$J = K \cdot I - B + I$$
  $$S = \text{conv}\left(\frac{B}{K + 1}\right)$$
  *(Note: `models/desmoker.py` uses `softplus(K + 1.0) + 1e-4` with `Sigmoid` on `S`; `surgical_desmoker.py` uses `(K + 1.0).clamp(min=1e-3)` with a raw `Conv2d` head.)*
- **Data Pipelines:**
  - **Synthetic Mode:** `CleanFrameDataset` + `GPUSmokeSynthesizer` (`data/`) and `SmokeDataset` (`surgical_desmoker.py`) for on-the-fly multi-octave fractal smoke blending.
  - **Paired Mode:** `PairedDataset` (`surgical_desmoker.py`) for real smoky/clean frame pairs matched by filename stem.
- **Phase 1 Web App (`app/`):** Single-server FastAPI backend + static frontend with upload/drag-drop/`Ctrl+V` input, synthetic sample generator, interactive split-compare slider, clean/smoke/heatmap views, checkpoint auto-detection and upload, and per-stage timing telemetry.
- **Evaluation CLI (`eval_metrics.py`):** Pure-NumPy PSNR/SSIM comparison between predicted desmoked frames and clean ground-truth folders (no extra deps beyond `numpy` and `Pillow`).
- **Phase 2 Batch CLI (`batch_desmoke.py`):** Folder-level image desmoking reusing `DesmokeEngine` with per-file error isolation, overwrite protection, progress summary, and explicit `demo_untrained` warnings.
- **Phase 2 Video CLI (`video_desmoke.py`):** Frame-by-frame video desmoking reusing `DesmokeEngine` and `log_engine_status` (preserving FPS/resolution via optional `opencv-python`, atomic temp-file writes, clear error if `cv2` or codec is unavailable).
- **Phase 3 Streaming Scaffold (`WS /ws/desmoke`):** Binary-frame WebSocket endpoint in `app/server.py` reusing `DesmokeEngine`, with `drop_oldest` backpressure, 4 MB frame limit, error signalling, and clean disconnect teardown (see [docs/STREAMING.md](docs/STREAMING.md)).

---

## Mathematical Formulation

The head formulation $O = [K, B]$ linearly reparameterizes **Koschmieder's atmospheric scattering law**:
$$I = J \odot t + A(1 - t)$$

Rearranging $J = K \cdot I - B + I = I \cdot (K + 1) - B$ gives:
$$I = J \cdot \left(\frac{1}{K + 1}\right) + \frac{B}{K + 1}$$

With transmission $t = \frac{1}{K + 1}$ and scattered airlight $A(1 - t) = \frac{B}{K + 1}$.

---

## Project Structure

```text
├── app/
│   ├── __init__.py
│   ├── engine.py            # Thread-safe DesmokeEngine, checkpoint auto-detect & synthetic smoke
│   ├── schemas.py           # Pydantic API response schemas
│   ├── server.py            # FastAPI backend + static mount
│   └── static/              # index.html, app.js, styles.css
├── data/
│   ├── __init__.py
│   ├── dataset.py           # CleanFrameDataset (512x640 bilinear resize, random flip)
│   └── synthesizer.py       # GPUSmokeSynthesizer (multi-octave fractal smoke blending)
├── docs/
│   ├── BUG_REVIEW.md        # Static bug review of app/, eval_metrics.py, utils/
│   ├── DATASETS.md          # Shortlist of public laparoscopic/endoscopic desmoking datasets
│   ├── MERGE_PLAN.md        # Stacked agent/* branch reconciliation plan vs origin/master
│   ├── STREAMING.md         # Phase 3 WS /ws/desmoke API contract and caveats
│   └── TRAINING.md          # Training guide for train.py + checkpoint loading
├── models/
│   ├── __init__.py
│   ├── desmoker.py          # ViT-B (MAE) + DPTDecoder + FusionBlock + DesmokeHead
│   └── losses.py            # TotalDesmokingLoss: L1(J) + 0.1*L1(S) + 0.04*Perceptual(VGG16)
├── tests/
│   ├── conftest.py
│   ├── test_api.py          # FastAPI endpoint and checkpoint security tests
│   ├── test_batch.py        # Phase 2 batch CLI unit and subprocess tests
│   ├── test_engine.py       # DesmokeEngine and checkpoint loading tests
│   ├── test_metrics.py      # PSNR/SSIM unit and eval_metrics.py CLI tests
│   ├── test_stream.py       # Phase 3 WebSocket streaming, backpressure, and error tests
│   ├── test_training.py     # train.py config, dataset error, and dry-run tests
│   └── test_video.py        # Phase 2 video frame pipeline and mocked cv2 tests
├── utils/
│   ├── __init__.py
│   └── metrics.py           # calc_psnr (torch) + compute_psnr / compute_ssim (numpy)
├── batch_desmoke.py         # Phase 2 batch folder desmoking CLI (reuses DesmokeEngine)
├── eval_metrics.py          # Folder-level PSNR/SSIM evaluation CLI
├── main.py                  # Modular AMP training loop (AdamW + CosineAnnealingLR)
├── option.py                # CLI argument parser for main.py / test.py
├── requirements-app.txt     # Web app, inference, test, and lint dependencies
├── run_app.py               # Launcher for the combined FastAPI + static UI app
├── surgical_desmoker.py     # Standalone single-file implementation (synthetic + paired train/infer)
├── test.py                  # Single-image CLI inference saving clean and smoke maps
├── train.py                 # Modular paired training scaffold + --dry_run
├── video_desmoke.py         # Phase 2 frame-by-frame video desmoking CLI (optional cv2)
└── surgical-desmoker/       # Legacy nested copy of core scripts + requirements.txt
```

*(Note: there is currently no root `LICENSE` file or root `requirements.txt`; use `requirements-app.txt` for the web studio and test/lint tooling.)*

---

## Installation

```bash
git clone https://github.com/bugfreepranav/surgical-desmoker.git
cd surgical-desmoker

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements-app.txt
```

---

## Usage

### 1. Combined Web App (Phase 1: Image Studio)

```bash
# Default demo_untrained mode at http://127.0.0.1:8000
python run_app.py

# Load an explicit trained checkpoint (fails fast if the path does not exist)
python run_app.py --ckpt trained_models/best_checkpoint.pt

# Bind custom host/port or initialize untrained demo with pretrained MAE backbone
python run_app.py --host 127.0.0.1 --port 8000 --mae-pretrained
```

Key endpoints: `GET /`, `GET /api/health`, `GET /api/checkpoints`, `POST /api/checkpoint/load`, `POST /api/sample`, `POST /api/desmoke/image`, and `POST /api/desmoke/image/raw`.

### 2. Architecture Smoke Test, Training & CLI Inference

```bash
# Architecture & synthetic smoke shape check
python surgical_desmoker.py test

# Training on synthetic smoke (standalone or modular)
python surgical_desmoker.py train --clean_dir /path/to/clean_frames --epochs 300 --bs 8
python main.py --clean_dir /path/to/clean_frames --epochs 300 --batch_size 4

# Training on real paired data with validation PSNR and best-checkpoint saving
python surgical_desmoker.py train \
  --smoky_dir /path/to/train/smoky --clean_dir /path/to/train/clean \
  --val_smoky_dir /path/to/val/smoky --val_clean_dir /path/to/val/clean \
  --size 256 320 --epochs 50 --bs 4 --out trained_models/desmoker.pt

# CLI inference
python surgical_desmoker.py infer --ckpt trained_models/desmoker.pt --image smoky.png --out clean.png --size 256 320
python test.py --ckpt trained_models/latest.pt --test_image smoky.png --out_dir ./results
```

Public dataset candidates (with licence/access notes and unverified items flagged) are listed in [docs/DATASETS.md](docs/DATASETS.md).

### 3. Batch Image Desmoking CLI (Phase 2)

Process a folder of images (including nested subdirectories) through `DesmokeEngine` without overwriting existing outputs unless `--overwrite` is passed:

```bash
# Show all options
python batch_desmoke.py --help

# Run on a folder (prints WARNING in demo_untrained mode if no checkpoint is loaded)
python batch_desmoke.py --in_dir path/to/smoky_frames --out_dir path/to/desmoked_out

# With trained checkpoint, smoke map outputs, and overwrite enabled
python batch_desmoke.py \
  --in_dir path/to/smoky_frames --out_dir path/to/desmoked_out \
  --ckpt trained_models/best_checkpoint.pt --output_format png \
  --save_smoke_map --overwrite
```

Outputs preserve relative subdirectory paths as `{stem}_clean.{png|jpeg|webp}` (and `{stem}_smoke.png` when `--save_smoke_map` is passed). One corrupt image logs `FAIL` and does not abort the remaining files.

### 4. Video Desmoking CLI (Phase 2)

Requires optional `opencv-python` (listed in `surgical-desmoker/requirements.txt`, not installed in `.venv` by default):

```bash
# Optional dependency for reading/writing video files
pip install opencv-python

# Show all options
python video_desmoke.py --help

# Process a video preserving FPS and frame resolution (no audio track copied)
python video_desmoke.py --in_video path/to/smoky.mp4 --out_video path/to/clean.mp4 \
  --ckpt trained_models/best_checkpoint.pt --codec mp4v
```

Without a checkpoint, `video_desmoke.py` runs in `demo_untrained` mode and prints a `WARNING`. Real video encoding/decoding was not verified in this environment because `cv2` and `ffmpeg` are absent; the OpenCV-free frame pipeline is unit-tested in `tests/test_video.py`.

### 5. PSNR / SSIM Evaluation CLI

Compare a folder of desmoked predictions against clean ground-truth images matched by filename stem:

```bash
# Show all options
python eval_metrics.py --help

# Strict evaluation (fails on size or channel mismatch)
python eval_metrics.py --pred_dir path/to/predictions --gt_dir path/to/clean_gt

# Explicit resize and color conversion when inputs differ
python eval_metrics.py --pred_dir path/to/predictions --gt_dir path/to/clean_gt \
  --color_mode rgb --resize to-gt --win_size 11
```

Outputs per-image and mean PSNR (dB) and SSIM, reporting unmatched image counts. Identical images return `inf` PSNR and `1.0` SSIM.

---

## Testing & Linting

```bash
# Windows PowerShell (or activate .venv first and run pytest / ruff directly)
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m ruff check app tests run_app.py batch_desmoke.py video_desmoke.py eval_metrics.py train.py utils
```

---

## Roadmap

- **Phase 1 — Image Studio (Done):** FastAPI backend, static UI, checkpoint auto-detection/upload, latency telemetry, and unit/API tests (`demo_untrained` until trained weights are added).
- **Phase 2 — Batch & Video CLIs (Done for CLIs; partial overall):** Batch image CLI (`batch_desmoke.py`) and frame-by-frame video CLI (`video_desmoke.py`, optional `opencv-python`) are implemented; temporal consistency, audio preservation, and web-UI video upload remain future work.
- **Phase 3 — Real-Time Low-Latency Streaming (Scaffold only):** `WS /ws/desmoke` endpoint with `drop_oldest` backpressure and 4 MB limit is implemented and tested on synthetic frames (see [docs/STREAMING.md](docs/STREAMING.md)). UI hook-up, real-time FPS targets, and GPU acceleration (FP16/BF16, `torch.compile`, ONNX/TensorRT) remain future work.

Known bugs and risks from static review of `app/`, `eval_metrics.py`, and `utils/` are tracked in [docs/BUG_REVIEW.md](docs/BUG_REVIEW.md).

---

## Citation

If you use this reimplementation, please cite the original paper:

```bibtex
@article{seeing_through_smoke_2026,
  title   = {Seeing Through Smoke: Surgical Desmoking for Improved Visual Perception},
  journal = {arXiv preprint arXiv:2603.25867},
  year    = {2026}
}
```
