# Training Guide (`train.py`)

Step-by-step instructions for training Pranav's solo `SurgicalDesmoker` (`ViT-B MAE` + `DPTDecoder` + `DesmokeHead`) model and loading checkpoints into Phase 1 Image Studio and the Phase 2 CLIs.

> **Current Status (Honest):** There are **no trained checkpoints**, **no local datasets**, and **no real training metrics or evaluation results** in this repository yet. The web studio, `batch_desmoke.py`, and `video_desmoke.py` all run in `demo_untrained` mode until a trained checkpoint is supplied.

---

## Step 1 — Verify Dataset Licence & Access Terms First

Before downloading any dataset, check the official licence and access terms summarized in [DATASETS.md](DATASETS.md):

1. Review whether the dataset allows your intended use (e.g., `CC BY-NC-SA 4.0` non-commercial restrictions on `DeSmoke-LAP` and `Cholec80`, `Apache-2.0` reported on `DesmokeData`, and **Unverified** terms on `SeeThroughSmoke` and `STSVD`).
2. Confirm whether registration/approval is required before downloading.
3. Never commit raw datasets or checkpoints into Git.

---

## Step 2 — Place Data in Gitignored Directories

`train.py` expects **paired** smoky and clean images matched by relative path (without extension), so nested sequences like `seq1/0001.png` work cleanly:

```text
data/
├── smoky/
│   ├── seq1/0001.png
│   └── seq1/0002.png
└── clean/
    ├── seq1/0001.png
    └── seq1/0002.png
```

All of `datasets/`, `data/clean_frames/`, `data/smoky/`, `data/clean/`, `trained_models/*.pt`, `*.pth`, `*.ckpt`, and `results/` are ignored by `.gitignore`.

*(For clean-only datasets without paired smoky frames, use the synthetic smoke pipeline in `main.py` or `surgical_desmoker.py train --clean_dir ...` instead.)*

---

## Step 3 — Verify Pipeline Wiring with `--dry_run`

Runs 1 synthetic epoch on tiny `64×64` generated images with `pretrained=False` (no dataset or weight downloads). Numbers printed during `--dry_run` verify wiring only and are **not** real training metrics:

```bash
python train.py --dry_run --device cpu
```

---

## Step 4 — Run Real Training

On a CUDA GPU machine (recommended):

```bash
python train.py \
  --data_dir data \
  --val_smoky_dir datasets/val/smoky \
  --val_clean_dir datasets/val/clean \
  --img_h 256 --img_w 320 \
  --epochs 50 --batch_size 4 --lr 1e-5 \
  --pretrained --amp \
  --ckpt_out trained_models/best_checkpoint.pt
```

Notes:
- `--pretrained` downloads `vit_base_patch16_224.mae` weights via `timm`. Omit it only for offline smoke tests.
- `--img_h` and `--img_w` must be positive multiples of 32 (max `2048`).
- Validation logs mean PSNR (dB) and SSIM per epoch using `utils/metrics.py` (`compute_psnr`, `compute_ssim`).
- `train.py` saves raw `model.state_dict()` atomically via temp file + `os.replace` only when validation PSNR improves (or each epoch if no validation set is provided).

*(Note: After reconciling with `origin/master` commit `69d1fad`, `surgical_desmoker.py` also supports `--amp`, `--lr`, `--lr_head`, and a NaN guard for standalone training; see [MERGE_PLAN.md](MERGE_PLAN.md).)*

---

## Step 5 — Expected Outputs & Evaluation

- Checkpoint saved to `trained_models/best_checkpoint.pt` (or `--ckpt_out`).
- Console logs show per-epoch `loss`, plus `val_psnr` and `val_ssim` when validation folders are supplied.
- To evaluate saved prediction images against held-out clean ground truth:

```bash
python batch_desmoke.py \
  --in_dir datasets/test/smoky --out_dir results/test_pred \
  --ckpt trained_models/best_checkpoint.pt

python eval_metrics.py \
  --pred_dir results/test_pred --gt_dir datasets/test/clean
```

---

## Step 6 — Load the Checkpoint into Image Studio & CLIs

`train.py` checkpoints use `models/desmoker.py` (`"modular"` variant), so `DesmokeEngine` auto-detects the architecture and training resolution from `vit.pos_embed` and loads safely with `weights_only=True`:

```bash
# Phase 1 Image Studio (also auto-discovers best/latest checkpoints in trained_models/)
python run_app.py --ckpt trained_models/best_checkpoint.pt

# Phase 2 batch image CLI
python batch_desmoke.py --in_dir path/to/smoky --out_dir results/batch \
  --ckpt trained_models/best_checkpoint.pt

# Phase 2 video CLI (requires optional opencv-python)
python video_desmoke.py --in_video path/to/smoky.mp4 --out_video results/clean.mp4 \
  --ckpt trained_models/best_checkpoint.pt
```

Or upload/select `best_checkpoint.pt` inside the Image Studio **Model & Checkpoint** panel.
