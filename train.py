"""Modular training scaffold for SurgicalDesmoker (paired smoky/clean frames).

Saves raw `model.state_dict()` checkpoints atomically so they load directly in
`app/engine.py` (`DesmokeEngine`), `batch_desmoke.py`, and `video_desmoke.py`
with `weights_only=True`. Validation reuses `utils.metrics.compute_psnr` and
`utils.metrics.compute_ssim`.

Use `--dry_run` to exercise the training, validation, and checkpoint loop on
tiny synthetic images with no dataset or pretrained-weight downloads.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from app.engine import MAX_MODEL_DIM, DesmokeEngine
from eval_metrics import _index_images
from models.desmoker import SurgicalDesmoker
from utils.metrics import compute_psnr, compute_ssim


@dataclass(frozen=True)
class TrainSummary:
    epochs_run: int
    last_loss: float
    val_psnr: float | None
    val_ssim: float | None
    checkpoint_path: str | None
    dry_run: bool


def _validate_size(img_size: tuple[int, int]) -> tuple[int, int]:
    h, w = img_size
    if h <= 0 or w <= 0 or h % 32 != 0 or w % 32 != 0:
        raise ValueError(f"img_size must be positive multiples of 32, got {img_size}.")
    if h > MAX_MODEL_DIM or w > MAX_MODEL_DIM:
        raise ValueError(f"img_size must not exceed {MAX_MODEL_DIM}, got {img_size}.")
    return h, w


class PairedSmokeDataset(Dataset):
    """Paired smoky/clean image dataset matched by relative path without extension."""

    def __init__(
        self,
        smoky_dir: Path,
        clean_dir: Path,
        size: tuple[int, int] = (512, 640),
        train: bool = True,
    ) -> None:
        self.size = _validate_size(size)
        self.train = train
        smoky_map = _index_images(Path(smoky_dir))
        clean_map = _index_images(Path(clean_dir))
        self.keys = sorted(set(smoky_map) & set(clean_map))
        if not self.keys:
            raise ValueError(
                f"No matching smoky/clean image pairs found between "
                f"'{smoky_dir}' ({len(smoky_map)} files) and '{clean_dir}' ({len(clean_map)} files)."
            )
        self.smoky_map = smoky_map
        self.clean_map = clean_map

    def __len__(self) -> int:
        return len(self.keys)

    def _load(self, path: Path) -> torch.Tensor:
        with Image.open(path) as img:
            resized = img.convert("RGB").resize((self.size[1], self.size[0]), Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32) / 255.0
        return torch.from_numpy(arr.copy()).permute(2, 0, 1)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = self.keys[idx]
        smoky = self._load(self.smoky_map[key])
        clean = self._load(self.clean_map[key])
        if self.train and random.random() < 0.5:
            smoky = smoky.flip(-1)
            clean = clean.flip(-1)
        # Paired datasets usually lack explicit smoke masks; derive proxy from intensity delta.
        smoke_target = (smoky - clean).abs().mean(dim=0, keepdim=True).clamp(0.0, 1.0)
        return smoky, clean, smoke_target


def save_checkpoint_atomic(model: torch.nn.Module, out_path: Path) -> Path:
    """Save `model.state_dict()` atomically via temp file + `os.replace`."""
    resolved = Path(out_path).resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_tmp = tempfile.mkstemp(prefix=".ckpt_", suffix=".tmp", dir=resolved.parent)
    os.close(fd)
    tmp_path = Path(raw_tmp)
    try:
        torch.save(model.state_dict(), tmp_path)
        os.replace(tmp_path, resolved)
        return resolved
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


@torch.no_grad()
def validate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    win_size: int = 11,
) -> tuple[float, float]:
    """Compute mean PSNR and SSIM using `utils.metrics` over a paired validation loader."""
    model.eval()
    psnrs: list[float] = []
    ssims: list[float] = []
    for smoky, clean, _ in loader:
        pred, _ = model(smoky.to(device))
        pred_np = pred.clamp(0.0, 1.0).cpu().permute(0, 2, 3, 1).numpy().astype(np.float64)
        clean_np = clean.clamp(0.0, 1.0).cpu().permute(0, 2, 3, 1).numpy().astype(np.float64)
        for p_img, c_img in zip(pred_np, clean_np, strict=True):
            psnrs.append(compute_psnr(p_img, c_img, data_range=1.0))
            ssims.append(compute_ssim(p_img, c_img, data_range=1.0, win_size=win_size))
    mean_psnr = float("inf") if any(math.isinf(v) for v in psnrs) else float(np.mean(psnrs))
    mean_ssim = float(np.mean(ssims))
    return mean_psnr, mean_ssim


def _create_synthetic_pair_dir(root: Path, count: int, size: tuple[int, int]) -> tuple[Path, Path]:
    h, w = size
    smoky_dir = root / "smoky"
    clean_dir = root / "clean"
    smoky_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for idx in range(count):
        clean = rng.integers(30, 200, size=(h, w, 3), dtype=np.uint8)
        haze = np.full_like(clean, 220)
        smoky = np.clip(0.7 * clean + 0.3 * haze, 0, 255).astype(np.uint8)
        Image.fromarray(clean).save(clean_dir / f"syn_{idx:03d}.png")
        Image.fromarray(smoky).save(smoky_dir / f"syn_{idx:03d}.png")
    return smoky_dir, clean_dir


def run_training(
    smoky_dir: Path,
    clean_dir: Path,
    val_smoky_dir: Path | None = None,
    val_clean_dir: Path | None = None,
    ckpt_out: Path | None = None,
    img_size: tuple[int, int] = (512, 640),
    epochs: int = 50,
    lr: float = 1e-5,
    batch_size: int = 4,
    smoke_w: float = 0.1,
    workers: int = 0,
    device_str: str | None = None,
    pretrained: bool = False,
    amp: bool = False,
    dry_run: bool = False,
) -> TrainSummary:
    """Train SurgicalDesmoker on paired frames and save a DesmokeEngine-compatible checkpoint."""
    size = _validate_size(img_size)
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}.")
    if lr <= 0.0:
        raise ValueError(f"lr must be positive, got {lr}.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if smoke_w < 0.0:
        raise ValueError(f"smoke_w must be >= 0, got {smoke_w}.")
    if (val_smoky_dir is None) != (val_clean_dir is None):
        raise ValueError("val_smoky_dir and val_clean_dir must be provided together.")

    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = bool(amp) and device.type == "cuda"

    train_ds = PairedSmokeDataset(smoky_dir, clean_dir, size=size, train=not dry_run)
    effective_bs = min(batch_size, len(train_ds))
    train_dl = DataLoader(train_ds, batch_size=effective_bs, shuffle=True, num_workers=workers)

    val_dl: DataLoader | None = None
    if val_smoky_dir is not None and val_clean_dir is not None:
        val_ds = PairedSmokeDataset(val_smoky_dir, val_clean_dir, size=size, train=False)
        val_dl = DataLoader(val_ds, batch_size=min(batch_size, len(val_ds)), shuffle=False, num_workers=workers)

    model = SurgicalDesmoker(img_size=size, pretrained=pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=min(lr, 1e-7))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_psnr = -math.inf
    last_loss = 0.0
    last_val_psnr: float | None = None
    last_val_ssim: float | None = None
    saved_path: str | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0
        for smoky, clean, smoke_gt in train_dl:
            smoky = smoky.to(device)
            clean = clean.to(device)
            smoke_gt = smoke_gt.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                pred_j, pred_s = model(smoky)
            loss = F.l1_loss(pred_j.float(), clean) + smoke_w * F.l1_loss(pred_s.float(), smoke_gt)
            if not torch.isfinite(loss):
                raise RuntimeError("Loss became NaN/inf; lower --lr or disable --amp.")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            steps += 1

        scheduler.step()
        last_loss = running_loss / max(steps, 1)
        msg = f"Epoch [{epoch}/{epochs}] loss={last_loss:.4f}"

        if val_dl is not None:
            vp, vs = validate_model(model, val_dl, device=device)
            last_val_psnr, last_val_ssim = vp, vs
            psnr_str = "inf" if math.isinf(vp) else f"{vp:.2f}"
            msg += f" val_psnr={psnr_str} dB val_ssim={vs:.4f}"
            if ckpt_out is not None and vp > best_psnr:
                best_psnr = vp
                saved_path = str(save_checkpoint_atomic(model, ckpt_out))
                msg += " (saved best)"
        elif ckpt_out is not None:
            saved_path = str(save_checkpoint_atomic(model, ckpt_out))
            msg += " (saved)"

        print(msg, flush=True)

    return TrainSummary(
        epochs_run=epochs,
        last_loss=last_loss,
        val_psnr=last_val_psnr,
        val_ssim=last_val_ssim,
        checkpoint_path=saved_path,
        dry_run=dry_run,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train SurgicalDesmoker (ViT-B + DPT) on paired smoky/clean image folders."
    )
    parser.add_argument("--data_dir", type=Path, default=None, help="Root folder containing smoky/ and clean/ subdirs.")
    parser.add_argument("--smoky_dir", type=Path, default=None, help="Explicit folder of smoky training frames.")
    parser.add_argument("--clean_dir", type=Path, default=None, help="Explicit folder of clean training frames.")
    parser.add_argument("--val_smoky_dir", type=Path, default=None, help="Optional folder of smoky validation frames.")
    parser.add_argument("--val_clean_dir", type=Path, default=None, help="Optional folder of clean validation frames.")
    parser.add_argument("--ckpt_out", type=Path, default=None, help="Output .pt checkpoint path (default: trained_models/best_checkpoint.pt).")
    parser.add_argument("--img_h", type=int, default=None, help="Model height (positive multiple of 32; 64 in --dry_run, 512 otherwise).")
    parser.add_argument("--img_w", type=int, default=None, help="Model width (positive multiple of 32; 64 in --dry_run, 640 otherwise).")
    parser.add_argument("--epochs", type=int, default=None, help="Number of epochs (1 in --dry_run, 50 otherwise).")
    parser.add_argument("--lr", type=float, default=1e-5, help="AdamW learning rate (default: 1e-5).")
    parser.add_argument("--batch_size", type=int, default=4, help="Training batch size (default: 4).")
    parser.add_argument("--smoke_w", type=float, default=0.1, help="Weight on smoke-map L1 loss (default: 0.1).")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader worker processes (default: 0).")
    parser.add_argument("--device", type=str, default=None, help="Torch device (e.g. cpu, cuda).")
    parser.add_argument("--pretrained", action="store_true", help="Load pretrained ImageNet MAE ViT weights (downloads weights).")
    parser.add_argument("--amp", action="store_true", help="Enable fp16 autocast on CUDA.")
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Run 1 synthetic end-to-end epoch (no dataset or pretrained downloads; not real training metrics).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if (args.img_h is None) != (args.img_w is None):
        print("Error: --img_h and --img_w must be provided together.", file=sys.stderr)
        return 2
    if (args.smoky_dir is None) != (args.clean_dir is None):
        print("Error: --smoky_dir and --clean_dir must be provided together.", file=sys.stderr)
        return 2
    if (args.val_smoky_dir is None) != (args.val_clean_dir is None):
        print("Error: --val_smoky_dir and --val_clean_dir must be provided together.", file=sys.stderr)
        return 2

    try:
        if args.dry_run:
            img_size = (args.img_h, args.img_w) if args.img_h is not None and args.img_w is not None else (64, 64)
            epochs = args.epochs if args.epochs is not None else 1
            print(
                "[DRY-RUN] Using synthetic random images and pretrained=False. "
                "Output numbers verify pipeline wiring only and are NOT real training results."
            )
            with tempfile.TemporaryDirectory(prefix="desmoker_dry_run_") as tmp_dir_str:
                tmp_root = Path(tmp_dir_str)
                tr_smoky, tr_clean = _create_synthetic_pair_dir(tmp_root / "train", count=2, size=img_size)
                va_smoky, va_clean = _create_synthetic_pair_dir(tmp_root / "val", count=2, size=img_size)
                ckpt_target = args.ckpt_out if args.ckpt_out is not None else (tmp_root / "dry_run.pt")
                summary = run_training(
                    smoky_dir=tr_smoky,
                    clean_dir=tr_clean,
                    val_smoky_dir=va_smoky,
                    val_clean_dir=va_clean,
                    ckpt_out=ckpt_target,
                    img_size=img_size,
                    epochs=epochs,
                    lr=args.lr,
                    batch_size=min(args.batch_size, 2),
                    smoke_w=args.smoke_w,
                    workers=0,
                    device_str=args.device or "cpu",
                    pretrained=False,
                    amp=False,
                    dry_run=True,
                )
                if summary.checkpoint_path is not None:
                    engine = DesmokeEngine(
                        checkpoint_path=summary.checkpoint_path,
                        auto_discover=False,
                        device=args.device or "cpu",
                    )
                    status = engine.get_status()
                    print(
                        f"[DRY-RUN] Checkpoint verified in DesmokeEngine: "
                        f"mode={status['mode']} variant={status['model_variant']} "
                        f"size={status['img_h']}x{status['img_w']}"
                    )
            return 0

        if args.smoky_dir is not None and args.clean_dir is not None:
            smoky_dir, clean_dir = args.smoky_dir, args.clean_dir
        elif args.data_dir is not None:
            smoky_dir, clean_dir = args.data_dir / "smoky", args.data_dir / "clean"
        else:
            print("Error: Provide --data_dir (with smoky/ and clean/), --smoky_dir/--clean_dir, or --dry_run.", file=sys.stderr)
            return 2

        img_size = (args.img_h, args.img_w) if args.img_h is not None and args.img_w is not None else (512, 640)
        epochs = args.epochs if args.epochs is not None else 50
        ckpt_target = args.ckpt_out if args.ckpt_out is not None else Path("trained_models/best_checkpoint.pt")
        run_training(
            smoky_dir=smoky_dir,
            clean_dir=clean_dir,
            val_smoky_dir=args.val_smoky_dir,
            val_clean_dir=args.val_clean_dir,
            ckpt_out=ckpt_target,
            img_size=img_size,
            epochs=epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            smoke_w=args.smoke_w,
            workers=args.workers,
            device_str=args.device,
            pretrained=args.pretrained,
            amp=args.amp,
            dry_run=False,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
