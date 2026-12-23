"""Evaluate desmoked output images against ground-truth clean frames (PSNR / SSIM)."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

from utils.metrics import compute_psnr, compute_ssim

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
ColorMode = Literal["auto", "rgb", "gray"]
ResizeMode = Literal["error", "to-gt", "to-pred"]


@dataclass(frozen=True)
class ImageMetricResult:
    stem: str
    pred_name: str
    gt_name: str
    shape: tuple[int, ...]
    psnr: float
    ssim: float


def _index_images(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")
    indexed: dict[str, Path] = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        rel_key = path.relative_to(directory).with_suffix("").as_posix()
        if rel_key in indexed:
            raise ValueError(
                f"Duplicate image key '{rel_key}' in {directory}: "
                f"{indexed[rel_key].name} and {path.name}."
            )
        indexed[rel_key] = path
    return indexed


def _load_image(path: Path, color_mode: ColorMode) -> np.ndarray:
    with Image.open(path) as img:
        if img.mode.startswith(("I", "F")):
            raise ValueError(
                f"Unsupported high-bit-depth or float image mode '{img.mode}' for '{path.name}'; "
                "convert inputs to 8-bit PNG/JPEG/TIFF before running eval_metrics.py."
            )
        if color_mode == "rgb":
            return np.asarray(img.convert("RGB"), dtype=np.uint8)
        if color_mode == "gray":
            return np.asarray(img.convert("L"), dtype=np.uint8)
        if img.mode in ("L", "1"):
            return np.asarray(img.convert("L"), dtype=np.uint8)
        if img.mode == "RGB":
            return np.asarray(img, dtype=np.uint8)
        raise ValueError(
            f"Unsupported image mode '{img.mode}' for '{path.name}' in color_mode='auto'; "
            "pass --color_mode rgb or --color_mode gray."
        )


def _align_images(
    pred_arr: np.ndarray,
    gt_arr: np.ndarray,
    stem: str,
    color_mode: ColorMode,
    resize_mode: ResizeMode,
) -> tuple[np.ndarray, np.ndarray]:
    pred_c = 1 if pred_arr.ndim == 2 else pred_arr.shape[2]
    gt_c = 1 if gt_arr.ndim == 2 else gt_arr.shape[2]
    if pred_c != gt_c:
        raise ValueError(
            f"Channel mismatch for '{stem}': pred {pred_arr.shape} vs gt {gt_arr.shape} "
            f"(color_mode='{color_mode}'); pass --color_mode rgb or --color_mode gray."
        )

    pred_hw = pred_arr.shape[:2]
    gt_hw = gt_arr.shape[:2]
    if pred_hw != gt_hw:
        if resize_mode == "error":
            raise ValueError(
                f"Size mismatch for '{stem}': pred {pred_hw} vs gt {gt_hw}. "
                "Pass --resize to-gt or --resize to-pred to align dimensions explicitly."
            )
        if resize_mode == "to-gt":
            target_wh = (gt_hw[1], gt_hw[0])
            pred_arr = np.asarray(
                Image.fromarray(pred_arr).resize(target_wh, Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
        elif resize_mode == "to-pred":
            target_wh = (pred_hw[1], pred_hw[0])
            gt_arr = np.asarray(
                Image.fromarray(gt_arr).resize(target_wh, Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
    return pred_arr, gt_arr


def evaluate_directories(
    pred_dir: Path,
    gt_dir: Path,
    color_mode: ColorMode = "auto",
    resize_mode: ResizeMode = "error",
    win_size: int = 11,
) -> tuple[list[ImageMetricResult], list[str], list[str]]:
    """Compare images matched by filename stem across ``pred_dir`` and ``gt_dir``."""
    pred_map = _index_images(pred_dir)
    gt_map = _index_images(gt_dir)

    matched_stems = sorted(set(pred_map) & set(gt_map))
    only_pred = sorted(set(pred_map) - set(gt_map))
    only_gt = sorted(set(gt_map) - set(pred_map))
    if not matched_stems:
        raise ValueError(
            f"No matching image stems found between pred_dir ({len(pred_map)} images) "
            f"and gt_dir ({len(gt_map)} images)."
        )

    results: list[ImageMetricResult] = []
    for stem in matched_stems:
        pred_path, gt_path = pred_map[stem], gt_map[stem]
        pred_arr = _load_image(pred_path, color_mode=color_mode)
        gt_arr = _load_image(gt_path, color_mode=color_mode)
        pred_arr, gt_arr = _align_images(pred_arr, gt_arr, stem, color_mode, resize_mode)

        psnr_val = compute_psnr(pred_arr, gt_arr, data_range=255.0)
        ssim_val = compute_ssim(pred_arr, gt_arr, data_range=255.0, win_size=win_size)
        results.append(
            ImageMetricResult(
                stem=stem,
                pred_name=pred_path.name,
                gt_name=gt_path.name,
                shape=pred_arr.shape,
                psnr=psnr_val,
                ssim=ssim_val,
            )
        )
    return results, only_pred, only_gt


def _format_psnr(value: float) -> str:
    return "inf" if math.isinf(value) else f"{value:.4f}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute per-image and mean PSNR/SSIM between desmoked predictions and clean ground truth."
    )
    parser.add_argument("--pred_dir", type=Path, required=True, help="Directory containing desmoked output images.")
    parser.add_argument("--gt_dir", type=Path, required=True, help="Directory containing ground-truth clean images.")
    parser.add_argument(
        "--color_mode",
        choices=("auto", "rgb", "gray"),
        default="auto",
        help="Image channel mode: auto (require matching RGB or grayscale), rgb, or gray.",
    )
    parser.add_argument(
        "--resize",
        choices=("error", "to-gt", "to-pred"),
        default="error",
        help="How to handle size mismatches between paired images (default: error).",
    )
    parser.add_argument(
        "--win_size",
        type=int,
        default=11,
        help="Odd Gaussian window size for SSIM (default: 11).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results, only_pred, only_gt = evaluate_directories(
        pred_dir=args.pred_dir,
        gt_dir=args.gt_dir,
        color_mode=args.color_mode,
        resize_mode=args.resize,
        win_size=args.win_size,
    )

    print(f"Matched pairs: {len(results)} (unmatched pred: {len(only_pred)}, unmatched gt: {len(only_gt)})")
    print(f"Options: color_mode={args.color_mode}, resize={args.resize}, win_size={args.win_size}")
    print("-" * 72)
    print(f"{'Stem':<32} {'Shape':<14} {'PSNR (dB)':>10} {'SSIM':>10}")
    print("-" * 72)
    for r in results:
        shape_str = "x".join(str(d) for d in r.shape)
        print(f"{r.stem:<32} {shape_str:<14} {_format_psnr(r.psnr):>10} {r.ssim:>10.4f}")

    psnrs = [r.psnr for r in results]
    ssims = [r.ssim for r in results]
    mean_psnr = float("inf") if any(math.isinf(v) for v in psnrs) else float(np.mean(psnrs))
    mean_ssim = float(np.mean(ssims))
    inf_count = sum(1 for v in psnrs if math.isinf(v))
    print("-" * 72)
    suffix = f" ({inf_count} identical)" if inf_count else ""
    print(f"{'MEAN':<32} {'':<14} {_format_psnr(mean_psnr):>10} {mean_ssim:>10.4f}{suffix}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
