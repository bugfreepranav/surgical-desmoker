"""Phase 2 batch image desmoking CLI reusing DesmokeEngine."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from app.engine import DesmokeEngine, OutputFormat, decode_image_bytes
from eval_metrics import IMAGE_EXTENSIONS


@dataclass(frozen=True)
class BatchSummary:
    mode: str
    checkpoint_name: str | None
    device: str
    total: int
    processed: int
    skipped: int
    failed: int
    failed_files: list[str]


def _save_array(arr: np.ndarray, out_path: Path, fmt: OutputFormat) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_fmt = {"png": "PNG", "jpeg": "JPEG", "webp": "WEBP"}[fmt]
    save_kwargs: dict[str, Any] = {}
    if fmt in ("jpeg", "webp"):
        save_kwargs["quality"] = 92
    if fmt == "png":
        save_kwargs["compress_level"] = 3
    Image.fromarray(arr).save(out_path, format=pil_fmt, **save_kwargs)


def _discover_images(in_dir: Path) -> list[Path]:
    if not in_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {in_dir}")
    return sorted(
        p for p in in_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def log_engine_status(engine: DesmokeEngine) -> tuple[str, str | None, str]:
    """Print active engine configuration and warn clearly in demo_untrained mode."""
    status = engine.get_status()
    mode = str(status["mode"])
    ckpt_name = status["checkpoint_name"]
    device = str(status["device"])
    print(
        f"Engine mode: {mode} | variant: {status['model_variant']} | "
        f"device: {device} | model size: {status['img_h']}x{status['img_w']} | "
        f"checkpoint: {ckpt_name or 'None (untrained weights)'}"
    )
    if mode == "demo_untrained":
        print(
            "WARNING: Running in demo_untrained mode (no trained checkpoint loaded). "
            "Outputs are untrained pipeline outputs, not calibrated desmoked results."
        )
    return mode, ckpt_name, device


def run_batch(
    in_dir: Path,
    out_dir: Path,
    engine: DesmokeEngine,
    output_format: OutputFormat = "png",
    overwrite: bool = False,
    preserve_aspect: bool = False,
    save_smoke_map: bool = False,
    target_size: tuple[int, int] | None = None,
) -> BatchSummary:
    """Process all supported images under ``in_dir`` into ``out_dir`` with per-file isolation."""
    files = _discover_images(in_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mode, ckpt_name, device = log_engine_status(engine)

    if not files:
        print(f"No supported images found in {in_dir}.")
        print("Summary: total=0 processed=0 skipped=0 failed=0")
        return BatchSummary(
            mode=mode,
            checkpoint_name=ckpt_name,
            device=device,
            total=0,
            processed=0,
            skipped=0,
            failed=0,
            failed_files=[],
        )

    processed = 0
    skipped = 0
    failed_files: list[str] = []
    latencies_ms: list[float] = []

    for idx, src in enumerate(files, start=1):
        rel = src.relative_to(in_dir)
        clean_out = out_dir / rel.parent / f"{src.stem}_clean.{output_format}"
        smoke_out = out_dir / rel.parent / f"{src.stem}_smoke.png"

        existing_targets = [p for p in ([clean_out] + ([smoke_out] if save_smoke_map else [])) if p.exists()]
        if existing_targets and not overwrite:
            skipped += 1
            print(f"[{idx}/{len(files)}] SKIP  {rel.as_posix()} (output exists; use --overwrite to replace)")
            continue

        try:
            pil_img = decode_image_bytes(src.read_bytes())
            result = engine.infer_rgb_array(
                np.asarray(pil_img),
                target_size=target_size,
                preserve_aspect=preserve_aspect,
            )
            _save_array(result.clean_rgb, clean_out, output_format)
            if save_smoke_map:
                _save_array(result.smoke_gray, smoke_out, "png")
            processed += 1
            latencies_ms.append(result.total_ms)
            print(
                f"[{idx}/{len(files)}] OK    {rel.as_posix()} -> {clean_out.relative_to(out_dir).as_posix()} "
                f"({result.total_ms:.1f} ms)"
            )
        except (OSError, ValueError, RuntimeError) as exc:
            failed_files.append(rel.as_posix())
            print(f"[{idx}/{len(files)}] FAIL  {rel.as_posix()}: {exc}", file=sys.stderr)

    failed = len(failed_files)
    mean_ms_note = f" mean_ms={float(np.mean(latencies_ms)):.1f}" if latencies_ms else ""
    print(f"Summary: total={len(files)} processed={processed} skipped={skipped} failed={failed}{mean_ms_note}")
    return BatchSummary(
        mode=mode,
        checkpoint_name=ckpt_name,
        device=device,
        total=len(files),
        processed=processed,
        skipped=skipped,
        failed=failed,
        failed_files=failed_files,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Batch desmoke a folder of images using DesmokeEngine (Phase 2 batch CLI)."
    )
    parser.add_argument("--in_dir", type=Path, required=True, help="Input directory containing smoky images.")
    parser.add_argument("--out_dir", type=Path, required=True, help="Output directory for desmoked images.")
    parser.add_argument("--ckpt", type=Path, default=None, help="Optional path to trained .pt/.pth/.ckpt checkpoint.")
    parser.add_argument(
        "--output_format",
        choices=("png", "jpeg", "webp"),
        default="png",
        help="Format for restored clean outputs (default: png).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files (default: skip existing outputs).",
    )
    parser.add_argument(
        "--preserve_aspect",
        action="store_true",
        help="Preserve aspect ratio using edge padding instead of direct resize.",
    )
    parser.add_argument(
        "--save_smoke_map",
        action="store_true",
        help="Also save estimated grayscale smoke maps as {stem}_smoke.png.",
    )
    parser.add_argument("--img_h", type=int, default=None, help="Optional override model height (multiple of 32).")
    parser.add_argument("--img_w", type=int, default=None, help="Optional override model width (multiple of 32).")
    parser.add_argument("--device", type=str, default=None, help="Optional torch device (e.g. cpu, cuda).")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if (args.img_h is None) != (args.img_w is None):
        print("Error: --img_h and --img_w must be provided together.", file=sys.stderr)
        return 2
    target_size = (args.img_h, args.img_w) if args.img_h is not None and args.img_w is not None else None

    try:
        engine = DesmokeEngine(
            checkpoint_path=args.ckpt,
            img_size=target_size or (512, 640),
            device=args.device,
            auto_discover=(args.ckpt is None),
        )
        summary = run_batch(
            in_dir=args.in_dir,
            out_dir=args.out_dir,
            engine=engine,
            output_format=args.output_format,
            overwrite=args.overwrite,
            preserve_aspect=args.preserve_aspect,
            save_smoke_map=args.save_smoke_map,
            target_size=target_size,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 1 if summary.failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
