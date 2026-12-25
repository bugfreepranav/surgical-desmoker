"""Measured FPS and per-stage latency benchmark for DesmokeEngine.

Runs synthetic RGB frames through `DesmokeEngine.infer_rgb_array` with warmup
iterations and prints real measured timings (mean, median/p50, p95, min, max,
and estimated FPS) alongside machine and software metadata. Never invents data.
"""

from __future__ import annotations

import argparse
import platform
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from app.engine import MAX_MODEL_DIM, DesmokeEngine
from batch_desmoke import log_engine_status


@dataclass(frozen=True)
class SizeBenchmarkResult:
    height: int
    width: int
    warmup: int
    runs: int
    mode: str
    mean_total_ms: float
    p50_total_ms: float
    p95_total_ms: float
    min_total_ms: float
    max_total_ms: float
    mean_preprocess_ms: float
    mean_inference_ms: float
    mean_postprocess_ms: float
    fps: float


def parse_sizes(raw: str) -> list[tuple[int, int]]:
    """Parse comma-separated `HxW` sizes (e.g. `256x320,512x640`)."""
    parsed: list[tuple[int, int]] = []
    for token in raw.split(","):
        cleaned = token.strip().lower()
        if not cleaned:
            continue
        if "x" not in cleaned:
            raise ValueError(f"Invalid size '{token}'; expected HxW format (e.g. 256x320).")
        parts = cleaned.split("x", maxsplit=1)
        try:
            h, w = int(parts[0]), int(parts[1])
        except ValueError as exc:
            raise ValueError(f"Invalid size '{token}'; height and width must be integers.") from exc
        if h <= 0 or w <= 0 or h % 32 != 0 or w % 32 != 0:
            raise ValueError(f"Size {h}x{w} must be positive multiples of 32.")
        if h > MAX_MODEL_DIM or w > MAX_MODEL_DIM:
            raise ValueError(f"Size {h}x{w} must not exceed {MAX_MODEL_DIM}.")
        parsed.append((h, w))
    if not parsed:
        raise ValueError("Provide at least one resolution in --sizes.")
    return parsed


def run_benchmark(
    engine: DesmokeEngine,
    sizes: list[tuple[int, int]],
    warmup: int = 2,
    runs: int = 5,
) -> list[SizeBenchmarkResult]:
    """Run warmup + timed synthetic-frame passes for each `(H, W)` resolution."""
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}.")
    if runs < 1:
        raise ValueError(f"runs must be >= 1, got {runs}.")

    mode, _, _ = log_engine_status(engine)
    results: list[SizeBenchmarkResult] = []
    rng = np.random.default_rng(0)

    for h, w in sizes:
        frame = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        for _ in range(warmup):
            engine.infer_rgb_array(frame, target_size=(h, w))

        totals: list[float] = []
        pres: list[float] = []
        infs: list[float] = []
        posts: list[float] = []
        for _ in range(runs):
            res = engine.infer_rgb_array(frame, target_size=(h, w))
            totals.append(res.total_ms)
            pres.append(res.preprocess_ms)
            infs.append(res.inference_ms)
            posts.append(res.postprocess_ms)

        mean_total = float(np.mean(totals))
        results.append(
            SizeBenchmarkResult(
                height=h,
                width=w,
                warmup=warmup,
                runs=runs,
                mode=mode,
                mean_total_ms=round(mean_total, 2),
                p50_total_ms=round(float(np.percentile(totals, 50)), 2),
                p95_total_ms=round(float(np.percentile(totals, 95)), 2),
                min_total_ms=round(float(np.min(totals)), 2),
                max_total_ms=round(float(np.max(totals)), 2),
                mean_preprocess_ms=round(float(np.mean(pres)), 2),
                mean_inference_ms=round(float(np.mean(infs)), 2),
                mean_postprocess_ms=round(float(np.mean(posts)), 2),
                fps=round(1000.0 / max(mean_total, 1e-3), 3),
            )
        )
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark measured DesmokeEngine latency and FPS across resolutions."
    )
    parser.add_argument(
        "--sizes",
        type=str,
        default="256x320,512x640",
        help="Comma-separated HxW resolutions (multiples of 32, default: 256x320,512x640).",
    )
    parser.add_argument("--warmup", type=int, default=2, help="Warmup passes per size (default: 2).")
    parser.add_argument("--runs", type=int, default=5, help="Timed passes per size (default: 5).")
    parser.add_argument("--ckpt", type=Path, default=None, help="Optional trained .pt/.pth/.ckpt checkpoint.")
    parser.add_argument("--device", type=str, default=None, help="Torch device (e.g. cpu, cuda).")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        sizes = parse_sizes(args.sizes)
        engine = DesmokeEngine(
            checkpoint_path=args.ckpt,
            img_size=sizes[0],
            device=args.device,
            auto_discover=(args.ckpt is None),
        )
        print(
            f"Machine: {platform.platform()} | Python {platform.python_version()} | "
            f"PyTorch {torch.__version__} | CUDA available: {torch.cuda.is_available()}"
        )
        results = run_benchmark(engine, sizes=sizes, warmup=args.warmup, runs=args.runs)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("-" * 92)
    print(
        f"{'Size':<10} {'Runs':>5} {'Mean ms':>9} {'P50 ms':>9} {'P95 ms':>9} "
        f"{'Pre ms':>8} {'Inf ms':>9} {'Post ms':>8} {'FPS':>7}"
    )
    print("-" * 92)
    for r in results:
        print(
            f"{r.height}x{r.width:<5} {r.runs:>5} {r.mean_total_ms:>9.2f} {r.p50_total_ms:>9.2f} "
            f"{r.p95_total_ms:>9.2f} {r.mean_preprocess_ms:>8.2f} {r.mean_inference_ms:>9.2f} "
            f"{r.mean_postprocess_ms:>8.2f} {r.fps:>7.3f}"
        )
    print("-" * 92)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
