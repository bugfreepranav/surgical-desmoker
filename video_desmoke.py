"""Phase 2 video desmoking CLI reusing DesmokeEngine and batch status logging.

Frame processing (`desmoke_frame_stream`) has no OpenCV dependency so it can be
tested and reused directly. Video file I/O requires `opencv-python` (`cv2`,
listed in `surgical-desmoker/requirements.txt`) and does not copy audio tracks.
"""

from __future__ import annotations

import argparse
import importlib
import math
import os
import sys
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.engine import DesmokeEngine
from batch_desmoke import log_engine_status


@dataclass(frozen=True)
class VideoSummary:
    mode: str
    checkpoint_name: str | None
    device: str
    frames_processed: int
    fps: float
    width: int
    height: int
    mean_ms: float


def _require_cv2() -> Any:
    try:
        return importlib.import_module("cv2")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "OpenCV (cv2) is required to read and write video files, but it is not installed "
            "in this environment. Install it with: pip install opencv-python "
            "(already listed in surgical-desmoker/requirements.txt)."
        ) from exc


def desmoke_frame_stream(
    frames: Iterable[np.ndarray],
    engine: DesmokeEngine,
    write_frame: Callable[[np.ndarray], None],
    fps: float,
    frame_size: tuple[int, int],
    preserve_aspect: bool = False,
    target_size: tuple[int, int] | None = None,
    max_frames: int | None = None,
) -> VideoSummary:
    """Desmoke an iterable of RGB uint8 ``(H, W, 3)`` frames and pass each to ``write_frame``."""
    width, height = frame_size
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"FPS must be finite and positive, got {fps}.")
    if width <= 0 or height <= 0:
        raise ValueError(f"Frame dimensions must be positive (width, height), got {frame_size}.")
    if max_frames is not None and max_frames <= 0:
        raise ValueError(f"max_frames must be positive, got {max_frames}.")

    mode, ckpt_name, device = log_engine_status(engine)
    processed = 0
    latencies_ms: list[float] = []

    for frame in frames:
        if max_frames is not None and processed >= max_frames:
            break
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError(
                f"Expected RGB uint8 frame with shape (H, W, 3), got shape={frame.shape}, dtype={frame.dtype}."
            )
        if frame.shape[1] != width or frame.shape[0] != height:
            raise ValueError(
                f"Frame size mismatch: expected ({height}, {width}, 3), got {frame.shape}."
            )

        result = engine.infer_rgb_array(
            frame,
            target_size=target_size,
            preserve_aspect=preserve_aspect,
        )
        write_frame(result.clean_rgb)
        processed += 1
        latencies_ms.append(result.total_ms)

    if processed == 0:
        raise ValueError("Input video stream yielded zero frames.")

    mean_ms = round(float(np.mean(latencies_ms)), 2)
    print(
        f"Summary: frames={processed} size={width}x{height} fps={fps:.3f} mean_ms={mean_ms:.1f}"
    )
    return VideoSummary(
        mode=mode,
        checkpoint_name=ckpt_name,
        device=device,
        frames_processed=processed,
        fps=float(fps),
        width=width,
        height=height,
        mean_ms=mean_ms,
    )


def _iter_cap_rgb_frames(cap: Any) -> Iterable[np.ndarray]:
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        yield np.ascontiguousarray(frame_bgr[..., ::-1])


def run_video(
    in_path: Path,
    out_path: Path,
    engine: DesmokeEngine,
    codec: str = "mp4v",
    fps_override: float | None = None,
    overwrite: bool = False,
    preserve_aspect: bool = False,
    target_size: tuple[int, int] | None = None,
    max_frames: int | None = None,
    cv2_module: Any | None = None,
) -> VideoSummary:
    """Read frames from ``in_path``, desmoke each frame, and atomically write ``out_path``."""
    if not in_path.is_file():
        raise FileNotFoundError(f"Input video not found: {in_path}")
    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output video already exists: {out_path} (pass --overwrite to replace)."
        )
    if len(codec) != 4:
        raise ValueError(f"Video codec must be a 4-character FourCC code, got '{codec}'.")

    cv2 = cv2_module if cv2_module is not None else _require_cv2()
    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open input video: {in_path}")

    writer: Any | None = None
    tmp_path: Path | None = None
    try:
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        fps = fps_override if fps_override is not None else raw_fps
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not math.isfinite(fps) or fps <= 0.0:
            raise ValueError(
                f"Invalid or missing FPS ({raw_fps}) in '{in_path}'; pass --fps explicitly."
            )
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid video dimensions ({width}x{height}) in '{in_path}'.")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        suffix = out_path.suffix or ".mp4"
        fd, raw_tmp = tempfile.mkstemp(prefix=".video_", suffix=suffix, dir=out_path.parent)
        os.close(fd)
        tmp_path = Path(raw_tmp)

        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(tmp_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(
                f"Failed to open output video writer for '{out_path}' with codec '{codec}'. "
                "Try another FourCC codec (e.g. XVID with .avi or mp4v with .mp4)."
            )

        summary = desmoke_frame_stream(
            frames=_iter_cap_rgb_frames(cap),
            engine=engine,
            write_frame=lambda rgb: writer.write(np.ascontiguousarray(rgb[..., ::-1])),
            fps=fps,
            frame_size=(width, height),
            preserve_aspect=preserve_aspect,
            target_size=target_size,
            max_frames=max_frames,
        )
        writer.release()
        writer = None
        os.replace(tmp_path, out_path)
        tmp_path = None
        print(f"Saved video: {out_path} (no audio track copied)")
        return summary
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Desmoke a surgical video frame-by-frame using DesmokeEngine (Phase 2 video CLI)."
    )
    parser.add_argument("--in_video", type=Path, required=True, help="Path to input video file.")
    parser.add_argument("--out_video", type=Path, required=True, help="Path to output video file.")
    parser.add_argument("--ckpt", type=Path, default=None, help="Optional path to trained .pt/.pth/.ckpt checkpoint.")
    parser.add_argument("--codec", type=str, default="mp4v", help="FourCC video codec (default: mp4v).")
    parser.add_argument("--fps", type=float, default=None, help="Optional FPS override if input metadata is missing.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output video.")
    parser.add_argument("--preserve_aspect", action="store_true", help="Preserve aspect ratio using edge padding.")
    parser.add_argument("--max_frames", type=int, default=None, help="Optional limit on number of frames processed.")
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
        run_video(
            in_path=args.in_video,
            out_path=args.out_video,
            engine=engine,
            codec=args.codec,
            fps_override=args.fps,
            overwrite=args.overwrite,
            preserve_aspect=args.preserve_aspect,
            target_size=target_size,
            max_frames=args.max_frames,
        )
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
