from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from app.engine import DesmokeEngine
from video_desmoke import _require_cv2, desmoke_frame_stream, main, run_video


@pytest.fixture(scope="module")
def demo_engine() -> DesmokeEngine:
    return DesmokeEngine(img_size=(256, 320), auto_discover=False, device="cpu")


def _make_rgb_frame(height: int = 48, width: int = 64, value: int = 120) -> np.ndarray:
    frame = np.full((height, width, 3), value, dtype=np.uint8)
    frame[..., 0] = min(255, value + 40)
    return frame


class _FakeCapture:
    def __init__(self, bgr_frames: list[np.ndarray], fps: float, size: tuple[int, int], opened: bool = True):
        self._frames = bgr_frames
        self._idx = 0
        self._fps = fps
        self._size = size
        self._opened = opened
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def get(self, prop: int) -> float:
        if prop == 5:  # CAP_PROP_FPS
            return self._fps
        if prop == 3:  # CAP_PROP_FRAME_WIDTH
            return float(self._size[0])
        if prop == 4:  # CAP_PROP_FRAME_HEIGHT
            return float(self._size[1])
        return 0.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._idx >= len(self._frames):
            return False, None
        frame = self._frames[self._idx]
        self._idx += 1
        return True, frame

    def release(self) -> None:
        self.released = True


class _FakeWriter:
    def __init__(self, path: str, fourcc: int, fps: float, size: tuple[int, int], opened: bool = True):
        self.path = path
        self.fourcc = fourcc
        self.fps = fps
        self.size = size
        self._opened = opened
        self.written: list[np.ndarray] = []
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def write(self, frame_bgr: np.ndarray) -> None:
        self.written.append(frame_bgr.copy())
        Path(self.path).write_bytes(b"fake-video-bytes")

    def release(self) -> None:
        self.released = True


class _FakeCV2:
    CAP_PROP_FRAME_WIDTH = 3
    CAP_PROP_FRAME_HEIGHT = 4
    CAP_PROP_FPS = 5

    def __init__(self, capture: _FakeCapture, writer_opened: bool = True):
        self.capture = capture
        self.writer_opened = writer_opened
        self.writer: _FakeWriter | None = None
        self.fourcc_args: tuple[str, ...] | None = None

    def VideoCapture(self, _path: str) -> _FakeCapture:
        return self.capture

    def VideoWriter_fourcc(self, *chars: str) -> int:
        self.fourcc_args = chars
        return 1234

    def VideoWriter(self, path: str, fourcc: int, fps: float, size: tuple[int, int]) -> _FakeWriter:
        self.writer = _FakeWriter(path, fourcc, fps, size, opened=self.writer_opened)
        return self.writer


def test_frame_stream_pipeline_and_demo_warning(
    demo_engine: DesmokeEngine,
    capsys: pytest.CaptureFixture[str],
):
    frames = [_make_rgb_frame(48, 64, 90), _make_rgb_frame(48, 64, 140), _make_rgb_frame(48, 64, 180)]
    outputs: list[np.ndarray] = []

    summary = desmoke_frame_stream(
        frames=frames,
        engine=demo_engine,
        write_frame=outputs.append,
        fps=25.0,
        frame_size=(64, 48),
        max_frames=2,
    )
    out = capsys.readouterr().out
    assert summary.mode == "demo_untrained"
    assert summary.frames_processed == 2
    assert summary.fps == 25.0
    assert (summary.width, summary.height) == (64, 48)
    assert summary.mean_ms > 0
    assert len(outputs) == 2
    assert all(arr.shape == (48, 64, 3) and arr.dtype == np.uint8 for arr in outputs)
    assert "demo_untrained" in out and "WARNING:" in out


def test_frame_stream_validation_errors(demo_engine: DesmokeEngine):
    valid = [_make_rgb_frame(48, 64)]
    with pytest.raises(ValueError, match="FPS"):
        desmoke_frame_stream(valid, demo_engine, lambda _: None, fps=0.0, frame_size=(64, 48))
    with pytest.raises(ValueError, match="Frame dimensions"):
        desmoke_frame_stream(valid, demo_engine, lambda _: None, fps=24.0, frame_size=(0, 48))
    with pytest.raises(ValueError, match="max_frames"):
        desmoke_frame_stream(valid, demo_engine, lambda _: None, fps=24.0, frame_size=(64, 48), max_frames=0)
    with pytest.raises(ValueError, match="zero frames"):
        desmoke_frame_stream([], demo_engine, lambda _: None, fps=24.0, frame_size=(64, 48))
    with pytest.raises(ValueError, match="Frame size mismatch"):
        desmoke_frame_stream([_make_rgb_frame(32, 32)], demo_engine, lambda _: None, fps=24.0, frame_size=(64, 48))
    with pytest.raises(ValueError, match="RGB uint8"):
        desmoke_frame_stream([np.zeros((48, 64), dtype=np.uint8)], demo_engine, lambda _: None, fps=24.0, frame_size=(64, 48))


def test_run_video_with_fake_cv2_preserves_metadata_and_handles_errors(
    demo_engine: DesmokeEngine,
    tmp_path: Path,
):
    in_video = tmp_path / "input.mp4"
    out_video = tmp_path / "out.mp4"
    in_video.write_bytes(b"placeholder")

    # Distinct BGR input (B=10, G=50, R=220) to verify BGR<->RGB conversion executes
    bgr_in = np.zeros((48, 64, 3), dtype=np.uint8)
    bgr_in[..., 0] = 10
    bgr_in[..., 1] = 50
    bgr_in[..., 2] = 220
    cap = _FakeCapture([bgr_in, bgr_in], fps=29.97, size=(64, 48))
    fake_cv2 = _FakeCV2(cap)

    summary = run_video(in_video, out_video, demo_engine, codec="mp4v", cv2_module=fake_cv2)
    assert summary.frames_processed == 2
    assert summary.fps == pytest.approx(29.97)
    assert (summary.width, summary.height) == (64, 48)
    assert out_video.is_file()
    assert cap.released and fake_cv2.writer is not None and fake_cv2.writer.released
    assert fake_cv2.fourcc_args == ("m", "p", "4", "v")
    assert fake_cv2.writer.size == (64, 48)
    assert len(fake_cv2.writer.written) == 2
    assert not list(tmp_path.glob(".video_*"))

    # Overwrite protection
    with pytest.raises(FileExistsError, match="already exists"):
        run_video(in_video, out_video, demo_engine, cv2_module=_FakeCV2(_FakeCapture([bgr_in], 25.0, (64, 48))))

    # Bad codec length rejected
    with pytest.raises(ValueError, match="4-character"):
        run_video(in_video, tmp_path / "bad.mp4", demo_engine, codec="x", cv2_module=fake_cv2)

    # Writer open failure cleans up temp file and releases capture
    bad_cap = _FakeCapture([bgr_in], fps=25.0, size=(64, 48))
    bad_cv2 = _FakeCV2(bad_cap, writer_opened=False)
    out_fail = tmp_path / "fail.mp4"
    with pytest.raises(RuntimeError, match="Failed to open output video writer"):
        run_video(in_video, out_fail, demo_engine, cv2_module=bad_cv2)
    assert bad_cap.released
    assert not out_fail.exists()
    assert not list(tmp_path.glob(".video_*"))

    # Unreadable capture fails cleanly
    closed_cap = _FakeCapture([], fps=25.0, size=(64, 48), opened=False)
    with pytest.raises(RuntimeError, match="Failed to open input video"):
        run_video(in_video, tmp_path / "fail2.mp4", demo_engine, cv2_module=_FakeCV2(closed_cap))
    assert closed_cap.released

    # Missing FPS metadata fails cleanly unless --fps override is given
    zero_fps_cap = _FakeCapture([bgr_in], fps=0.0, size=(64, 48))
    with pytest.raises(ValueError, match="Invalid or missing FPS"):
        run_video(in_video, tmp_path / "zfps.mp4", demo_engine, cv2_module=_FakeCV2(zero_fps_cap))


def test_missing_cv2_and_cli_help(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    import importlib

    orig_import = importlib.import_module

    def _no_cv2(name: str, package: str | None = None):
        if name == "cv2":
            raise ModuleNotFoundError("No module named 'cv2'")
        return orig_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _no_cv2)
    with pytest.raises(RuntimeError, match="opencv-python") as exc_info:
        _require_cv2()
    assert "requirements.txt" in str(exc_info.value)
    assert "surgical-desmoker/requirements.txt" not in str(exc_info.value)

    dummy_in = tmp_path / "dummy.mp4"
    dummy_in.write_bytes(b"placeholder")
    rc = main(
        [
            "--in_video", str(dummy_in),
            "--out_video", str(tmp_path / "out.mp4"),
            "--img_h", "256", "--img_w", "320",
            "--device", "cpu",
        ]
    )
    assert rc == 1
    assert "opencv-python" in capsys.readouterr().err

    proc = subprocess.run(
        [sys.executable, "video_desmoke.py", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--in_video" in proc.stdout
    assert "--out_video" in proc.stdout
    assert "--codec" in proc.stdout
    assert "--overwrite" in proc.stdout


def test_run_video_real_cv2_roundtrip(demo_engine: DesmokeEngine, tmp_path: Path):
    cv2 = pytest.importorskip("cv2")
    in_mp4 = tmp_path / "syn_in.mp4"
    out_mp4 = tmp_path / "syn_out.mp4"
    w, h, fps, n_frames = 96, 64, 15.0, 4

    writer = cv2.VideoWriter(str(in_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened()
    for i in range(n_frames):
        frame = np.full((h, w, 3), 90 + i * 20, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    summary = run_video(
        in_mp4,
        out_mp4,
        demo_engine,
        codec="mp4v",
        target_size=(64, 64),
    )
    assert summary.mode == "demo_untrained"
    assert summary.frames_processed == n_frames
    assert (summary.width, summary.height) == (w, h)
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0

    cap = cv2.VideoCapture(str(out_mp4))
    assert cap.isOpened()
    try:
        assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(fps, abs=0.01)
        assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == w
        assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == h
        read_count = 0
        while True:
            ok, frm = cap.read()
            if not ok:
                break
            assert frm.shape == (h, w, 3)
            read_count += 1
        assert read_count == n_frames
    finally:
        cap.release()
