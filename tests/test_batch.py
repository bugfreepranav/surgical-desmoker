from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.engine import DesmokeEngine
from batch_desmoke import main, run_batch


@pytest.fixture(scope="module")
def demo_engine() -> DesmokeEngine:
    return DesmokeEngine(img_size=(256, 320), auto_discover=False, device="cpu")


def _write_rgb(path: Path, width: int = 64, height: int = 48, color: tuple[int, int, int] = (180, 100, 90)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[..., 0] = color[0]
    arr[..., 1] = color[1]
    arr[..., 2] = color[2]
    Image.fromarray(arr).save(path)


def test_batch_happy_path_and_output_naming(
    demo_engine: DesmokeEngine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    _write_rgb(in_dir / "frame_a.png")
    _write_rgb(in_dir / "seq1" / "frame_b.png", color=(120, 140, 160))
    (in_dir / "notes.txt").write_text("ignored non-image", encoding="utf-8")

    summary = run_batch(
        in_dir=in_dir,
        out_dir=out_dir,
        engine=demo_engine,
        output_format="jpeg",
        save_smoke_map=True,
    )
    out = capsys.readouterr().out
    assert summary.mode == "demo_untrained"
    assert summary.total == 2
    assert summary.processed == 2
    assert summary.skipped == 0
    assert summary.failed == 0
    assert "demo_untrained" in out
    assert "WARNING:" in out
    assert "Summary: total=2 processed=2 skipped=0 failed=0" in out

    clean_a = out_dir / "frame_a_clean.jpeg"
    smoke_a = out_dir / "frame_a_smoke.png"
    clean_b = out_dir / "seq1" / "frame_b_clean.jpeg"
    smoke_b = out_dir / "seq1" / "frame_b_smoke.png"
    assert clean_a.is_file() and smoke_a.is_file()
    assert clean_b.is_file() and smoke_b.is_file()
    assert Image.open(clean_a).size == (64, 48)
    assert Image.open(smoke_a).mode == "L"


def test_batch_isolates_corrupt_file(
    demo_engine: DesmokeEngine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    in_dir = tmp_path / "in_corrupt"
    out_dir = tmp_path / "out_corrupt"
    _write_rgb(in_dir / "01_good.png")
    bad_file = in_dir / "02_bad.png"
    bad_file.write_bytes(b"not-a-real-image")
    _write_rgb(in_dir / "03_good.png")

    summary = run_batch(in_dir=in_dir, out_dir=out_dir, engine=demo_engine)
    captured = capsys.readouterr()
    assert summary.total == 3
    assert summary.processed == 2
    assert summary.skipped == 0
    assert summary.failed == 1
    assert summary.failed_files == ["02_bad.png"]
    assert "FAIL  02_bad.png" in captured.err
    assert (out_dir / "01_good_clean.png").is_file()
    assert (out_dir / "03_good_clean.png").is_file()
    assert not (out_dir / "02_bad_clean.png").exists()


def test_batch_empty_folder(
    demo_engine: DesmokeEngine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    in_dir = tmp_path / "empty_in"
    out_dir = tmp_path / "empty_out"
    in_dir.mkdir()

    summary = run_batch(in_dir=in_dir, out_dir=out_dir, engine=demo_engine)
    out = capsys.readouterr().out
    assert summary.total == 0
    assert summary.processed == 0
    assert summary.skipped == 0
    assert summary.failed == 0
    assert "No supported images found" in out
    assert "Summary: total=0 processed=0 skipped=0 failed=0" in out


def test_batch_overwrite_protection(
    demo_engine: DesmokeEngine,
    tmp_path: Path,
):
    in_dir = tmp_path / "in_ow"
    out_dir = tmp_path / "out_ow"
    _write_rgb(in_dir / "sample.png")
    expected_out = out_dir / "sample_clean.png"
    expected_out.parent.mkdir(parents=True, exist_ok=True)
    sentinel = b"existing-output-sentinel"
    expected_out.write_bytes(sentinel)

    skipped_summary = run_batch(in_dir=in_dir, out_dir=out_dir, engine=demo_engine, overwrite=False)
    assert skipped_summary.total == 1
    assert skipped_summary.processed == 0
    assert skipped_summary.skipped == 1
    assert skipped_summary.failed == 0
    assert expected_out.read_bytes() == sentinel

    overwrite_summary = run_batch(in_dir=in_dir, out_dir=out_dir, engine=demo_engine, overwrite=True)
    assert overwrite_summary.total == 1
    assert overwrite_summary.processed == 1
    assert overwrite_summary.skipped == 0
    assert overwrite_summary.failed == 0
    assert expected_out.read_bytes() != sentinel
    assert Image.open(expected_out).size == (64, 48)


def test_batch_cli_help_and_error_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    proc = subprocess.run(
        [sys.executable, "batch_desmoke.py", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--in_dir" in proc.stdout
    assert "--out_dir" in proc.stdout
    assert "--overwrite" in proc.stdout
    assert "--ckpt" in proc.stdout

    rc_half = main(["--in_dir", str(tmp_path), "--out_dir", str(tmp_path / "o"), "--img_h", "256"])
    assert rc_half == 2
    assert "must be provided together" in capsys.readouterr().err

    rc_missing = main(["--in_dir", str(tmp_path / "does_not_exist"), "--out_dir", str(tmp_path / "o"), "--device", "cpu"])
    assert rc_missing == 1
    assert "not found" in capsys.readouterr().err
