from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from app.engine import DesmokeEngine
from train import PairedSmokeDataset, build_parser, main, run_training


def _save_rgb(path: Path, value: int = 128, size: tuple[int, int] = (64, 64)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size[0], size[1], 3), value, dtype=np.uint8)
    Image.fromarray(arr).save(path)


def test_config_parsing_and_help():
    args = build_parser().parse_args(
        ["--data_dir", "datasets/demo", "--epochs", "10", "--lr", "5e-5", "--batch_size", "2", "--dry_run"]
    )
    assert args.data_dir == Path("datasets/demo")
    assert args.epochs == 10
    assert args.lr == pytest.approx(5e-5)
    assert args.batch_size == 2
    assert args.dry_run is True

    proc = subprocess.run(
        [sys.executable, "train.py", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for flag in ("--data_dir", "--epochs", "--lr", "--batch_size", "--ckpt_out", "--device", "--dry_run"):
        assert flag in proc.stdout


def test_paired_dataset_validation_and_loading(tmp_path: Path):
    missing_smoky = tmp_path / "missing_smoky"
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()

    with pytest.raises(FileNotFoundError, match="Directory not found"):
        PairedSmokeDataset(missing_smoky, clean_dir, size=(64, 64))

    smoky_dir = tmp_path / "smoky"
    smoky_dir.mkdir()
    _save_rgb(smoky_dir / "a.png", value=180)
    _save_rgb(clean_dir / "b.png", value=100)
    with pytest.raises(ValueError, match="No matching smoky/clean"):
        PairedSmokeDataset(smoky_dir, clean_dir, size=(64, 64))

    # Duplicate relative key across extensions rejected
    _save_rgb(smoky_dir / "a.jpg", value=180)
    with pytest.raises(ValueError, match="Duplicate image key"):
        PairedSmokeDataset(smoky_dir, clean_dir, size=(64, 64))
    (smoky_dir / "a.jpg").unlink()

    # Valid nested pair returns (smoky, clean, smoke_target) in [0, 1]
    _save_rgb(smoky_dir / "seq1" / "f01.png", value=180)
    _save_rgb(clean_dir / "seq1" / "f01.png", value=100)
    ds = PairedSmokeDataset(smoky_dir, clean_dir, size=(64, 64), train=False)
    assert len(ds) == 1
    smoky_t, clean_t, smoke_t = ds[0]
    assert smoky_t.shape == (3, 64, 64)
    assert clean_t.shape == (3, 64, 64)
    assert smoke_t.shape == (1, 64, 64)
    assert torch.all((smoke_t >= 0.0) & (smoke_t <= 1.0))
    assert float(smoke_t.mean()) > 0.2


def test_cli_error_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    assert main([]) == 2
    assert "Provide --data_dir" in capsys.readouterr().err

    assert main(["--dry_run", "--img_h", "64"]) == 2
    assert "must be provided together" in capsys.readouterr().err

    assert main(["--data_dir", str(tmp_path / "nope"), "--device", "cpu"]) == 1
    assert "not found" in capsys.readouterr().err

    with pytest.raises(ValueError, match="epochs"):
        run_training(tmp_path, tmp_path, epochs=0)
    with pytest.raises(ValueError, match="positive multiples of 32"):
        run_training(tmp_path, tmp_path, img_size=(30, 32))


def test_dry_run_end_to_end_and_engine_compatibility(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    ckpt_path = tmp_path / "dry_run_model.pt"
    rc = main(["--dry_run", "--device", "cpu", "--ckpt_out", str(ckpt_path)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "[DRY-RUN]" in out
    assert "NOT real training results" in out
    assert "val_psnr=" in out and "val_ssim=" in out
    assert ckpt_path.is_file()

    engine = DesmokeEngine(checkpoint_path=ckpt_path, auto_discover=False, device="cpu")
    status = engine.get_status()
    assert status["mode"] == "trained"
    assert status["model_variant"] == "modular"
    assert (status["img_h"], status["img_w"]) == (64, 64)
