from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from eval_metrics import evaluate_directories, main
from utils.metrics import calc_psnr, compute_psnr, compute_ssim


def _make_rgb(height: int = 32, width: int = 32) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width]
    r = ((xx * 7 + yy * 3) % 256).astype(np.uint8)
    g = ((xx * 5 + yy * 11) % 256).astype(np.uint8)
    b = ((xx * 13 + yy * 2) % 256).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)


def _save_image(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def test_identical_images_rgb_and_grayscale():
    rgb = _make_rgb()
    assert math.isinf(compute_psnr(rgb, rgb))
    assert compute_ssim(rgb, rgb) == pytest.approx(1.0, abs=1e-12)

    gray = rgb[..., 0]
    assert math.isinf(compute_psnr(gray, gray))
    assert compute_ssim(gray, gray) == pytest.approx(1.0, abs=1e-12)

    rgb_float = rgb.astype(np.float32) / 255.0
    assert math.isinf(compute_psnr(rgb_float, rgb_float))
    assert compute_ssim(rgb_float, rgb_float) == pytest.approx(1.0, abs=1e-12)

    gray_3d = gray[..., None]
    assert math.isinf(compute_psnr(gray_3d, gray_3d))
    assert compute_ssim(gray_3d, gray_3d) == pytest.approx(1.0, abs=1e-12)


def test_noisy_vs_clean_lowers_psnr_and_ssim():
    rng = np.random.default_rng(0)
    clean = _make_rgb(48, 48)
    mild = np.clip(clean.astype(np.int16) + rng.integers(-8, 9, size=clean.shape), 0, 255).astype(np.uint8)
    heavy = np.clip(clean.astype(np.int16) + rng.integers(-45, 46, size=clean.shape), 0, 255).astype(np.uint8)

    psnr_mild = compute_psnr(mild, clean)
    psnr_heavy = compute_psnr(heavy, clean)
    ssim_mild = compute_ssim(mild, clean)
    ssim_heavy = compute_ssim(heavy, clean)

    assert math.isfinite(psnr_mild) and psnr_heavy < psnr_mild < 60.0
    assert 0.0 < ssim_heavy < ssim_mild < 1.0


def test_shape_dtype_and_window_validation():
    a = _make_rgb(32, 32)
    b_size = _make_rgb(32, 24)
    b_gray = a[..., 0]

    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_psnr(a, b_size)
    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_ssim(a, b_size)
    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_psnr(a, b_gray)
    with pytest.raises(ValueError, match="Unsupported image shape"):
        compute_psnr(np.zeros((16, 16, 4), dtype=np.uint8), np.zeros((16, 16, 4), dtype=np.uint8))
    with pytest.raises(ValueError, match="Cannot infer data_range"):
        compute_psnr(a, a.astype(np.float32) / 255.0)
    with pytest.raises(ValueError, match="win_size"):
        compute_ssim(a, a, win_size=4)
    with pytest.raises(ValueError, match="smaller than win_size"):
        compute_ssim(_make_rgb(8, 8), _make_rgb(8, 8), win_size=11)


def test_evaluate_directories_and_mismatch_modes(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    pred_dir = tmp_path / "pred"
    gt_dir = tmp_path / "gt"
    clean = _make_rgb(32, 32)
    noisy = np.clip(clean.astype(np.int16) + 15, 0, 255).astype(np.uint8)

    _save_image(gt_dir / "frame1.png", clean)
    _save_image(pred_dir / "frame1.png", clean)
    _save_image(gt_dir / "frame2.png", clean)
    _save_image(pred_dir / "frame2.png", noisy)
    _save_image(pred_dir / "extra_only.png", clean)

    results, only_pred, only_gt = evaluate_directories(pred_dir, gt_dir)
    assert [r.stem for r in results] == ["frame1", "frame2"]
    assert only_pred == ["extra_only"]
    assert only_gt == []
    assert math.isinf(results[0].psnr) and results[0].ssim == pytest.approx(1.0)
    assert math.isfinite(results[1].psnr) and results[1].ssim < 1.0

    rc = main(["--pred_dir", str(pred_dir), "--gt_dir", str(gt_dir)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "frame1" in out and "frame2" in out and "MEAN" in out and "1 identical" in out

    # Size mismatch fails by default, succeeds with explicit --resize
    _save_image(pred_dir / "frame3.png", _make_rgb(24, 24))
    _save_image(gt_dir / "frame3.png", _make_rgb(32, 32))
    with pytest.raises(ValueError, match="Size mismatch"):
        evaluate_directories(pred_dir, gt_dir)
    resized_results, _, _ = evaluate_directories(pred_dir, gt_dir, resize_mode="to-gt")
    assert next(r for r in resized_results if r.stem == "frame3").shape == (32, 32, 3)

    # Channel mismatch fails in auto mode, succeeds with explicit --color_mode
    _save_image(pred_dir / "frame4.png", clean[..., 0])
    _save_image(gt_dir / "frame4.png", clean)
    with pytest.raises(ValueError, match="Channel mismatch"):
        evaluate_directories(pred_dir, gt_dir, resize_mode="to-gt")
    gray_results, _, _ = evaluate_directories(pred_dir, gt_dir, color_mode="gray", resize_mode="to-gt")
    assert next(r for r in gray_results if r.stem == "frame4").shape == (32, 32)
    rgb_results, _, _ = evaluate_directories(pred_dir, gt_dir, color_mode="rgb", resize_mode="to-gt")
    assert next(r for r in rgb_results if r.stem == "frame4").shape == (32, 32, 3)


def test_eval_cli_help():
    proc = subprocess.run(
        [sys.executable, "eval_metrics.py", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--pred_dir" in proc.stdout
    assert "--gt_dir" in proc.stdout
    assert "--color_mode" in proc.stdout
    assert "--resize" in proc.stdout


def test_nested_subdirs_and_16bit_rejection(tmp_path: Path):
    pred_dir = tmp_path / "pred"
    gt_dir = tmp_path / "gt"
    clean = _make_rgb(32, 32)
    _save_image(pred_dir / "seq1" / "0001.png", clean)
    _save_image(gt_dir / "seq1" / "0001.png", clean)
    _save_image(pred_dir / "seq2" / "0001.png", clean)
    _save_image(gt_dir / "seq2" / "0001.png", clean)

    results, only_pred, only_gt = evaluate_directories(pred_dir, gt_dir)
    assert [r.stem for r in results] == ["seq1/0001", "seq2/0001"]
    assert only_pred == [] and only_gt == []

    # 16-bit PNGs must be rejected instead of silently truncated to 8-bit
    hi_pred = tmp_path / "hi_pred"
    hi_gt = tmp_path / "hi_gt"
    hi_pred.mkdir()
    hi_gt.mkdir()
    arr16 = np.full((32, 32), 40000, dtype=np.uint16)
    Image.fromarray(arr16).save(hi_pred / "f1.png")
    Image.fromarray(arr16).save(hi_gt / "f1.png")
    with pytest.raises(ValueError, match="high-bit-depth"):
        evaluate_directories(hi_pred, hi_gt, color_mode="gray")


def test_calc_psnr_shape_validation_and_identical_cap():
    a = torch.full((1, 3, 16, 16), 0.5)
    b = torch.full((2, 3, 16, 16), 0.5)
    with pytest.raises(ValueError, match="Shape mismatch"):
        calc_psnr(a, b)
    assert calc_psnr(a, a) == pytest.approx(100.0)
    assert calc_psnr(a, torch.zeros_like(a)) < 10.0


def test_ssim_matches_skimage_gaussian():
    sk_metrics = pytest.importorskip("skimage.metrics")
    sk_ssim = sk_metrics.structural_similarity

    rng = np.random.default_rng(42)
    h, w = 128, 128
    yy, xx = np.mgrid[0:h, 0:w]
    grad_gray = np.clip((xx * 1.5 + yy * 0.5) % 256, 0, 255).astype(np.uint8)
    grad_rgb = np.stack(
        [
            grad_gray,
            np.clip((xx * 0.7 + yy * 1.8) % 256, 0, 255).astype(np.uint8),
            np.clip((xx * 1.1 + yy * 0.9) % 256, 0, 255).astype(np.uint8),
        ],
        axis=-1,
    )
    noisy_c = np.clip(grad_rgb.astype(np.int16) + rng.integers(-25, 26, size=grad_rgb.shape), 0, 255).astype(np.uint8)
    shifted_c = np.roll(grad_rgb, shift=2, axis=1)
    const_a = np.full((h, w), 120, dtype=np.uint8)
    const_b = np.full((h, w), 180, dtype=np.uint8)

    cases = [
        (grad_gray, grad_gray, 255.0, False),
        (grad_rgb, grad_rgb, 255.0, True),
        (grad_rgb.astype(np.float32) / 255.0, grad_rgb.astype(np.float32) / 255.0, 1.0, True),
        (noisy_c, grad_rgb, 255.0, True),
        (shifted_c, grad_rgb, 255.0, True),
        (const_a, const_a, 255.0, False),
        (const_a, const_b, 255.0, False),
    ]
    for a, b, dr, is_rgb in cases:
        ours = compute_ssim(a, b, data_range=dr, win_size=11, sigma=1.5)
        kw = {"channel_axis": -1} if is_rgb else {}
        ref = sk_ssim(
            a,
            b,
            data_range=dr,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
            win_size=11,
            **kw,
        )
        assert ours == pytest.approx(ref, abs=1e-7)
