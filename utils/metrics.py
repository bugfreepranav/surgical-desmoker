"""Image quality metrics for surgical desmoking evaluation."""

from __future__ import annotations

import math

import numpy as np
import torch.nn.functional as F


def calc_psnr(pred, target):
    if pred.shape != target.shape:
        raise ValueError(
            f"Shape mismatch between prediction {tuple(pred.shape)} and target {tuple(target.shape)}."
        )
    mse = F.mse_loss(pred.clamp(0.0, 1.0), target.clamp(0.0, 1.0)).item()
    return 10.0 * math.log10(1.0 / max(mse, 1e-10))


def _validate_and_normalize_pair(
    pred: np.ndarray,
    target: np.ndarray,
    data_range: float | None,
) -> tuple[np.ndarray, np.ndarray, float]:
    pred_arr = np.asarray(pred)
    target_arr = np.asarray(target)

    if pred_arr.shape != target_arr.shape:
        raise ValueError(
            f"Shape mismatch between prediction {pred_arr.shape} and target {target_arr.shape}."
        )
    if pred_arr.ndim == 2:
        pred_f = pred_arr[..., None]
        target_f = target_arr[..., None]
    elif pred_arr.ndim == 3 and pred_arr.shape[2] in (1, 3):
        pred_f = pred_arr
        target_f = target_arr
    else:
        raise ValueError(
            f"Unsupported image shape {pred_arr.shape}; expected (H, W), (H, W, 1), or (H, W, 3)."
        )

    if data_range is None:
        pred_uint8 = pred_arr.dtype == np.uint8
        target_uint8 = target_arr.dtype == np.uint8
        pred_float = np.issubdtype(pred_arr.dtype, np.floating)
        target_float = np.issubdtype(target_arr.dtype, np.floating)
        if pred_uint8 and target_uint8:
            resolved_range = 255.0
        elif pred_float and target_float:
            resolved_range = 1.0
        else:
            raise ValueError(
                f"Cannot infer data_range for dtypes ({pred_arr.dtype}, {target_arr.dtype}); "
                "pass data_range explicitly."
            )
    else:
        if data_range <= 0:
            raise ValueError(f"data_range must be positive, got {data_range}.")
        resolved_range = float(data_range)

    return pred_f.astype(np.float64), target_f.astype(np.float64), resolved_range


def _gaussian_kernel_1d(win_size: int, sigma: float = 1.5) -> np.ndarray:
    coords = np.arange(win_size, dtype=np.float64) - (win_size // 2)
    kernel = np.exp(-0.5 * (coords / sigma) ** 2)
    return kernel / kernel.sum()


def _gaussian_filter_2d(channel: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    pad = kernel.size // 2
    padded_h = np.pad(channel, ((pad, pad), (0, 0)), mode="reflect")
    vert = sum(w * padded_h[i : i + channel.shape[0], :] for i, w in enumerate(kernel))
    padded_w = np.pad(vert, ((0, 0), (pad, pad)), mode="reflect")
    return sum(w * padded_w[:, i : i + channel.shape[1]] for i, w in enumerate(kernel))


def compute_psnr(
    pred: np.ndarray,
    target: np.ndarray,
    data_range: float | None = None,
) -> float:
    """Compute PSNR (in dB) for matching grayscale or RGB numpy arrays.

    Returns ``float('inf')`` when arrays are identical.
    """
    a, b, resolved_range = _validate_and_normalize_pair(pred, target, data_range)
    mse = float(np.mean((a - b) ** 2))
    if mse == 0.0:
        return float("inf")
    return 10.0 * math.log10((resolved_range**2) / mse)


def compute_ssim(
    pred: np.ndarray,
    target: np.ndarray,
    data_range: float | None = None,
    win_size: int = 11,
    sigma: float = 1.5,
) -> float:
    """Compute mean SSIM (Wang et al. 2004) with a reflect-padded Gaussian window."""
    if win_size < 3 or win_size % 2 == 0:
        raise ValueError(f"win_size must be an odd integer >= 3, got {win_size}.")
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}.")

    a, b, resolved_range = _validate_and_normalize_pair(pred, target, data_range)
    h, w, channels = a.shape
    if h < win_size or w < win_size:
        raise ValueError(
            f"Image dimensions ({h}, {w}) are smaller than win_size={win_size}; "
            "pass a smaller odd win_size."
        )

    c1 = (0.01 * resolved_range) ** 2
    c2 = (0.03 * resolved_range) ** 2
    kernel = _gaussian_kernel_1d(win_size, sigma=sigma)
    pad = win_size // 2

    channel_scores: list[float] = []
    for ch in range(channels):
        x = a[..., ch]
        y = b[..., ch]
        if np.array_equal(x, y):
            channel_scores.append(1.0)
            continue
        mu_x = _gaussian_filter_2d(x, kernel)
        mu_y = _gaussian_filter_2d(y, kernel)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y

        sig_x2 = np.maximum(_gaussian_filter_2d(x * x, kernel) - mu_x2, 0.0)
        sig_y2 = np.maximum(_gaussian_filter_2d(y * y, kernel) - mu_y2, 0.0)
        sig_xy = _gaussian_filter_2d(x * y, kernel) - mu_xy

        num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
        ssim_map = num / den
        # Crop border pad to match Wang et al. (2004) / scikit-image valid-window mean.
        channel_scores.append(float(np.mean(ssim_map[pad:-pad, pad:-pad])))

    return float(np.mean(channel_scores))
