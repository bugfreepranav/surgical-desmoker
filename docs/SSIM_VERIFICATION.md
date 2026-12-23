# SSIM Cross-Check vs `scikit-image`

Verified locally on **2026-12-23** against `scikit-image 0.26.0` (`skimage.metrics.structural_similarity`).

## Finding & Fix

Before cropping borders, `utils.metrics.compute_ssim` averaged over the full reflect-padded `(H, W)` map, while `skimage.metrics.structural_similarity` crops `pad = win_size // 2` (`5` pixels for `win_size=11`) from each edge (matching Wang et al. 2004 valid-window averaging).

| Synthetic Case (`128×128`) | Pre-Fix (full map) | `skimage` (Gaussian) | Pre-Fix `\|diff\|` | `skimage` (default uniform `win=7`) |
| :--- | ---: | ---: | ---: | ---: |
| `identical_gray` | `1.000000` | `1.000000` | `0.000000` | `1.000000` |
| `identical_rgb` | `1.000000` | `1.000000` | `0.000000` | `1.000000` |
| `identical_float` | `1.000000` | `1.000000` | `0.000000` | `1.000000` |
| `noisy_mild_gray` | `0.754098` | `0.753939` | `0.000159` | `0.769030` |
| `noisy_heavy_gray` | `0.121164` | `0.120017` | `0.001146` | `0.128204` |
| `noisy_mild_rgb` | `0.759278` | `0.759485` | `0.000206` | `0.774772` |
| `noisy_heavy_rgb` | `0.137268` | `0.135924` | `0.001344` | `0.144558` |
| `shifted_2px_rgb` (`np.roll`) | `0.941296` | `0.979951` | `0.038655` | `0.973742` |
| `shifted_5px_rgb` (`np.roll`) | `0.909581` | `0.943512` | `0.033932` | `0.938284` |
| `const_same_gray` | `1.000000` | `1.000000` | `0.000000` | `1.000000` |
| `const_diff_gray` (`120` vs `180`) | `0.923088` | `0.923088` | `0.000000` | `0.923088` |

With the 1-line border crop (`ssim_map[pad:-pad, pad:-pad]`) applied in `utils/metrics.py`:
- `shifted_2px_rgb`: `ours_cropped = 0.97995100` vs `sk_gauss = 0.97995100` (`|diff| = 0.0000000000`).
- Regression test `test_ssim_matches_skimage_gaussian` in [tests/test_metrics.py](../tests/test_metrics.py) asserts agreement within `abs=1e-7` and skips cleanly via `pytest.importorskip("skimage.metrics")` when `scikit-image` is absent (such as in CPU-only CI).

## Parameter Comparison (`compute_ssim` vs `skimage` defaults)
- **`data_range`:** Both require matching scale; ours infers `255.0` for matching `uint8`, `1.0` for matching floats.
- **Window & weights:** Ours uses `gaussian_weights=True`, `sigma=1.5`, `win_size=11`, `use_sample_covariance=False` (Wang et al. 2004). `skimage`'s *default* uses a uniform `win_size=7` box window (`gaussian_weights=False`), so always pass those explicit flags when comparing externally.
