# Bug Review: `app/`, `eval_metrics.py`, and `utils/`

Static code review of the Phase 1 web studio, PSNR/SSIM evaluator, and metrics module for Pranav's solo surgical desmoking project.

**Status legend:**
- **Fixed on `agent/desmoker-bugfix`** — High/Medium open items fixed with regression tests (keeping existing API behavior).
- **Fixed on `agent/desmoker-readme-review`** — small, safe fixes applied in commit `3c1cf91`.
- **Documented (open)** — Low-severity or intentional behaviors left unchanged to avoid unnecessary churn.

---

## Fixed on `agent/desmoker-bugfix`

| Severity | Location | Issue | Fix Approach |
| :--- | :--- | :--- | :--- |
| **High** | `app/server.py:86-102, 180-198` & `app/engine.py:310-362` | Uploaded checkpoint overwrote and could unlink an existing valid uploaded checkpoint on disk before validation, and concurrent uploads sharing a filename raced. | Stream uploads into a unique `.upload_*.tmp` file via `tempfile.mkstemp` (`_save_upload_to_temp`, invisible to checkpoint discovery). Validate and `load_state_dict(..., strict=True)` first, then atomically swap into `dest` via `os.replace` under `DesmokeEngine._lock`. Only the temp file is cleaned up on failure. Covered by `test_atomic_checkpoint_upload_preserves_existing_and_handles_concurrent_same_name`. |
| **Medium** | `app/server.py:137, 141, 150, 212, 232, 319, 349` | Blocking PyTorch inference, `torch.load`, image decoding, and encoding executed synchronously inside `async def` endpoints, stalling the FastAPI event loop. | Converted `health`, `list_checkpoints`, and `generate_sample` to sync `def` (threadpool-dispatched by FastAPI), and offloaded chunk writes, `load_checkpoint`, `reset_to_demo`, `_decode_and_infer`, `_encode_desmoke_json`, and raw PNG/JPEG/WEBP encoding via `starlette.concurrency.run_in_threadpool`. Covered by `test_desmoke_endpoint_does_not_block_event_loop`. |
| **Medium** | `app/engine.py:31, 335-338, 472-473` & `app/server.py:168-169` | No upper bound on requested `target_h`/`target_w` or checkpoint override `img_h`/`img_w`, allowing arbitrarily large multiples of 32 to risk OOM. | Added `MAX_MODEL_DIM = 2048` and enforced it in `load_checkpoint`, `infer_rgb_array`, and `POST /api/checkpoint/load`. Covered in `tests/test_engine.py` and `tests/test_api.py`. |
| **Medium** | `eval_metrics.py:31-43` | Stem-only indexing collided across nested subdirectories (e.g. `seq1/0001.png` and `seq2/0001.png`). | Changed `_index_images` to key by relative POSIX path without extension (`path.relative_to(directory).with_suffix("").as_posix()`), preserving identical keys for flat directories while distinguishing nested sequences. Covered by `test_nested_subdirs_and_16bit_rejection`. |
| **Medium** | `eval_metrics.py:46-52` | High-bit-depth / float images (`I;16`, `I`, `F`) were silently truncated to 8-bit `uint8` under explicit `--color_mode rgb` or `gray`. | Reject `img.mode.startswith(("I", "F"))` with a clear `ValueError` instructing conversion to 8-bit inputs. Covered by `test_nested_subdirs_and_16bit_rejection`. |
| **Medium** | `utils/metrics.py:11-16` | `calc_psnr` did not validate matching tensor shapes (allowing silent PyTorch broadcasting). | Added explicit `if pred.shape != target.shape: raise ValueError(...)`. Kept the finite `100.0` dB cap (`max(mse, 1e-10)`) intentionally for existing training-log compatibility. Covered by `test_calc_psnr_shape_validation_and_identical_cap`. |

---

## Fixed on `agent/desmoker-readme-review` (`3c1cf91`)

| Severity | Location | Issue | Fix |
| :--- | :--- | :--- | :--- |
| **Medium** | `app/engine.py:260-262` | Explicitly passing a missing `checkpoint_path` silently fell back to `demo_untrained` mode. | Raise `FileNotFoundError` when `checkpoint_path` is explicitly provided and missing (auto-discovery still falls back to `demo_untrained`). |
| **Medium** | `app/engine.py:470-471` | `infer_rgb_array` allowed `0` or negative multiples of 32 (`active_h % 32 == 0`). | Reject `active_h <= 0 or active_w <= 0` with a clear `ValueError`. |
| **Medium** | `app/server.py:189, 198` | `POST /api/checkpoint/load` left `RuntimeError` from `load_state_dict(strict=True)` uncaught (500) on `checkpoint_path` and returned 500 on uploads. | Catch `(ValueError, RuntimeError)` and return HTTP 400 in both branches. |

---

## Open Findings (Low Severity / Documented for Follow-Up)

- **`app/engine.py:204-217` — Process-global `Image.MAX_IMAGE_PIXELS` mutated without a lock:**
  Under concurrent calls, overlapping save/restore of `Image.MAX_IMAGE_PIXELS` can permanently leave the process limit at `24_000_000` (or clobber another value).
- **`app/engine.py:415-422` — `apply_synthetic_smoke` runs outside `self._lock`:**
  `self.synthesizer` shares `self.device` with `self.model` and is invoked from `app/server.py:220, 243` without acquiring `self._lock`.
- **`app/engine.py:102-131` — `infer_resolution_from_pos_embed` ambiguity for non-listed patch counts:**
  `vit.pos_embed` only encodes `1 + gh * gw`, so rare patch counts (or alternate aspect ratios sharing the same product, e.g. `1024`) can resolve to a different `(H, W)` than the training shape.
- **`app/engine.py:364-373` — `reset_to_demo` hardcodes `dec_ch=256` and skips `img_size` validation** (endpoint validates `img_size`, direct Python callers do not).
- **`app/engine.py:450-540` — Telemetry omits decode/encode/base64 overhead:**
  `total_ms` and `estimated_fps` measure resize + inference + postprocess only, not full HTTP request decode/encode latency.
- **`app/engine.py:534` — Magic threshold `smoke_gray >= 38` (~15% density)** for `smoke_coverage_pct` is hardcoded and undocumented.
- **`app/server.py:366` — `/api/desmoke/image/raw` base64-encodes and discards the output URL:**
  Calls `encode_rgb_to_data_url` only to use `raw_bytes`, adding CPU/memory overhead on raw binary responses.
- **`app/server.py:121-126` / `run_app.py:12` — No auth or CORS configuration:**
  Safe while bound to the default `127.0.0.1`; add authentication and upload controls before exposing on a non-loopback interface.
- **`app/static/app.js:270` — Assumes all HTTP responses are JSON:**
  A plain-text 500 or proxy error causes `response.json()` to throw a JSON parse error instead of surfacing the HTTP status text.
- **`app/static/app.js:303-304` — Brief `setBusy(false)` flicker in `loadSyntheticSample`:**
  Re-enables controls momentarily before `await runDesmoke()`.
- **`app/static/app.js:365-368` — `fileInput` does not reset `e.target.value = ""`:**
  Re-selecting the same image file does not re-fire `change` (unlike `ckptUpload` at line 418).
- **`eval_metrics.py:180-186` — `main()` emits a raw Python traceback on invalid dirs/inputs** instead of catching `FileNotFoundError`/`ValueError` and printing a concise stderr message with exit code 1.
- **`eval_metrics.py:199-203` — `mean_psnr` reports `inf` if any single pair is identical:**
  Accurate mathematically (and annotated with `({inf_count} identical)`), though printing a finite-only mean alongside `inf` could be useful when evaluating mixed folders.
- **`utils/metrics.py:8` — Top-level `import torch.nn.functional as F`:**
  Forces a PyTorch import (and startup cost) even when calling only the pure-NumPy `compute_psnr` / `compute_ssim` functions.
- **`utils/metrics.py:43-52` — Float arrays default to `data_range=1.0`:**
  Callers passing float arrays scaled `[0, 255]` without `data_range=255.0` silently get incorrect PSNR/SSIM values.
- **`utils/metrics.py:71-76, 120-141` — Reflect-padded SSIM border behavior & allocations:**
  Differs slightly near image borders from `valid`-window SSIM, and `_gaussian_filter_2d` creates intermediate arrays across `win_size` taps (minor on large frames).
