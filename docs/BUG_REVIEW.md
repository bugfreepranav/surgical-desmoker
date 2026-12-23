# Bug Review: `app/`, `eval_metrics.py`, and `utils/`

Static code review of the Phase 1 web studio, PSNR/SSIM evaluator, and metrics module for Pranav's solo surgical desmoking project.

**Status legend:**
- **Fixed on `agent/desmoker-readme-review`** — small, safe fix applied with unit/API test coverage.
- **Documented (open)** — intentionally left unchanged to avoid risky refactors or behavior changes beyond this branch's scope.

---

## Fixed on This Branch

| Severity | Location | Issue | Fix |
| :--- | :--- | :--- | :--- |
| **Medium** | `app/engine.py:260-262` | Explicitly passing a missing `checkpoint_path` (e.g. `python run_app.py --ckpt missing.pt` / `DESMOKER_CKPT`) silently fell back to `demo_untrained` mode without warning or error. | Raise `FileNotFoundError` when `checkpoint_path` is explicitly provided and does not exist. Auto-discovery (`checkpoint_path=None`) still falls back to `demo_untrained` when `trained_models/` is empty. Covered by `test_explicit_missing_checkpoint_and_non_positive_target_size`. |
| **Medium** | `app/engine.py:452-453` | `infer_rgb_array` only checked `active_h % 32 != 0 or active_w % 32 != 0`, allowing `0` or negative multiples of 32 (e.g. `target_h=0`, `target_h=-32`) to reach `PIL.Image.resize` / `np.pad`. | Added `active_h <= 0 or active_w <= 0` check with error message `"Model height and width must be positive multiples of 32."` Covered in `tests/test_engine.py` and `tests/test_api.py`. |
| **Medium** | `app/server.py:174, 185` | In `POST /api/checkpoint/load`, the `checkpoint_path` branch only caught `ValueError` (leaving `load_state_dict(..., strict=True)` `RuntimeError` uncaught as a 500), and the upload branch turned `RuntimeError` into a 500 instead of a 400. | Catch `(ValueError, RuntimeError)` and return HTTP 400 in both branches (upload branch still removes the invalid file). Covered by incomplete-`state_dict` upload assertion in `tests/test_api.py`. |

---

## Open Findings (Documented for Follow-Up)

### High
- **`app/server.py:160-179` — Uploaded checkpoint overwrites existing file before validation:**
  `dest = UPLOADED_CHECKPOINTS_DIR / safe_name` is opened with `"wb"` directly. If a user uploads a corrupted or invalid file sharing the name of an existing valid uploaded checkpoint, the valid file is truncated immediately and then unlinked in the `except` handler. Concurrent uploads with the same filename also race.  
  *Suggested follow-up:* Stream into a unique temp file inside `UPLOADED_CHECKPOINTS_DIR`, validate with `load_checkpoint_weights` / `load_state_dict`, and atomically swap via `os.replace`.

### Medium
- **`app/server.py:129, 194, 256, 303` — Blocking synchronous work inside `async def` endpoints:**
  `load_checkpoint`, `generate_sample`, `desmoke_image`, and `desmoke_image_raw` run PyTorch inference, `torch.load`, and image encoding synchronously on FastAPI's asyncio event loop thread. While a request executes (especially on CPU), `/api/health` and other requests stall.  
  *Suggested follow-up:* Switch blocking endpoints to sync `def` or offload heavy calls via `starlette.concurrency.run_in_threadpool` (while keeping `self._lock` in `DesmokeEngine` for thread safety).
- **`app/engine.py:452-453` — No upper bound on `target_h`/`target_w` in inference:**
  Although image decoding limits input pixels to 24 MP (`app/engine.py:197`), callers can request arbitrarily large multiples of 32 (e.g. `target_h=16384, target_w=16384`) on modular checkpoints and risk OOM.  
  *Suggested follow-up:* Add a configurable maximum model resolution matching deployment GPU/RAM limits.
- **`eval_metrics.py:31-42` — Stem-only indexing collides across nested subdirectories:**
  `_index_images` uses `rglob("*")` keyed only by `path.stem`, so multi-sequence datasets where `seq1/0001.png` and `seq2/0001.png` share a stem raise a duplicate-stem `ValueError`.  
  *Suggested follow-up:* Offer an optional relative-path matching mode (without extension) for nested folder layouts.
- **`eval_metrics.py:47-59` — 16-bit images truncated to 8-bit under explicit `--color_mode`:**
  In `color_mode="rgb"` or `"gray"`, `img.convert("RGB")` / `img.convert("L")` on `I;16` / `I` medical PNG/TIFF inputs silently down-converts to 8-bit `uint8`. (`color_mode="auto"` rejects them cleanly.)  
  *Suggested follow-up:* Warn or add explicit 16-bit handling if 16-bit endoscopic inputs are used.
- **`utils/metrics.py:11-13` — `calc_psnr` does not check tensor shapes and caps identical tensors at 100 dB:**
  `F.mse_loss(pred.clamp(0.0, 1.0), target.clamp(0.0, 1.0))` allows silent PyTorch broadcasting on mismatched shapes (e.g. `(1, 3, H, W)` vs `(B, 3, H, W)`) and clamps MSE at `1e-10` (returning `100.0` instead of `inf`). Left untouched to keep training-loop compatibility.

### Low
- **`app/engine.py:202-215` — Process-global `Image.MAX_IMAGE_PIXELS` mutated without a lock:**
  Under concurrent calls, overlapping save/restore of `Image.MAX_IMAGE_PIXELS` can permanently leave the process limit at `24_000_000` (or clobber another value).
- **`app/engine.py:397-404` — `apply_synthetic_smoke` runs outside `self._lock`:**
  `self.synthesizer` shares `self.device` with `self.model` and is invoked from `app/server.py:202, 235` without acquiring `self._lock`.
- **`app/engine.py:100-129` — `infer_resolution_from_pos_embed` ambiguity for non-listed patch counts:**
  `vit.pos_embed` only encodes `1 + gh * gw`, so rare patch counts (or alternate aspect ratios sharing the same product, e.g. `1024`) can resolve to a different `(H, W)` than the training shape.
- **`app/engine.py:346-355` — `reset_to_demo` hardcodes `dec_ch=256` and skips `img_size` validation** (endpoint validates `img_size`, direct Python callers do not).
- **`app/engine.py:442-520` — Telemetry omits decode/encode/base64 overhead:**
  `total_ms` and `estimated_fps` measure resize + inference + postprocess only, not full HTTP request decode/encode latency.
- **`app/engine.py:514` — Magic threshold `smoke_gray >= 38` (~15% density)** for `smoke_coverage_pct` is hardcoded and undocumented.
- **`app/server.py:320` — `/api/desmoke/image/raw` base64-encodes and discards the output URL:**
  Calls `encode_rgb_to_data_url` only to use `raw_bytes`, adding CPU/memory overhead on raw binary responses.
- **`app/server.py:99-104` / `run_app.py:12` — No auth or CORS configuration:**
  Safe while bound to the default `127.0.0.1`; add authentication and upload controls before exposing on a non-loopback interface.
- **`app/static/app.js:270` — Assumes all HTTP responses are JSON:**
  A plain-text 500 or proxy error causes `response.json()` to throw a JSON parse error instead of surfacing the HTTP status text.
- **`app/static/app.js:303-304` — Brief `setBusy(false)` flicker in `loadSyntheticSample`:**
  Re-enables controls momentarily before `await runDesmoke()`.
- **`app/static/app.js:365-368` — `fileInput` does not reset `e.target.value = ""`:**
  Re-selecting the same image file does not re-fire `change` (unlike `ckptUpload` at line 418).
- **`eval_metrics.py:173-180` — `main()` emits a raw Python traceback on invalid dirs/inputs** instead of catching `FileNotFoundError`/`ValueError` and printing a concise stderr message with exit code 1.
- **`eval_metrics.py:193-196` — `mean_psnr` reports `inf` if any single pair is identical:**
  Accurate mathematically (and annotated with `({inf_count} identical)`), though printing a finite-only mean alongside `inf` could be useful when evaluating mixed folders.
- **`utils/metrics.py:8` — Top-level `import torch.nn.functional as F`:**
  Forces a PyTorch import (and startup cost) even when calling only the pure-NumPy `compute_psnr` / `compute_ssim` functions.
- **`utils/metrics.py:39-48` — Float arrays default to `data_range=1.0`:**
  Callers passing float arrays scaled `[0, 255]` without `data_range=255.0` silently get incorrect PSNR/SSIM values.
- **`utils/metrics.py:67-72, 116-137` — Reflect-padded SSIM border behavior & allocations:**
  Differs slightly near image borders from `valid`-window SSIM, and `_gaussian_filter_2d` creates intermediate arrays across `win_size` taps (minor on large frames).
