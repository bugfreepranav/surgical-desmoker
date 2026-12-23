# Project Explainer: Surgical Desmoker

Comprehensive architecture guide, runbook, and interview/viva reference for **Pranav Ranjan's solo project**: a PyTorch reimplementation and local tooling stack for *"Seeing Through Smoke: Surgical Desmoking for Improved Visual Perception"* (`arXiv:2603.25867`).

---

## 1. Current Honest State

Before describing what the code does, here is what is **not** in this repository yet:

- **No trained checkpoints:** `trained_models/` and `app/uploads/checkpoints/` are empty.
- **No datasets or results:** `results/` is empty and `data/` contains only Python modules (`dataset.py`, `synthesizer.py`, `__init__.py`). No real training metrics, PSNR/SSIM benchmark scores, or GPU FPS numbers exist yet.
- **Default runtime mode is `demo_untrained`:** `run_app.py`, `batch_desmoke.py`, `video_desmoke.py`, and `WS /ws/desmoke` all execute the full ViT-B + DPT forward pass with untrained weights and explicitly warn/signal `demo_untrained` until a trained `.pt`/`.pth`/`.ckpt` checkpoint is loaded.
- **WebSocket security:** `WS /ws/desmoke` has **no authentication, rate limiting, or TLS** yet — keep bound to `127.0.0.1` for local development.
- **Video backend:** `opencv-python` (`cv2`) and `ffmpeg` are not installed in `.venv` by default; `video_desmoke.py` fails gracefully with a clear error when `cv2` is absent, and its frame pipeline is unit-tested without OpenCV.
- **Branch reconciliation pending:** The stacked `agent/*` branches (`phase1` → `eval` → `readme-review` → `bugfix` → `batch` → `video` → `training` → `realtime` → `ci`) were branched from `384ca5a`, while remote `origin/master` is ahead at `69d1fad` (`61d0234`, `69d1fad`). See [MERGE_PLAN.md](MERGE_PLAN.md) before merging.

---

## 2. Architecture & Data Flow

```text
Smoky Frame (I) ──► [Preprocessing: RGB, resize / edge-pad, normalize]
                          │
                          ▼
              ViT-B (MAE) Backbone (timm)
           blocks [2, 5, 8, 11]  (3, 6, 9, 12)
                          │
                          ▼
             DPTDecoder (ResidualConvUnit + FusionBlock)
               (+ optional extra_block attention hook)
                          │
                          ▼
               DesmokeHead: predicts O = [K, B] (4 ch)
            ┌───────────────────────────┴───────────────────────────┐
            ▼                                                       ▼
  Clean Scene J = K*I - B + I                     Smoke Map S = conv(B / (K+1))
```

### Physical Intuition (Koschmieder's Law)
Atmospheric scattering models a smoky frame as:

$$I = J \odot t + A(1 - t)$$

Rearranging $J = K \cdot I - B + I = I(K + 1) - B$ gives:

$$I = J \cdot \frac{1}{K + 1} + \frac{B}{K + 1}$$

So the network's output channels correspond to transmission $t = \frac{1}{K + 1}$ and airlight $A(1 - t) = \frac{B}{K + 1}$, allowing `DesmokeHead` to predict the clean image and a dense smoke density map jointly.

### Key Components & Files

| Layer | File(s) | Purpose |
| :--- | :--- | :--- |
| **Core Model (modular)** | `models/desmoker.py`, `models/losses.py` | `SurgicalDesmoker` (`dynamic_img_size=True`, `softplus(K + 1.0) + 1e-4`, `Sigmoid` smoke head) and `TotalDesmokingLoss` (`L1(J) + 0.1*L1(S) + 0.04*Perceptual(VGG16[:16])`). |
| **Core Model (standalone)** | `surgical_desmoker.py` | Single-file paper reimplementation with fixed `img_size`, `clamp(min=1e-3)` denominator, raw `Conv2d` smoke head, `SmokeDataset`, and `PairedDataset`. |
| **Data & Synthetic Smoke** | `data/dataset.py`, `data/synthesizer.py` | `CleanFrameDataset` (bilinear resize + random flip) and `GPUSmokeSynthesizer` (multi-octave fractal noise alpha-blending on PyTorch tensors). |
| **Shared Inference Engine** | `app/engine.py` | Thread-safe `DesmokeEngine` (`threading.RLock`), checkpoint auto-detection (`modular` vs `standalone` via `head.smoke.0.weight` vs `head.smoke.weight`), `vit.pos_embed` resolution inference, safe `weights_only=True` loading, atomic `os.replace` swaps, EXIF-aware decode (24 MP cap), `MAX_MODEL_DIM = 2048`, thermal heatmap, synthetic sample generator, and per-stage latency telemetry. |
| **Phase 1 — Image Studio** | `app/server.py`, `app/schemas.py`, `app/static/*`, `run_app.py` | FastAPI backend + static single-page UI (upload/drag-drop/`Ctrl+V`, split-compare slider, clean/smoke/heatmap views, checkpoint upload/switch, downloads). Blocking calls run in FastAPI's threadpool (`def` routes / `run_in_threadpool`); checkpoint uploads stream to `.upload_*.tmp` and atomically replace only after strict validation. |
| **Phase 2 — Batch CLI** | `batch_desmoke.py` | Folder-level image desmoking reusing `DesmokeEngine`, `decode_image_bytes`, and `IMAGE_EXTENSIONS`. Preserves nested subdirectory structure, skips existing outputs unless `--overwrite`, isolates per-file `(OSError, ValueError, RuntimeError)` failures, and prints a `total/processed/skipped/failed` summary. |
| **Phase 2 — Video CLI** | `video_desmoke.py` | Frame-by-frame video desmoking reusing `DesmokeEngine` and `log_engine_status`. OpenCV-free `desmoke_frame_stream` pipeline + lazy `_require_cv2()` backend writing atomically to a temp file and preserving FPS/resolution (no audio copy). |
| **Phase 3 — Streaming Scaffold** | `app/server.py` (`WS /ws/desmoke`), [STREAMING.md](STREAMING.md) | Binary-frame WebSocket endpoint with single-slot `drop_oldest` backpressure, 4 MB per-frame cap, recoverable JSON error frames, explicit `demo_untrained` warning on connect, and clean task teardown on disconnect. No UI hook-up yet. |
| **Training Scaffold** | `train.py`, [TRAINING.md](TRAINING.md) | Paired smoky/clean trainer (`PairedSmokeDataset`), `AdamW` + `CosineAnnealingLR`, NaN/inf loss guard, optional CUDA `--amp`, PSNR/SSIM validation via `utils/metrics.py`, atomic `state_dict()` checkpoint saving, and `--dry_run` synthetic verification. |
| **Evaluation & Metrics** | `eval_metrics.py`, `utils/metrics.py` | Pure-NumPy `compute_psnr` / `compute_ssim` (reflect-padded Gaussian window, `win_size=11`, `sigma=1.5`) + `calc_psnr` (PyTorch, shape-checked, `100.0` dB cap for training logs). CLI matches relative paths without extension and rejects 16-bit/float inputs instead of silently truncating. |
| **Tests & CI** | `tests/test_*.py`, `.github/workflows/ci.yml` | 40 pytest unit/integration tests across API, engine, metrics, batch CLI, video pipeline (fake `cv2`), training dry-run, and WebSocket streaming, plus `ruff` linting on CPU-only GitHub Actions. |

---

## 3. How to Run Each Piece

```bash
# Install dependencies (use CPU wheels if no CUDA GPU)
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-app.txt

# Phase 1: Image Studio (http://127.0.0.1:8000, demo_untrained without --ckpt)
python run_app.py
python run_app.py --ckpt trained_models/best_checkpoint.pt

# Phase 2: Batch image CLI
python batch_desmoke.py --in_dir path/to/smoky --out_dir path/to/out --save_smoke_map

# Phase 2: Video CLI (requires optional opencv-python)
pip install opencv-python
python video_desmoke.py --in_video path/to/smoky.mp4 --out_video path/to/clean.mp4

# Training scaffold dry-run (no dataset or weight downloads)
python train.py --dry_run --device cpu

# Evaluation CLI (per-image and mean PSNR/SSIM)
python eval_metrics.py --pred_dir path/to/preds --gt_dir path/to/clean_gt

# Tests & lint
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m ruff check app tests run_app.py batch_desmoke.py video_desmoke.py eval_metrics.py train.py utils
```

---

## 4. Likely Interview / Viva Questions (Grounded in the Code)

### Q1. Why use a physics-inspired `DesmokeHead` instead of predicting clean RGB directly?
Predicting $O = [K, B]$ with $J = K \cdot I - B + I$ reparameterizes Koschmieder's atmospheric scattering law ($I = J \odot t + A(1 - t)$). The same representation yields both the restored frame $J$ and the physical airlight term $B / (K + 1)$, from which the smoke density map $S$ is extracted by a small convolution. That keeps restoration tied to the input image $I$ and provides an auxiliary smoke-supervision signal (`smoke_w * L1(S, S_gt)`).

### Q2. How does the app safely load arbitrary `.pt` checkpoints from either `models/desmoker.py` or `surgical_desmoker.py`?
In `app/engine.py`:
- `load_checkpoint_weights` loads with `torch.load(..., map_location="cpu", weights_only=True)` (avoiding arbitrary pickle execution).
- `unwrap_state_dict` unwraps common keys (`state_dict`, `model_state_dict`, `model`, `net`) and strips `module.` / `_orig_mod.` prefixes.
- `inspect_checkpoint` distinguishes `"modular"` (`head.smoke.0.weight`, `nn.Sequential` with `Sigmoid`) from `"standalone"` (`head.smoke.weight`, bare `Conv2d`), reads `dec_ch` from `head.net.0.weight`, and infers `(H, W)` from `vit.pos_embed` shape `(1, 1 + gh * gw, D)`.
- `load_checkpoint` builds the matching architecture, verifies `load_state_dict(..., strict=True)`, and only swaps `self.model` under `self._lock`.

### Q3. How did you prevent uploaded checkpoint collisions from corrupting an active checkpoint?
In `app/server.py` (`_save_upload_to_temp`) and `app/engine.py` (`load_checkpoint`), uploads stream into a unique `.upload_*.tmp` file via `tempfile.mkstemp` inside `app/uploads/checkpoints/` (using `.tmp` so checkpoint discovery ignores in-flight uploads). Validation and strict weight loading finish against the temp file first, and only on success does `os.replace(tmp_path, dest)` run inside `DesmokeEngine._lock`. On any error, only `tmp_path` is deleted, leaving the previously valid checkpoint untouched.

### Q4. Why did you offload inference inside FastAPI `async def` endpoints?
FastAPI runs `async def` handlers directly on the main asyncio event loop thread. Running synchronous PyTorch forward passes, `torch.load`, or image encode/decode there blocks all concurrent requests (such as `GET /` or health checks). Sync routes (`health`, `list_checkpoints`, `generate_sample`) were converted to `def` (automatically threadpool-dispatched), and blocking steps inside async upload/WebSocket routes are offloaded via `starlette.concurrency.run_in_threadpool`.

### Q5. How does backpressure work in `WS /ws/desmoke`?
It uses a **single-slot latest-frame mailbox** (`latest_frame`) plus an `asyncio.Event` (`frame_ready`) with separate receiver and worker tasks. If a new binary frame arrives while the worker is busy in the threadpool, it overwrites the queued older frame and increments `dropped_frames` (`drop_oldest`). That bounds memory and keeps latency focused on the newest frame instead of building an unbounded queue. On disconnect, both tasks are cancelled and awaited cleanly.

### Q6. Why implement PSNR and SSIM in pure NumPy instead of `scikit-image`?
`scikit-image`, `scipy`, and `cv2` are not installed in the app's minimal environment (`requirements-app.txt`). Implementing `compute_psnr` and `compute_ssim` (reflect-padded separable Gaussian window, `win_size=11`, `sigma=1.5`) directly in NumPy avoids adding heavy dependencies and runs cleanly in both `eval_metrics.py` and `train.py` validation. The trade-off (documented in [BUG_REVIEW.md](BUG_REVIEW.md)) is slight border differences versus `valid`-window SSIM.

### Q7. How do you ensure the repository never claims fake results?
No checkpoints, datasets, or outputs are committed. Every runtime entrypoint (`run_app.py`, `batch_desmoke.py`, `video_desmoke.py`, `WS /ws/desmoke`) detects when no checkpoint is loaded and emits an explicit `demo_untrained` status/warning. `train.py --dry_run` prints `[DRY-RUN]` stating its synthetic numbers verify wiring only, and `docs/DATASETS.md` marks unconfirmed licence/size details as **Unverified**.

### Q8. What are the main known limitations right now?
1. No trained checkpoint yet (`demo_untrained` only).
2. `models/desmoker.py` and `surgical_desmoker.py` still have minor head/decoder divergences (e.g., `softplus` + `Sigmoid` + `dynamic_img_size=True` vs `clamp` + raw `Conv2d` + fixed `img_size`).
3. `video_desmoke.py` needs optional `opencv-python` and does not copy audio or apply temporal smoothing.
4. `WS /ws/desmoke` lacks auth, rate limiting, TLS, and a browser UI client, and has no GPU/FP16/`torch.compile`/ONNX/TensorRT optimization yet.
5. `DesmokeEngine.infer_rgb_array` still serializes concurrent inferences on `self._lock` (protecting memory, though `/api/health` can wait on `_lock` during an active forward pass).
