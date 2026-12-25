# Measured FPS & Latency Benchmark

Real local benchmark results captured on **2026-12-25** using [benchmark_fps.py](../benchmark_fps.py) for Pranav's solo `surgical-desmoker` project.

> **Honest Scope:** All numbers below were measured on **CPU only** (`PyTorch 2.15.0+cpu`, no CUDA GPU) in **`demo_untrained` mode** (no trained checkpoint loaded). Timings measure `DesmokeEngine.infer_rgb_array` only (resize/tensor prep + forward pass + uint8 postprocess/heatmap) and **exclude** HTTP/WebSocket transfer, image decoding, and PNG/JPEG/WEBP encoding. No GPU, FP16, `torch.compile`, ONNX, or TensorRT numbers were measured.

---

## Machine & Software
- **OS:** `Windows-11-10.0.26300-SP0`
- **Python:** `3.13.9`
- **PyTorch:** `2.15.0+cpu` (`CUDA available: False`)
- **Model:** `SurgicalDesmoker` (`variant: modular`, `demo_untrained`, `checkpoint: None`)

## Method
Command executed:
```bash
.\.venv\Scripts\python.exe benchmark_fps.py --sizes 256x320,384x480,512x640 --warmup 2 --runs 5 --device cpu
```
- Synthetic random RGB `uint8` frame per resolution (`np.random.default_rng(0)`), matching `(H, W)`.
- `2` untimed warmup passes followed by `5` timed passes per resolution.
- `FPS` computed as `1000.0 / mean_total_ms`.

## Measured Results (`demo_untrained`, CPU)

| Size (`H×W`) | Runs | Mean (`ms`) | P50 (`ms`) | P95 (`ms`) | Pre (`ms`) | Inf (`ms`) | Post (`ms`) | FPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `256×320` | `5` | `700.06` | `699.23` | `742.78` | `1.63` | `693.15` | `5.26` | `1.428` |
| `384×480` | `5` | `1508.63` | `1477.11` | `1597.08` | `2.20` | `1492.56` | `13.85` | `0.663` |
| `512×640` | `5` | `3224.09` | `2946.37` | `3721.97` | `4.80` | `3174.52` | `44.76` | `0.310` |

## Takeaway
- Model forward pass accounts for `~98.5%–99.0%` of measured time on CPU across all three resolutions.
- CPU inference is **far below real-time** (`0.310 FPS` at the paper's `512×640` resolution); Phase 3's `drop_oldest` backpressure in `WS /ws/desmoke` is therefore essential during local CPU testing, and GPU benchmarking + FP16/ONNX/TensorRT optimization are required before claiming real-time performance.
