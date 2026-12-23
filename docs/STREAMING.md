# Phase 3 Streaming Contract (`WS /ws/desmoke`)

Scaffold WebSocket endpoint implemented in [app/server.py](../app/server.py) for Pranav's solo `surgical-desmoker` app.

> **Honest Status:** This is a **protocol and backpressure scaffold only**. No trained checkpoint exists (`demo_untrained` mode is always signalled explicitly), and **real-time performance (FPS/latency) is not claimed or optimized yet** (no FP16/BF16, `torch.compile`, ONNX, or TensorRT).  
> **UI note:** A minimal localhost-only **Live Stream** card is wired up in [app/static/index.html](../app/static/index.html) and [app/static/app.js](../app/static/app.js) (`Start Stream`, `Send Frame`, `Stop Stream`, status badge, `seq / dropped_frames`, and error banner). It streams the currently loaded image/sample over `/ws/desmoke` without requiring a webcam or making real-time FPS claims.

---

## Endpoint

`ws://127.0.0.1:8000/ws/desmoke`

### Optional Query Parameters
| Parameter | Default | Validation |
| :--- | :--- | :--- |
| `output_format` | `jpeg` | `png`, `jpeg`, or `webp` |
| `preserve_aspect` | `false` | `true`/`1`/`yes` enables edge-padded aspect preservation |
| `target_h`, `target_w` | model native | Must be passed together, positive multiples of `32`, `<= MAX_MODEL_DIM` (`2048`) |

Invalid query parameters close the socket immediately with WebSocket close code `1008`. If the inference engine is uninitialized, it closes with `1011`.

---

## Messages

### 1. Server → Client on Connect (`type: "status"`)
```json
{
  "type": "status",
  "mode": "demo_untrained",
  "device": "cpu",
  "model_variant": "modular",
  "img_h": 512,
  "img_w": 640,
  "checkpoint_name": null,
  "max_frame_bytes": 4194304,
  "backpressure": "drop_oldest",
  "warning": "demo_untrained: untrained weights loaded; outputs are not calibrated desmoking and latency is not real-time validated."
}
```
(`warning` is omitted once a trained checkpoint is loaded.)

### 2. Client → Server
Send raw binary image bytes (PNG/JPEG/WEBP/etc.) per WebSocket binary message.
- Maximum size: **`4,194,304` bytes (4 MB)** per frame.
- Backpressure policy: **`drop_oldest`** (single-slot mailbox; while one frame runs in the threadpool, newer arriving frames replace any queued older frame and increment `dropped_frames`).

### 3. Server → Client Processed Frame (`type: "frame"`)
```json
{
  "type": "frame",
  "seq": 4,
  "dropped_frames": 2,
  "mode": "demo_untrained",
  "output_format": "jpeg",
  "original_size": {"width": 640, "height": 480},
  "model_size": {"width": 640, "height": 512},
  "timings": {
    "preprocess_ms": 0.0,
    "inference_ms": 0.0,
    "postprocess_ms": 0.0,
    "total_ms": 0.0,
    "estimated_fps": 0.0
  },
  "image": "data:image/jpeg;base64,..."
}
```
*(Numeric timing values above are schema placeholders, not measured benchmarks.)*

### 4. Server → Client Recoverable Errors (`type: "error"`)
Connection stays open after recoverable frame errors:
- `invalid_frame_type`: client sent text instead of binary frame bytes.
- `empty_frame`: zero-byte binary payload.
- `frame_too_large`: frame exceeded `4 MB`.
- `invalid_frame`: image decoding or inference validation failed (includes `seq`).

---

## Disconnect & Security Notes
- On disconnect, both receiver and worker tasks are cancelled/awaited cleanly and any queued frame is discarded.
- No authentication, rate limiting, or TLS is configured — keep bound to `127.0.0.1` for local development.
