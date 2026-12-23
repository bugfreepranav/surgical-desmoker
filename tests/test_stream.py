from __future__ import annotations

import base64
import io
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from starlette.websockets import WebSocketDisconnect

from app.engine import DesmokeEngine
from app.server import MAX_STREAM_FRAME_BYTES, create_app


def _png_bytes(width: int = 64, height: int = 48, value: int = 130) -> bytes:
    arr = np.full((height, width, 3), value, dtype=np.uint8)
    arr[..., 0] = min(255, value + 40)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _decode_data_url(data_url: str) -> Image.Image:
    _, b64 = data_url.split(",", 1)
    return Image.open(io.BytesIO(base64.b64decode(b64)))


def test_ws_connect_send_receive_and_disconnect():
    engine = DesmokeEngine(img_size=(256, 320), auto_discover=False, device="cpu")
    app = create_app(engine=engine)
    frame = _png_bytes(64, 48)

    with TestClient(app) as tc:
        with tc.websocket_connect("/ws/desmoke?output_format=png") as ws:
            status = ws.receive_json()
            assert status["type"] == "status"
            assert status["mode"] == "demo_untrained"
            assert status["backpressure"] == "drop_oldest"
            assert status["max_frame_bytes"] == MAX_STREAM_FRAME_BYTES
            assert "warning" in status and "demo_untrained" in status["warning"]

            ws.send_bytes(frame)
            resp = ws.receive_json()
            assert resp["type"] == "frame"
            assert resp["seq"] == 1
            assert resp["dropped_frames"] == 0
            assert resp["mode"] == "demo_untrained"
            assert resp["output_format"] == "png"
            assert resp["original_size"] == {"width": 64, "height": 48}
            assert resp["timings"]["inference_ms"] > 0
            assert _decode_data_url(resp["image"]).size == (64, 48)

        # Reconnecting after disconnect confirms clean teardown
        with tc.websocket_connect("/ws/desmoke") as ws2:
            assert ws2.receive_json()["type"] == "status"


def test_ws_rejects_invalid_params_and_bad_or_oversized_frames():
    engine = DesmokeEngine(img_size=(256, 320), auto_discover=False, device="cpu")
    app = create_app(engine=engine)

    with TestClient(app) as tc:
        with pytest.raises(WebSocketDisconnect) as exc_info, tc.websocket_connect("/ws/desmoke?output_format=bmp"):
            pass
        assert exc_info.value.code == 1008

        with pytest.raises(WebSocketDisconnect) as exc_info2, tc.websocket_connect("/ws/desmoke?target_h=256"):
            pass
        assert exc_info2.value.code == 1008

        with tc.websocket_connect("/ws/desmoke") as ws:
            assert ws.receive_json()["type"] == "status"

            ws.send_text("hello")
            err_text = ws.receive_json()
            assert err_text["type"] == "error" and err_text["code"] == "invalid_frame_type"

            ws.send_bytes(b"")
            err_empty = ws.receive_json()
            assert err_empty["type"] == "error" and err_empty["code"] == "empty_frame"

            ws.send_bytes(b"x" * (MAX_STREAM_FRAME_BYTES + 1))
            err_big = ws.receive_json()
            assert err_big["type"] == "error" and err_big["code"] == "frame_too_large"

            ws.send_bytes(b"not-an-image")
            err_corrupt = ws.receive_json()
            assert err_corrupt["type"] == "error" and err_corrupt["code"] == "invalid_frame"

            # Stream remains usable after errors
            ws.send_bytes(_png_bytes(48, 32))
            ok = ws.receive_json()
            assert ok["type"] == "frame"
            assert _decode_data_url(ok["image"]).size == (48, 32)


def test_ws_drop_oldest_backpressure(monkeypatch: pytest.MonkeyPatch):
    engine = DesmokeEngine(img_size=(256, 320), auto_discover=False, device="cpu")
    orig_infer = engine.infer_rgb_array

    def _slow_infer(rgb_np, target_size=None, preserve_aspect=False):
        time.sleep(0.25)
        return orig_infer(rgb_np, target_size=target_size, preserve_aspect=preserve_aspect)

    monkeypatch.setattr(engine, "infer_rgb_array", _slow_infer)
    app = create_app(engine=engine)
    frame = _png_bytes(32, 32)

    with TestClient(app) as tc, tc.websocket_connect("/ws/desmoke") as ws:
        assert ws.receive_json()["type"] == "status"
        for _ in range(4):
            ws.send_bytes(frame)
        first = ws.receive_json()
        assert first["type"] == "frame"
        assert first["seq"] == 1
        second = ws.receive_json()
        assert second["type"] == "frame"
        assert second["seq"] == 4
        assert second["dropped_frames"] >= 2
