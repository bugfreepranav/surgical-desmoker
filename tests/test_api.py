from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.engine import UPLOADED_CHECKPOINTS_DIR, DesmokeEngine
from app.server import create_app
from models.desmoker import SurgicalDesmoker as ModularSurgicalDesmoker


def _image_bytes(fmt: str = "PNG", width: int = 160, height: int = 120) -> bytes:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[..., 0] = 190
    arr[..., 1] = 110
    arr[..., 2] = 95
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return buf.getvalue()


def _decode_data_url(data_url: str) -> Image.Image:
    _, b64 = data_url.split(",", 1)
    return Image.open(io.BytesIO(base64.b64decode(b64)))


@pytest.fixture()
def client():
    engine = DesmokeEngine(img_size=(256, 320), auto_discover=False, device="cpu")
    app = create_app(engine=engine)
    with TestClient(app) as tc:
        yield tc


def test_root_serves_frontend_html(client: TestClient):
    res = client.get("/")
    assert res.status_code == 200
    assert "Surgical Desmoker" in res.text
    assert "/static/app.js" in res.text


def test_health_and_checkpoints(client: TestClient):
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["mode"] == "demo_untrained"
    assert data["img_h"] == 256 and data["img_w"] == 320

    ckpt_res = client.get("/api/checkpoints")
    assert ckpt_res.status_code == 200
    assert "checkpoints" in ckpt_res.json()


@pytest.mark.parametrize("fmt", ["png", "jpeg", "webp"])
def test_desmoke_image_formats_and_dimensions(client: TestClient, fmt: str):
    pil_fmt = {"png": "PNG", "jpeg": "JPEG", "webp": "WEBP"}[fmt]
    payload = _image_bytes(fmt=pil_fmt, width=200, height=150)

    res = client.post(
        "/api/desmoke/image",
        files={"file": (f"test.{fmt}", payload, f"image/{fmt}")},
        data={"output_format": fmt, "include_smoke_map": "true", "include_heatmap": "true"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["output_format"] == fmt
    assert body["original_size"] == {"width": 200, "height": 150}
    assert body["timings"]["inference_ms"] > 0
    assert body["timings"]["total_ms"] >= body["timings"]["inference_ms"]

    out_img = _decode_data_url(body["clean_image"])
    assert out_img.size == (200, 150)

    smoke_img = _decode_data_url(body["smoke_map"])
    assert smoke_img.size == (200, 150)

    heatmap_img = _decode_data_url(body["smoke_heatmap"])
    assert heatmap_img.size == (200, 150)


def test_desmoke_image_raw_and_synthetic_smoke_and_aspect(client: TestClient):
    payload = _image_bytes(fmt="PNG", width=240, height=135)

    raw_res = client.post(
        "/api/desmoke/image/raw",
        files={"file": ("frame.png", payload, "image/png")},
        data={"output_format": "png", "preserve_aspect": "true"},
    )
    assert raw_res.status_code == 200
    assert raw_res.headers["content-type"] == "image/png"
    assert float(raw_res.headers["x-inference-ms"]) > 0
    decoded = Image.open(io.BytesIO(raw_res.content))
    assert decoded.size == (240, 135)

    synth_res = client.post(
        "/api/desmoke/image",
        files={"file": ("clean.png", payload, "image/png")},
        data={"synthesize_input_smoke": "true"},
    )
    assert synth_res.status_code == 200
    assert synth_res.json()["input_image"] is not None


def test_desmoke_image_validation_errors(client: TestClient):
    empty_res = client.post("/api/desmoke/image", files={"file": ("empty.png", b"", "image/png")})
    assert empty_res.status_code == 400

    bad_res = client.post("/api/desmoke/image", files={"file": ("bad.png", b"hello world", "image/png")})
    assert bad_res.status_code == 400

    valid = _image_bytes()
    bad_dim_res = client.post(
        "/api/desmoke/image",
        files={"file": ("ok.png", valid, "image/png")},
        data={"target_h": "100", "target_w": "100"},
    )
    assert bad_dim_res.status_code == 400

    zero_dim_res = client.post(
        "/api/desmoke/image",
        files={"file": ("ok.png", valid, "image/png")},
        data={"target_h": "0", "target_w": "0"},
    )
    assert zero_dim_res.status_code == 400

    half_dim_res = client.post(
        "/api/desmoke/image",
        files={"file": ("ok.png", valid, "image/png")},
        data={"target_h": "256"},
    )
    assert half_dim_res.status_code == 400


def test_sample_endpoint(client: TestClient):
    res = client.post("/api/sample", data={"width": "320", "height": "256"})
    assert res.status_code == 200
    body = res.json()
    assert body["width"] == 320 and body["height"] == 256
    assert _decode_data_url(body["smoky_image"]).size == (320, 256)
    assert _decode_data_url(body["clean_reference"]).size == (320, 256)


def test_checkpoint_upload_security_and_reset(client: TestClient):
    # Path traversal must be blocked
    trav_res = client.post("/api/checkpoint/load", data={"checkpoint_path": "../../models/desmoker.py"})
    assert trav_res.status_code == 404

    # Invalid extension blocked
    bad_ext = client.post(
        "/api/checkpoint/load",
        files={"file": ("bad.txt", b"not a checkpoint", "text/plain")},
    )
    assert bad_ext.status_code == 400

    # Valid checkpoint upload
    model = ModularSurgicalDesmoker(img_size=(256, 320), pretrained=False)
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    ckpt_name = "pytest_temp_modular.pt"
    uploaded_target: Path = UPLOADED_CHECKPOINTS_DIR / ckpt_name

    try:
        up_res = client.post(
            "/api/checkpoint/load",
            files={"file": (f"..{ckpt_name}", buf.getvalue(), "application/octet-stream")},
        )
        assert up_res.status_code == 200
        assert up_res.json()["mode"] == "trained"
        assert up_res.json()["checkpoint_name"] == ckpt_name

        # Reset back to demo mode
        reset_res = client.post("/api/checkpoint/load", data={"reset_demo": "true"})
        assert reset_res.status_code == 200
        assert reset_res.json()["mode"] == "demo_untrained"

        # Incomplete state_dict (passes inspect_checkpoint, fails strict load) returns 400 and cleans up
        bad_buf = io.BytesIO()
        torch.save({"head.smoke.0.weight": torch.zeros(1, 3, 3, 3)}, bad_buf)
        bad_name = "pytest_incomplete_modular.pt"
        bad_target = UPLOADED_CHECKPOINTS_DIR / bad_name
        bad_res = client.post(
            "/api/checkpoint/load",
            files={"file": (bad_name, bad_buf.getvalue(), "application/octet-stream")},
        )
        assert bad_res.status_code == 400
        assert not bad_target.exists()
    finally:
        uploaded_target.unlink(missing_ok=True)
