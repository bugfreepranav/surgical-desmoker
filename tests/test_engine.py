from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from app.engine import (
    MAX_MODEL_DIM,
    DesmokeEngine,
    decode_image_bytes,
    infer_resolution_from_pos_embed,
    unwrap_state_dict,
)
from models.desmoker import SurgicalDesmoker as ModularSurgicalDesmoker
from surgical_desmoker import SurgicalDesmoker as StandaloneSurgicalDesmoker


def _make_png_bytes(width: int = 160, height: int = 120) -> bytes:
    arr = np.full((height, width, 3), 140, dtype=np.uint8)
    arr[:, : width // 2, 0] = 210
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_unwrap_state_dict_handles_wrappers_and_prefixes():
    t = torch.zeros(2, 2)
    raw = {"model": {"module.head.smoke.weight": t, "_orig_mod.head.smoke.bias": t}, "epoch": 5}
    cleaned = unwrap_state_dict(raw)
    assert set(cleaned.keys()) == {"head.smoke.weight", "head.smoke.bias"}

    with pytest.raises(ValueError):
        unwrap_state_dict({"epoch": 1, "note": "no tensors"})


def test_infer_resolution_from_pos_embed():
    assert infer_resolution_from_pos_embed(torch.zeros(1, 1281, 768)) == (512, 640)
    assert infer_resolution_from_pos_embed(torch.zeros(1, 321, 768)) == (256, 320)
    assert infer_resolution_from_pos_embed(torch.zeros(1, 721, 768)) == (384, 480)
    assert infer_resolution_from_pos_embed(torch.zeros(1, 197, 768)) == (224, 224)
    # 20 * 28 = 560 patches -> (320, 448)
    assert infer_resolution_from_pos_embed(torch.zeros(1, 561, 768)) == (320, 448)


def test_decode_image_bytes_valid_exif_and_errors():
    pil_img = decode_image_bytes(_make_png_bytes(160, 120))
    assert pil_img.size == (160, 120)
    assert pil_img.mode == "RGB"

    # EXIF orientation 6 (90 deg CW stored -> transposed upright swaps w/h)
    raw_img = Image.new("RGB", (100, 60), color=(200, 100, 50))
    exif = raw_img.getexif()
    exif[274] = 6
    buf = io.BytesIO()
    raw_img.save(buf, format="JPEG", exif=exif)
    rotated = decode_image_bytes(buf.getvalue())
    assert rotated.size == (60, 100)

    with pytest.raises(ValueError, match="empty"):
        decode_image_bytes(b"")

    with pytest.raises(ValueError, match="Invalid"):
        decode_image_bytes(b"not-a-valid-image-stream")


def test_engine_loads_both_variants_and_infers(tmp_path: Path):
    engine = DesmokeEngine(img_size=(256, 320), auto_discover=False, device="cpu")
    assert engine.mode == "demo_untrained"

    sample_rgb = np.full((180, 240, 3), 128, dtype=np.uint8)
    demo_res = engine.infer_rgb_array(sample_rgb)
    assert demo_res.clean_rgb.shape == (180, 240, 3)
    assert demo_res.smoke_gray.shape == (180, 240)
    assert demo_res.smoke_heatmap_rgb.shape == (180, 240, 3)
    assert demo_res.total_ms > 0

    # Save & load modular checkpoint
    modular_model = ModularSurgicalDesmoker(img_size=(256, 320), pretrained=False)
    mod_ckpt = tmp_path / "modular_test.pt"
    torch.save(modular_model.state_dict(), mod_ckpt)

    status = engine.load_checkpoint(mod_ckpt)
    assert status["mode"] == "trained"
    assert status["model_variant"] == "modular"
    assert (status["img_h"], status["img_w"]) == (256, 320)

    # Modular supports preserve_aspect and custom multiple-of-32 size
    mod_res = engine.infer_rgb_array(sample_rgb, target_size=(224, 224), preserve_aspect=True)
    assert mod_res.clean_rgb.shape == (180, 240, 3)
    assert (mod_res.model_height, mod_res.model_width) == (224, 224)

    # Save & load wrapped standalone checkpoint with DDP module. prefix
    standalone_model = StandaloneSurgicalDesmoker(img_size=(256, 320), pretrained=False)
    wrapped_sd = {"model": {f"module.{k}": v for k, v in standalone_model.state_dict().items()}}
    stand_ckpt = tmp_path / "standalone_test.pt"
    torch.save(wrapped_sd, stand_ckpt)

    status_stand = engine.load_checkpoint(stand_ckpt)
    assert status_stand["mode"] == "trained"
    assert status_stand["model_variant"] == "standalone"
    assert (status_stand["img_h"], status_stand["img_w"]) == (256, 320)

    stand_res = engine.infer_rgb_array(sample_rgb)
    assert stand_res.clean_rgb.shape == (180, 240, 3)

    with pytest.raises(ValueError, match="fixed to 256x320"):
        engine.infer_rgb_array(sample_rgb, target_size=(224, 224))


def test_synthetic_sample_and_smoke_injection():
    engine = DesmokeEngine(img_size=(256, 320), auto_discover=False, device="cpu")
    smoky, clean, smoke_gt = engine.generate_synthetic_sample(width=320, height=256)
    assert smoky.shape == (256, 320, 3) and smoky.dtype == np.uint8
    assert clean.shape == (256, 320, 3) and clean.dtype == np.uint8
    assert smoke_gt.shape == (256, 320) and smoke_gt.dtype == np.uint8


def test_explicit_missing_checkpoint_and_non_positive_target_size(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Checkpoint file not found"):
        DesmokeEngine(checkpoint_path=tmp_path / "missing.pt", auto_discover=False, device="cpu")

    engine = DesmokeEngine(img_size=(256, 320), auto_discover=False, device="cpu")
    sample_rgb = np.full((64, 64, 3), 128, dtype=np.uint8)
    for bad_size in ((0, 0), (-32, 256), (256, -32)):
        with pytest.raises(ValueError, match="positive multiples of 32"):
            engine.infer_rgb_array(sample_rgb, target_size=bad_size)

    with pytest.raises(ValueError, match=f"must not exceed {MAX_MODEL_DIM}"):
        engine.infer_rgb_array(sample_rgb, target_size=(MAX_MODEL_DIM + 32, 256))
