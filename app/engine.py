from __future__ import annotations

import base64
import io
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.synthesizer import GPUSmokeSynthesizer
from models.desmoker import SurgicalDesmoker as ModularSurgicalDesmoker
from surgical_desmoker import SurgicalDesmoker as StandaloneSurgicalDesmoker

ModelVariant = Literal["modular", "standalone"]
OutputFormat = Literal["png", "jpeg", "webp"]

TRAINED_MODELS_DIR = PROJECT_ROOT / "trained_models"
UPLOADED_CHECKPOINTS_DIR = PROJECT_ROOT / "app" / "uploads" / "checkpoints"
CHECKPOINT_EXTENSIONS = {".pt", ".pth", ".ckpt"}
MAX_MODEL_DIM = 2048

KNOWN_PATCH_RESOLUTIONS: dict[int, tuple[int, int]] = {
    196: (224, 224),
    256: (256, 256),
    320: (256, 320),
    400: (320, 320),
    576: (384, 384),
    720: (384, 480),
    960: (384, 640),
    1024: (512, 512),
    1200: (480, 640),
    1280: (512, 640),
    1440: (480, 768),
    1600: (640, 640),
    2304: (576, 1024),
}


@dataclass(frozen=True)
class CheckpointMetadata:
    variant: ModelVariant
    img_h: int
    img_w: int
    dec_ch: int


@dataclass
class DesmokeResult:
    clean_rgb: np.ndarray
    smoke_gray: np.ndarray
    smoke_heatmap_rgb: np.ndarray
    original_width: int
    original_height: int
    model_width: int
    model_height: int
    smoke_coverage_pct: float
    mean_smoke_density: float
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    total_ms: float


def unwrap_state_dict(raw_obj: Any) -> dict[str, torch.Tensor]:
    """Extract and normalize a model state_dict from common checkpoint wrappers."""
    candidate = raw_obj
    if isinstance(raw_obj, dict):
        for key in ("state_dict", "model_state_dict", "model", "net"):
            inner = raw_obj.get(key)
            if isinstance(inner, dict) and inner:
                candidate = inner
                break

    if not isinstance(candidate, dict) or not candidate:
        raise ValueError("Checkpoint does not contain a valid state_dict mapping.")

    cleaned: dict[str, torch.Tensor] = {}
    for k, v in candidate.items():
        if not isinstance(k, str) or not torch.is_tensor(v):
            continue
        norm_key = k
        for prefix in ("module.", "_orig_mod."):
            norm_key = norm_key.removeprefix(prefix)
        cleaned[norm_key] = v

    if not cleaned:
        raise ValueError("Checkpoint contains no tensor parameters.")
    return cleaned


def infer_resolution_from_pos_embed(
    pos_embed: torch.Tensor | None,
    default_size: tuple[int, int] = (512, 640),
) -> tuple[int, int]:
    """Infer training (H, W) from ViT pos_embed shape (1, 1 + gh * gw, D)."""
    if pos_embed is None or pos_embed.ndim != 3 or pos_embed.shape[1] <= 1:
        return default_size

    num_patches = int(pos_embed.shape[1] - 1)
    if num_patches in KNOWN_PATCH_RESOLUTIONS:
        return KNOWN_PATCH_RESOLUTIONS[num_patches]

    target_ratio = 512.0 / 640.0
    best_pair: tuple[int, int] | None = None
    best_score = float("inf")

    for gh in range(2, int(num_patches**0.5) + 1):
        if num_patches % gh != 0:
            continue
        gw = num_patches // gh
        for h_patches, w_patches in ((gh, gw), (gw, gh)):
            even_penalty = 0.0 if (h_patches % 2 == 0 and w_patches % 2 == 0) else 10.0
            orientation_penalty = 0.0 if h_patches <= w_patches else 0.5
            ratio_diff = abs((h_patches / w_patches) - target_ratio)
            score = even_penalty + orientation_penalty + ratio_diff
            if score < best_score:
                best_score = score
                best_pair = (h_patches * 16, w_patches * 16)

    return best_pair or default_size


def inspect_checkpoint(state_dict: dict[str, torch.Tensor]) -> CheckpointMetadata:
    """Detect whether a checkpoint came from modular models/desmoker.py or surgical_desmoker.py."""
    if "head.smoke.0.weight" in state_dict:
        variant: ModelVariant = "modular"
    elif "head.smoke.weight" in state_dict:
        variant = "standalone"
    else:
        raise ValueError(
            "Unrecognized checkpoint architecture: expected 'head.smoke.0.weight' "
            "(models/desmoker.py) or 'head.smoke.weight' (surgical_desmoker.py)."
        )

    dec_ch = 256
    head_in = state_dict.get("head.net.0.weight")
    if head_in is not None and head_in.ndim == 4:
        dec_ch = int(head_in.shape[1])

    img_h, img_w = infer_resolution_from_pos_embed(state_dict.get("vit.pos_embed"))
    return CheckpointMetadata(variant=variant, img_h=img_h, img_w=img_w, dec_ch=dec_ch)


def load_checkpoint_weights(ckpt_path: Path) -> tuple[dict[str, torch.Tensor], CheckpointMetadata]:
    """Load checkpoint safely with weights_only=True and inspect its architecture."""
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    try:
        raw_obj = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(
            f"Failed to load checkpoint '{ckpt_path.name}' safely with weights_only=True: {exc}"
        ) from exc

    state_dict = unwrap_state_dict(raw_obj)
    metadata = inspect_checkpoint(state_dict)
    return state_dict, metadata


def colorize_smoke_map(smoke_gray: np.ndarray) -> np.ndarray:
    """Map single-channel uint8 smoke density [0..255] to a clinical thermal RGB heatmap."""
    norm = smoke_gray.astype(np.float32) / 255.0
    r = np.clip(norm * 2.2 - 0.35, 0.0, 1.0)
    g = np.clip(np.sin(norm * np.pi) * 0.95 + (norm**2) * 0.35, 0.0, 1.0)
    b = np.clip(0.18 + 0.55 * (1.0 - np.abs(norm - 0.25) * 2.2), 0.05, 0.85)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).round().astype(np.uint8)


def encode_rgb_to_data_url(rgb: np.ndarray, fmt: OutputFormat = "png", quality: int = 92) -> tuple[str, bytes]:
    """Encode a uint8 RGB (or grayscale) numpy array to PNG/JPEG/WEBP bytes and data URL."""
    img = Image.fromarray(rgb)
    buf = io.BytesIO()
    pil_fmt = {"png": "PNG", "jpeg": "JPEG", "webp": "WEBP"}[fmt]
    save_kwargs: dict[str, Any] = {}
    if fmt in ("jpeg", "webp"):
        save_kwargs["quality"] = quality
    if fmt == "png":
        save_kwargs["compress_level"] = 3
    img.save(buf, format=pil_fmt, **save_kwargs)
    raw = buf.getvalue()
    b64 = base64.b64encode(raw).decode("ascii")
    mime = f"image/{fmt}"
    return f"data:{mime};base64,{b64}", raw


def decode_image_bytes(image_bytes: bytes, max_pixels: int = 24_000_000) -> Image.Image:
    """Decode and validate an uploaded raster image with EXIF orientation normalization."""
    if not image_bytes:
        raise ValueError("Uploaded image file is empty.")

    prev_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(image_bytes)) as img:
            transposed = ImageOps.exif_transpose(img)
            return transposed.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise ValueError("Image resolution exceeds the maximum safe pixel limit.") from exc
    except Exception as exc:
        raise ValueError(f"Invalid or unsupported image file: {exc}") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = prev_limit


def _build_model(
    variant: ModelVariant,
    img_size: tuple[int, int],
    dec_ch: int,
    pretrained: bool,
) -> torch.nn.Module:
    if variant == "modular":
        return ModularSurgicalDesmoker(
            img_size=img_size,
            pretrained=pretrained,
            dec_ch=dec_ch,
        )
    return StandaloneSurgicalDesmoker(
        img_size=img_size,
        pretrained=pretrained,
        dec_ch=dec_ch,
    )


class DesmokeEngine:
    """Thread-safe inference engine supporting both repo model variants and hot checkpoint swap."""

    def __init__(
        self,
        checkpoint_path: Path | str | None = None,
        variant: ModelVariant = "modular",
        img_size: tuple[int, int] = (512, 640),
        dec_ch: int = 256,
        pretrained_backbone: bool = False,
        device: str | None = None,
        auto_discover: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.variant: ModelVariant = variant
        self.img_size: tuple[int, int] = img_size
        self.dec_ch: int = dec_ch
        self.mode: Literal["trained", "demo_untrained"] = "demo_untrained"
        self.checkpoint_path: Path | None = None
        self.model: torch.nn.Module
        self.synthesizer = GPUSmokeSynthesizer().to(self.device).eval()

        resolved_ckpt: Path | None = Path(checkpoint_path) if checkpoint_path else None
        if resolved_ckpt is not None and not resolved_ckpt.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {resolved_ckpt}")
        if resolved_ckpt is None and auto_discover:
            resolved_ckpt = self._discover_default_checkpoint()

        if resolved_ckpt is not None and resolved_ckpt.is_file():
            self.load_checkpoint(resolved_ckpt)
        else:
            self._init_untrained(variant=variant, img_size=img_size, dec_ch=dec_ch, pretrained=pretrained_backbone)

    def _discover_default_checkpoint(self) -> Path | None:
        candidates = self._list_checkpoint_paths()
        if not candidates:
            return None
        for priority_token in ("best", "latest"):
            for path in candidates:
                if priority_token in path.stem.lower():
                    return path
        return candidates[0]

    def _list_checkpoint_paths(self) -> list[Path]:
        found: list[Path] = []
        for directory in (TRAINED_MODELS_DIR, UPLOADED_CHECKPOINTS_DIR):
            if not directory.is_dir():
                continue
            for entry in directory.iterdir():
                if entry.is_file() and entry.suffix.lower() in CHECKPOINT_EXTENSIONS:
                    found.append(entry)
        found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return found

    def _init_untrained(
        self,
        variant: ModelVariant,
        img_size: tuple[int, int],
        dec_ch: int,
        pretrained: bool,
    ) -> None:
        with self._lock:
            model = _build_model(variant=variant, img_size=img_size, dec_ch=dec_ch, pretrained=pretrained)
            self.model = model.to(self.device).eval()
            self.variant = variant
            self.img_size = img_size
            self.dec_ch = dec_ch
            self.mode = "demo_untrained"
            self.checkpoint_path = None

    def load_checkpoint(
        self,
        ckpt_path: Path | str,
        override_variant: ModelVariant | None = None,
        override_size: tuple[int, int] | None = None,
        target_path: Path | None = None,
    ) -> dict[str, Any]:
        """Validate, build matching SurgicalDesmoker architecture, and atomically swap weights.

        When ``target_path`` is provided, ``ckpt_path`` is moved into place via
        ``os.replace`` only after validation and strict weight loading succeed.
        """
        resolved = Path(ckpt_path).resolve()
        state_dict, meta = load_checkpoint_weights(resolved)

        target_variant = override_variant or meta.variant
        native_size = (meta.img_h, meta.img_w)
        target_size = override_size or native_size
        if target_variant == "standalone" and target_size != native_size:
            raise ValueError(
                f"Standalone checkpoint weights are fixed to native resolution {native_size[0]}x{native_size[1]}."
            )
        if (
            target_size[0] <= 0
            or target_size[1] <= 0
            or target_size[0] > MAX_MODEL_DIM
            or target_size[1] > MAX_MODEL_DIM
        ):
            raise ValueError(f"Model height and width must be between 32 and {MAX_MODEL_DIM}.")
        target_dec_ch = meta.dec_ch

        model = _build_model(
            variant=target_variant,
            img_size=native_size,
            dec_ch=target_dec_ch,
            pretrained=False,
        )
        model.load_state_dict(state_dict, strict=True)
        model = model.to(self.device).eval()

        with self._lock:
            if target_path is not None:
                resolved_target = Path(target_path).resolve()
                os.replace(resolved, resolved_target)
                resolved = resolved_target
            self.model = model
            self.variant = target_variant
            self.img_size = target_size
            self.dec_ch = target_dec_ch
            self.mode = "trained"
            self.checkpoint_path = resolved

        return self.get_status()

    def reset_to_demo(
        self,
        img_size: tuple[int, int] | None = None,
        variant: ModelVariant | None = None,
    ) -> dict[str, Any]:
        """Switch back to untrained demo weights (useful for testing or changing resolution without a checkpoint)."""
        target_size = img_size or self.img_size
        target_variant = variant or self.variant
        self._init_untrained(variant=target_variant, img_size=target_size, dec_ch=256, pretrained=False)
        return self.get_status()

    def list_checkpoints(self) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for path in self._list_checkpoint_paths():
            source: Literal["trained_models", "uploaded"] = (
                "trained_models" if path.resolve().parent == TRAINED_MODELS_DIR.resolve() else "uploaded"
            )
            results.append(
                {
                    "name": path.name,
                    "path": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
                    "source": source,
                }
            )
        return results

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            param_m = round(sum(p.numel() for p in self.model.parameters()) / 1e6, 2)
            rel_ckpt: str | None = None
            if self.checkpoint_path is not None:
                try:
                    rel_ckpt = str(self.checkpoint_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
                except ValueError:
                    rel_ckpt = str(self.checkpoint_path)

            return {
                "status": "ok",
                "device": str(self.device),
                "model_variant": self.variant,
                "mode": self.mode,
                "checkpoint_name": self.checkpoint_path.name if self.checkpoint_path else None,
                "checkpoint_path": rel_ckpt,
                "img_h": self.img_size[0],
                "img_w": self.img_size[1],
                "dec_ch": self.dec_ch,
                "parameters_m": param_m,
                "available_checkpoints": self.list_checkpoints(),
            }

    def apply_synthetic_smoke(self, rgb_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Synthesize realistic surgical smoke onto a clean RGB uint8 frame using GPUSmokeSynthesizer."""
        t_clean = torch.from_numpy(rgb_np.copy()).permute(2, 0, 1).float().div(255.0)[None].to(self.device)
        with torch.inference_mode():
            smoky, alpha = self.synthesizer(t_clean)
        smoky_np = (smoky[0].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        alpha_np = (alpha[0, 0].clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
        return smoky_np, alpha_np

    def generate_synthetic_sample(self, width: int = 640, height: int = 512) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Create a procedural surgical-tissue frame + synthetic smoke for 1-click testing."""
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        yn = yy / max(height - 1, 1)
        xn = xx / max(width - 1, 1)

        dist2 = ((xn - 0.5) * 1.15) ** 2 + ((yn - 0.5) * 1.05) ** 2
        vignette = np.clip(1.05 - 0.85 * dist2, 0.2, 1.0)

        vessels = 0.5 + 0.5 * np.sin(xn * 18.0 + np.cos(yn * 11.0) * 1.6) * np.cos(yn * 14.0 - xn * 5.0)
        specular = np.exp(-(((xn - 0.42) ** 2 + (yn - 0.36) ** 2) / 0.0025)) * 0.42

        r = np.clip((0.76 - 0.14 * vessels + specular) * vignette, 0.0, 1.0)
        g = np.clip((0.34 - 0.10 * vessels + 0.08 * np.sin(xn * 9.0) + specular * 0.9) * vignette, 0.0, 1.0)
        b = np.clip((0.30 - 0.08 * vessels + specular * 0.85) * vignette, 0.0, 1.0)

        tool_mask = (xn - 0.68) * 0.7 - (yn - 0.92) * 0.55
        in_tool = (np.abs(tool_mask) < 0.045) & (xn > 0.46) & (yn > 0.48)
        r[in_tool] = 0.55
        g[in_tool] = 0.58
        b[in_tool] = 0.64

        clean_np = (np.stack([r, g, b], axis=-1) * 255.0).round().astype(np.uint8)
        smoky_np, smoke_gt_np = self.apply_synthetic_smoke(clean_np)
        return smoky_np, clean_np, smoke_gt_np

    def infer_rgb_array(
        self,
        rgb_np: np.ndarray,
        target_size: tuple[int, int] | None = None,
        preserve_aspect: bool = False,
    ) -> DesmokeResult:
        """Run SurgicalDesmoker on an RGB uint8 numpy array and return restored frame, smoke map, and timings."""
        if rgb_np.ndim != 3 or rgb_np.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) RGB array, got shape {rgb_np.shape}.")

        t_total_start = time.perf_counter()
        orig_h, orig_w = rgb_np.shape[:2]

        with self._lock:
            active_h, active_w = target_size if target_size is not None else self.img_size
            if self.variant == "standalone" and (active_h, active_w) != self.img_size:
                raise ValueError(
                    f"Standalone checkpoint is fixed to {self.img_size[0]}x{self.img_size[1]} "
                    "(dynamic_img_size is only enabled on modular checkpoints)."
                )
            if active_h <= 0 or active_w <= 0 or active_h % 32 != 0 or active_w % 32 != 0:
                raise ValueError("Model height and width must be positive multiples of 32.")
            if active_h > MAX_MODEL_DIM or active_w > MAX_MODEL_DIM:
                raise ValueError(f"Model height and width must not exceed {MAX_MODEL_DIM}.")

            t_pre_start = time.perf_counter()
            pil_in = Image.fromarray(rgb_np)
            crop_box: tuple[int, int, int, int] | None = None
            scaled_wh: tuple[int, int] | None = None

            if preserve_aspect:
                scale = min(active_w / orig_w, active_h / orig_h)
                new_w = max(1, round(orig_w * scale))
                new_h = max(1, round(orig_h * scale))
                scaled = np.asarray(pil_in.resize((new_w, new_h), Image.Resampling.BILINEAR))
                pad_left = (active_w - new_w) // 2
                pad_top = (active_h - new_h) // 2
                pad_right = active_w - new_w - pad_left
                pad_bottom = active_h - new_h - pad_top
                padded = np.pad(
                    scaled,
                    ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
                    mode="edge",
                )
                crop_box = (pad_left, pad_top, pad_left + new_w, pad_top + new_h)
                scaled_wh = (new_w, new_h)
                model_input_np = padded
            else:
                model_input_np = np.asarray(pil_in.resize((active_w, active_h), Image.Resampling.BILINEAR))

            x = (
                torch.from_numpy(model_input_np.copy())
                .permute(2, 0, 1)
                .float()
                .div(255.0)
                .unsqueeze(0)
                .to(self.device)
            )
            t_pre_end = time.perf_counter()

            t_inf_start = time.perf_counter()
            with torch.inference_mode():
                J, S = self.model.predict(x)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
            t_inf_end = time.perf_counter()

        t_post_start = time.perf_counter()
        out_np = (J[0].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        smoke_tensor = S[0, 0].clamp(0.0, 1.0).cpu().numpy()
        smoke_np = (smoke_tensor * 255.0).round().astype(np.uint8)

        if preserve_aspect and crop_box is not None and scaled_wh is not None:
            x0, y0, x1, y1 = crop_box
            out_cropped = Image.fromarray(out_np[y0:y1, x0:x1])
            smoke_cropped = Image.fromarray(smoke_np[y0:y1, x0:x1])
            clean_rgb = np.asarray(out_cropped.resize((orig_w, orig_h), Image.Resampling.BILINEAR))
            smoke_gray = np.asarray(smoke_cropped.resize((orig_w, orig_h), Image.Resampling.BILINEAR))
        else:
            clean_rgb = np.asarray(Image.fromarray(out_np).resize((orig_w, orig_h), Image.Resampling.BILINEAR))
            smoke_gray = np.asarray(Image.fromarray(smoke_np).resize((orig_w, orig_h), Image.Resampling.BILINEAR))

        smoke_heatmap_rgb = colorize_smoke_map(smoke_gray)
        mean_density = float(smoke_gray.mean() / 255.0)
        coverage_pct = float((smoke_gray >= 38).mean() * 100.0)
        t_post_end = time.perf_counter()

        preprocess_ms = round((t_pre_end - t_pre_start) * 1000.0, 2)
        inference_ms = round((t_inf_end - t_inf_start) * 1000.0, 2)
        postprocess_ms = round((t_post_end - t_post_start) * 1000.0, 2)
        total_ms = round((t_post_end - t_total_start) * 1000.0, 2)

        return DesmokeResult(
            clean_rgb=clean_rgb,
            smoke_gray=smoke_gray,
            smoke_heatmap_rgb=smoke_heatmap_rgb,
            original_width=orig_w,
            original_height=orig_h,
            model_width=active_w,
            model_height=active_h,
            smoke_coverage_pct=round(coverage_pct, 1),
            mean_smoke_density=round(mean_density, 3),
            preprocess_ms=preprocess_ms,
            inference_ms=inference_ms,
            postprocess_ms=postprocess_ms,
            total_ms=total_ms,
        )
