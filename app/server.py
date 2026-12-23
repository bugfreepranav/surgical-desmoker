from __future__ import annotations

import asyncio
import contextlib
import os
import re
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import uvicorn
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app.engine import (
    CHECKPOINT_EXTENSIONS,
    MAX_MODEL_DIM,
    PROJECT_ROOT,
    TRAINED_MODELS_DIR,
    UPLOADED_CHECKPOINTS_DIR,
    DesmokeEngine,
    OutputFormat,
    decode_image_bytes,
    encode_rgb_to_data_url,
)
from app.schemas import (
    CheckpointListResponse,
    DesmokeImageResponse,
    EngineStatus,
    ImageDimensions,
    SampleImageResponse,
    TimingBreakdown,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_IMAGE_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_STREAM_FRAME_BYTES = 4 * 1024 * 1024
MAX_CKPT_UPLOAD_BYTES = 1024 * 1024 * 1024
VALID_OUTPUT_FORMATS: set[str] = {"png", "jpeg", "webp"}
SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_filename(filename: str) -> str:
    base = Path(filename or "checkpoint.pt").name
    cleaned = SAFE_FILENAME_RE.sub("_", base).lstrip(".").rstrip("._")
    return cleaned or "checkpoint.pt"


def _resolve_allowed_checkpoint_path(raw_path: str) -> Path:
    """Resolve a user-selected checkpoint path strictly within allowed directories."""
    cleaned = raw_path.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="checkpoint_path cannot be empty.")

    candidate = Path(cleaned)
    search_targets: list[Path] = []
    if not candidate.is_absolute():
        search_targets.append((PROJECT_ROOT / candidate).resolve())
        search_targets.append((TRAINED_MODELS_DIR / candidate.name).resolve())
        search_targets.append((UPLOADED_CHECKPOINTS_DIR / candidate.name).resolve())
    else:
        search_targets.append(candidate.resolve())

    allowed_roots = (TRAINED_MODELS_DIR.resolve(), UPLOADED_CHECKPOINTS_DIR.resolve())
    for resolved in search_targets:
        if (
            any(root == resolved or root in resolved.parents for root in allowed_roots)
            and resolved.is_file()
            and resolved.suffix.lower() in CHECKPOINT_EXTENSIONS
        ):
            return resolved

    raise HTTPException(
        status_code=404,
        detail="Checkpoint not found inside trained_models/ or uploaded checkpoints.",
    )


def _get_engine(request: Request) -> DesmokeEngine:
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="Inference engine is not initialized.")
    return engine


async def _save_upload_to_temp(file: UploadFile, directory: Path, max_bytes: int) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    fd, raw_tmp = tempfile.mkstemp(prefix=".upload_", suffix=".tmp", dir=directory)
    tmp_path = Path(raw_tmp)
    total_bytes = 0
    try:
        with os.fdopen(fd, "wb") as out_f:
            while chunk := await file.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(status_code=413, detail="Checkpoint exceeds 1 GB size limit.")
                await run_in_threadpool(out_f.write, chunk)
        return tmp_path
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def create_app(engine: DesmokeEngine | None = None) -> FastAPI:
    """Create the combined FastAPI backend + static frontend application."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        if engine is not None:
            fastapi_app.state.engine = engine
        elif not hasattr(fastapi_app.state, "engine") or fastapi_app.state.engine is None:
            env_ckpt = os.environ.get("DESMOKER_CKPT") or None
            env_pretrained = os.environ.get("DESMOKER_MAE_PRETRAINED", "0") == "1"
            fastapi_app.state.engine = DesmokeEngine(
                checkpoint_path=env_ckpt,
                pretrained_backbone=env_pretrained,
            )
        yield

    app = FastAPI(
        title="Surgical Desmoker Studio",
        description="Combined Frontend + Backend API for Surgical Smoke Removal (ViT-B + DPT)",
        version="1.0.0",
        lifespan=lifespan,
    )

    if engine is not None:
        app.state.engine = engine

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health", response_model=EngineStatus)
    def health(request: Request):
        return _get_engine(request).get_status()

    @app.get("/api/checkpoints", response_model=CheckpointListResponse)
    def list_checkpoints(request: Request):
        eng = _get_engine(request)
        status = eng.get_status()
        return {
            "checkpoints": status["available_checkpoints"],
            "active_checkpoint_path": status["checkpoint_path"],
        }

    @app.post("/api/checkpoint/load", response_model=EngineStatus)
    async def load_checkpoint(
        request: Request,
        file: Annotated[UploadFile | None, File()] = None,
        checkpoint_path: Annotated[str | None, Form()] = None,
        variant: Annotated[Literal["modular", "standalone"] | None, Form()] = None,
        img_h: Annotated[int | None, Form()] = None,
        img_w: Annotated[int | None, Form()] = None,
        reset_demo: Annotated[bool, Form()] = False,
    ):
        eng = _get_engine(request)

        override_size: tuple[int, int] | None = None
        if img_h is not None or img_w is not None:
            if img_h is None or img_w is None:
                raise HTTPException(status_code=400, detail="Both img_h and img_w must be provided together.")
            if img_h <= 0 or img_w <= 0 or img_h % 32 != 0 or img_w % 32 != 0:
                raise HTTPException(status_code=400, detail="img_h and img_w must be positive multiples of 32.")
            if img_h > MAX_MODEL_DIM or img_w > MAX_MODEL_DIM:
                raise HTTPException(status_code=400, detail=f"img_h and img_w must not exceed {MAX_MODEL_DIM}.")
            override_size = (img_h, img_w)

        if reset_demo:
            return await run_in_threadpool(eng.reset_to_demo, override_size, variant)

        if file is not None:
            safe_name = _sanitize_filename(file.filename or "uploaded_model.pt")
            if Path(safe_name).suffix.lower() not in CHECKPOINT_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail="Unsupported checkpoint extension. Upload a .pt, .pth, or .ckpt file.",
                )

            dest = UPLOADED_CHECKPOINTS_DIR / safe_name
            tmp_path = await _save_upload_to_temp(file, UPLOADED_CHECKPOINTS_DIR, MAX_CKPT_UPLOAD_BYTES)
            try:
                return await run_in_threadpool(
                    eng.load_checkpoint,
                    tmp_path,
                    variant,
                    override_size,
                    dest,
                )
            except (ValueError, RuntimeError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Failed to load uploaded checkpoint: {exc}") from exc
            finally:
                tmp_path.unlink(missing_ok=True)

        if checkpoint_path:
            resolved = _resolve_allowed_checkpoint_path(checkpoint_path)
            try:
                return await run_in_threadpool(eng.load_checkpoint, resolved, variant, override_size)
            except (ValueError, RuntimeError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        raise HTTPException(
            status_code=400,
            detail="Provide either a checkpoint file, checkpoint_path, or reset_demo=true.",
        )

    @app.post("/api/sample", response_model=SampleImageResponse)
    def generate_sample(
        request: Request,
        width: Annotated[int, Form()] = 640,
        height: Annotated[int, Form()] = 512,
    ):
        if width < 128 or height < 128 or width > 1280 or height > 1280:
            raise HTTPException(status_code=400, detail="Sample dimensions must be between 128 and 1280.")
        eng = _get_engine(request)
        smoky_np, clean_np, smoke_gt_np = eng.generate_synthetic_sample(width=width, height=height)
        smoky_url, _ = encode_rgb_to_data_url(smoky_np, fmt="png")
        clean_url, _ = encode_rgb_to_data_url(clean_np, fmt="png")
        smoke_url, _ = encode_rgb_to_data_url(smoke_gt_np, fmt="png")
        return {
            "smoky_image": smoky_url,
            "clean_reference": clean_url,
            "smoke_map_gt": smoke_url,
            "width": width,
            "height": height,
        }

    def _decode_and_infer(
        eng: DesmokeEngine,
        raw_bytes: bytes,
        synthesize_input_smoke: bool,
        preserve_aspect: bool,
        target_size: tuple[int, int] | None,
    ):
        pil_img = decode_image_bytes(raw_bytes)
        rgb_np = np.asarray(pil_img)
        input_overridden_np: np.ndarray | None = None
        if synthesize_input_smoke:
            rgb_np, _ = eng.apply_synthetic_smoke(rgb_np)
            input_overridden_np = rgb_np
        result = eng.infer_rgb_array(
            rgb_np,
            target_size=target_size,
            preserve_aspect=preserve_aspect,
        )
        return result, input_overridden_np

    async def _run_desmoke_from_upload(
        request: Request,
        file: UploadFile,
        synthesize_input_smoke: bool,
        preserve_aspect: bool,
        target_h: int | None,
        target_w: int | None,
    ):
        eng = _get_engine(request)
        raw_bytes = await file.read(MAX_IMAGE_UPLOAD_BYTES + 1)
        if len(raw_bytes) > MAX_IMAGE_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Image exceeds 25 MB maximum upload size.")

        target_size: tuple[int, int] | None = None
        if target_h is not None or target_w is not None:
            if target_h is None or target_w is None:
                raise HTTPException(status_code=400, detail="Both target_h and target_w must be provided together.")
            target_size = (target_h, target_w)

        try:
            result, input_overridden_np = await run_in_threadpool(
                _decode_and_infer,
                eng,
                raw_bytes,
                synthesize_input_smoke,
                preserve_aspect,
                target_size,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return eng, result, input_overridden_np

    def _encode_desmoke_json(
        eng: DesmokeEngine,
        result,
        input_overridden_np: np.ndarray | None,
        output_format: OutputFormat,
        include_smoke_map: bool,
        include_heatmap: bool,
    ):
        clean_url, _ = encode_rgb_to_data_url(result.clean_rgb, fmt=output_format)
        smoke_url = encode_rgb_to_data_url(result.smoke_gray, fmt="png")[0] if include_smoke_map else None
        heatmap_url = encode_rgb_to_data_url(result.smoke_heatmap_rgb, fmt="png")[0] if include_heatmap else None
        input_url = encode_rgb_to_data_url(input_overridden_np, fmt="png")[0] if input_overridden_np is not None else None
        fps = round(1000.0 / max(result.total_ms, 1e-3), 2)
        return {
            "clean_image": clean_url,
            "smoke_map": smoke_url,
            "smoke_heatmap": heatmap_url,
            "input_image": input_url,
            "output_format": output_format,
            "original_size": ImageDimensions(width=result.original_width, height=result.original_height),
            "model_size": ImageDimensions(width=result.model_width, height=result.model_height),
            "smoke_coverage_pct": result.smoke_coverage_pct,
            "mean_smoke_density": result.mean_smoke_density,
            "timings": TimingBreakdown(
                preprocess_ms=result.preprocess_ms,
                inference_ms=result.inference_ms,
                postprocess_ms=result.postprocess_ms,
                total_ms=result.total_ms,
                estimated_fps=fps,
            ),
            "engine": eng.get_status(),
        }

    @app.post("/api/desmoke/image", response_model=DesmokeImageResponse)
    async def desmoke_image(
        request: Request,
        file: Annotated[UploadFile, File()],
        output_format: Annotated[OutputFormat, Form()] = "png",
        include_smoke_map: Annotated[bool, Form()] = True,
        include_heatmap: Annotated[bool, Form()] = True,
        preserve_aspect: Annotated[bool, Form()] = False,
        synthesize_input_smoke: Annotated[bool, Form()] = False,
        target_h: Annotated[int | None, Form()] = None,
        target_w: Annotated[int | None, Form()] = None,
    ):
        eng, result, input_overridden_np = await _run_desmoke_from_upload(
            request=request,
            file=file,
            synthesize_input_smoke=synthesize_input_smoke,
            preserve_aspect=preserve_aspect,
            target_h=target_h,
            target_w=target_w,
        )
        return await run_in_threadpool(
            _encode_desmoke_json,
            eng,
            result,
            input_overridden_np,
            output_format,
            include_smoke_map,
            include_heatmap,
        )

    @app.post("/api/desmoke/image/raw")
    async def desmoke_image_raw(
        request: Request,
        file: Annotated[UploadFile, File()],
        output_format: Annotated[OutputFormat, Form()] = "png",
        preserve_aspect: Annotated[bool, Form()] = False,
        synthesize_input_smoke: Annotated[bool, Form()] = False,
        target_h: Annotated[int | None, Form()] = None,
        target_w: Annotated[int | None, Form()] = None,
    ):
        eng, result, _ = await _run_desmoke_from_upload(
            request=request,
            file=file,
            synthesize_input_smoke=synthesize_input_smoke,
            preserve_aspect=preserve_aspect,
            target_h=target_h,
            target_w=target_w,
        )
        _, raw_bytes = await run_in_threadpool(encode_rgb_to_data_url, result.clean_rgb, output_format)
        status = await run_in_threadpool(eng.get_status)
        headers = {
            "X-Preprocess-Ms": str(result.preprocess_ms),
            "X-Inference-Ms": str(result.inference_ms),
            "X-Postprocess-Ms": str(result.postprocess_ms),
            "X-Total-Ms": str(result.total_ms),
            "X-Model-Mode": str(status["mode"]),
            "X-Model-Variant": str(status["model_variant"]),
        }
        return Response(content=raw_bytes, media_type=f"image/{output_format}", headers=headers)

    def _parse_stream_params(websocket: WebSocket) -> tuple[OutputFormat, bool, tuple[int, int] | None]:
        qp = websocket.query_params
        output_format = qp.get("output_format", "jpeg")
        if output_format not in VALID_OUTPUT_FORMATS:
            raise ValueError(f"Unsupported output_format '{output_format}'; expected png, jpeg, or webp.")
        preserve_aspect = qp.get("preserve_aspect", "false").lower() in ("1", "true", "yes")
        raw_h = qp.get("target_h")
        raw_w = qp.get("target_w")
        if (raw_h is None) != (raw_w is None):
            raise ValueError("Both target_h and target_w query parameters must be provided together.")
        target_size: tuple[int, int] | None = None
        if raw_h is not None and raw_w is not None:
            try:
                th, tw = int(raw_h), int(raw_w)
            except ValueError as exc:
                raise ValueError("target_h and target_w must be integers.") from exc
            if th <= 0 or tw <= 0 or th % 32 != 0 or tw % 32 != 0:
                raise ValueError("target_h and target_w must be positive multiples of 32.")
            if th > MAX_MODEL_DIM or tw > MAX_MODEL_DIM:
                raise ValueError(f"target_h and target_w must not exceed {MAX_MODEL_DIM}.")
            target_size = (th, tw)
        return output_format, preserve_aspect, target_size  # type: ignore[return-value]

    def _process_stream_frame(
        eng: DesmokeEngine,
        raw_bytes: bytes,
        output_format: OutputFormat,
        preserve_aspect: bool,
        target_size: tuple[int, int] | None,
    ) -> dict:
        pil_img = decode_image_bytes(raw_bytes)
        result = eng.infer_rgb_array(
            np.asarray(pil_img),
            target_size=target_size,
            preserve_aspect=preserve_aspect,
        )
        clean_url, _ = encode_rgb_to_data_url(result.clean_rgb, fmt=output_format)
        fps = round(1000.0 / max(result.total_ms, 1e-3), 2)
        status = eng.get_status()
        return {
            "mode": status["mode"],
            "output_format": output_format,
            "original_size": {"width": result.original_width, "height": result.original_height},
            "model_size": {"width": result.model_width, "height": result.model_height},
            "timings": {
                "preprocess_ms": result.preprocess_ms,
                "inference_ms": result.inference_ms,
                "postprocess_ms": result.postprocess_ms,
                "total_ms": result.total_ms,
                "estimated_fps": fps,
            },
            "image": clean_url,
        }

    @app.websocket("/ws/desmoke")
    async def ws_desmoke(websocket: WebSocket):
        eng = getattr(websocket.app.state, "engine", None)
        if eng is None:
            await websocket.close(code=1011, reason="Inference engine is not initialized.")
            return

        try:
            output_format, preserve_aspect, target_size = _parse_stream_params(websocket)
        except ValueError as exc:
            await websocket.close(code=1008, reason=str(exc))
            return

        await websocket.accept()
        status = await run_in_threadpool(eng.get_status)
        status_payload = {
            "type": "status",
            "mode": status["mode"],
            "device": status["device"],
            "model_variant": status["model_variant"],
            "img_h": status["img_h"],
            "img_w": status["img_w"],
            "checkpoint_name": status["checkpoint_name"],
            "max_frame_bytes": MAX_STREAM_FRAME_BYTES,
            "backpressure": "drop_oldest",
        }
        if status["mode"] == "demo_untrained":
            status_payload["warning"] = (
                "demo_untrained: untrained weights loaded; outputs are not calibrated desmoking "
                "and latency is not real-time validated."
            )
        await websocket.send_json(status_payload)

        # Single-slot latest-frame mailbox implements drop_oldest backpressure.
        latest_frame: tuple[int, bytes] | None = None
        frame_ready = asyncio.Event()
        dropped_frames = 0
        seq_counter = 0
        stop_event = asyncio.Event()
        send_lock = asyncio.Lock()

        async def _safe_send_json(payload: dict) -> bool:
            async with send_lock:
                try:
                    await websocket.send_json(payload)
                    return True
                except (WebSocketDisconnect, RuntimeError):
                    stop_event.set()
                    return False

        async def _receiver() -> None:
            nonlocal latest_frame, dropped_frames, seq_counter
            while not stop_event.is_set():
                try:
                    message = await websocket.receive()
                except (WebSocketDisconnect, RuntimeError):
                    stop_event.set()
                    break

                if message.get("type") == "websocket.disconnect":
                    stop_event.set()
                    break
                if message.get("text") is not None:
                    if not await _safe_send_json(
                        {
                            "type": "error",
                            "code": "invalid_frame_type",
                            "detail": "Expected binary image frame bytes.",
                        }
                    ):
                        break
                    continue

                raw_bytes = message.get("bytes")
                if raw_bytes is None:
                    continue
                if len(raw_bytes) == 0:
                    if not await _safe_send_json(
                        {"type": "error", "code": "empty_frame", "detail": "Frame payload is empty."}
                    ):
                        break
                    continue
                if len(raw_bytes) > MAX_STREAM_FRAME_BYTES:
                    if not await _safe_send_json(
                        {
                            "type": "error",
                            "code": "frame_too_large",
                            "detail": f"Frame exceeds {MAX_STREAM_FRAME_BYTES} byte streaming limit.",
                        }
                    ):
                        break
                    continue

                seq_counter += 1
                if latest_frame is not None:
                    dropped_frames += 1
                latest_frame = (seq_counter, raw_bytes)
                frame_ready.set()

        async def _worker() -> None:
            nonlocal latest_frame
            while not stop_event.is_set():
                await frame_ready.wait()
                frame_ready.clear()
                if stop_event.is_set() or latest_frame is None:
                    continue
                seq_id, raw_bytes = latest_frame
                latest_frame = None
                try:
                    frame_data = await run_in_threadpool(
                        _process_stream_frame,
                        eng,
                        raw_bytes,
                        output_format,
                        preserve_aspect,
                        target_size,
                    )
                except ValueError as exc:
                    if not await _safe_send_json(
                        {"type": "error", "code": "invalid_frame", "seq": seq_id, "detail": str(exc)}
                    ):
                        break
                    continue

                payload = {
                    "type": "frame",
                    "seq": seq_id,
                    "dropped_frames": dropped_frames,
                    **frame_data,
                }
                if not await _safe_send_json(payload):
                    break

        recv_task = asyncio.create_task(_receiver())
        work_task = asyncio.create_task(_worker())
        try:
            _, pending = await asyncio.wait({recv_task, work_task}, return_when=asyncio.FIRST_COMPLETED)
            stop_event.set()
            frame_ready.set()
            for task in pending:
                task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.gather(recv_task, work_task, return_exceptions=True)
        finally:
            latest_frame = None

    return app


app = create_app()

if __name__ == "__main__":
    uvicorn.run("app.server:app", host="127.0.0.1", port=8000, reload=False)
