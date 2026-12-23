from typing import Literal

from pydantic import BaseModel, Field


class CheckpointInfo(BaseModel):
    name: str
    path: str
    size_mb: float
    source: Literal["trained_models", "uploaded"]


class EngineStatus(BaseModel):
    status: Literal["ok"] = "ok"
    device: str
    model_variant: Literal["modular", "standalone"]
    mode: Literal["trained", "demo_untrained"]
    checkpoint_name: str | None = None
    checkpoint_path: str | None = None
    img_h: int
    img_w: int
    dec_ch: int
    parameters_m: float
    available_checkpoints: list[CheckpointInfo] = Field(default_factory=list)


class CheckpointListResponse(BaseModel):
    checkpoints: list[CheckpointInfo]
    active_checkpoint_path: str | None = None


class TimingBreakdown(BaseModel):
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    total_ms: float
    estimated_fps: float


class ImageDimensions(BaseModel):
    width: int
    height: int


class DesmokeImageResponse(BaseModel):
    clean_image: str
    smoke_map: str | None = None
    smoke_heatmap: str | None = None
    input_image: str | None = None
    output_format: str
    original_size: ImageDimensions
    model_size: ImageDimensions
    smoke_coverage_pct: float
    mean_smoke_density: float
    timings: TimingBreakdown
    engine: EngineStatus


class SampleImageResponse(BaseModel):
    smoky_image: str
    clean_reference: str
    smoke_map_gt: str
    width: int
    height: int
