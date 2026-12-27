"""Pydantic schemas for the Paper Scalpel 2.0 Storyboard IR and Manim Video Pipeline."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, Field

_OLD_STYLES = {"paper_light": "light", "arxiv_obsidian": "dark", "3b1b_dark": "dark", "chalkboard": "dark"}
# Storyboards saved with an older style name still open.
StylePreset = Annotated[
    Literal["light", "dark"],
    BeforeValidator(lambda v: _OLD_STYLES.get(v, v) if isinstance(v, str) else v),
]
BeatType = Literal["hook", "architecture", "equation", "benchmark", "ablation", "verdict"]
VisualKind = Literal[
    "auto",
    "concept_split",
    "dataflow_packets",
    "equation_walkthrough",
    "matrix_grid",
    "scaling_curve",
    "benchmark_bars",
    "key_takeaways",
]
GenerationMode = Literal["ai", "heuristic", "demo"]
VideoQuality = Literal["low", "medium", "high"]
TTSMode = Literal["edge", "openai", "silent"]


class VisualBeat(BaseModel):
    narration: str = Field(..., min_length=1, max_length=600)
    visual_cue: str = Field(default="", max_length=200)
    focus: str = Field(default="", max_length=80)


class SplitSide(BaseModel):
    heading: str = Field(..., min_length=1, max_length=60)
    badge: str = Field(default="", max_length=40)
    items: list[str] = Field(default_factory=list)


class ConceptSplitSpec(BaseModel):
    left: SplitSide
    right: SplitSide
    transform_label: str = Field(default="", max_length=60)


class MatrixGridSpec(BaseModel):
    title: str = Field(default="", max_length=100)
    rows: int = Field(default=4, ge=2, le=8)
    cols: int = Field(default=6, ge=2, le=10)
    row_label: str = Field(default="Tokens", max_length=40)
    col_label: str = Field(default="Channels", max_length=40)
    mode: Literal["quantize", "attention", "prune", "tile"] = "quantize"
    before_caption: str = Field(default="", max_length=100)
    after_caption: str = Field(default="", max_length=100)


class EquationStep(BaseModel):
    symbol: str = Field(..., min_length=1, max_length=48)
    meaning: str = Field(..., min_length=1, max_length=160)


class CurveSeries(BaseModel):
    label: str = Field(..., min_length=1, max_length=48)
    kind: Literal["quadratic", "linear", "log", "sqrt", "sublinear"] = "linear"
    highlight: bool = False


class ScalingCurveSpec(BaseModel):
    title: str = Field(default="", max_length=100)
    x_label: str = Field(default="Context Length", max_length=48)
    y_label: str = Field(default="Cost", max_length=48)
    series: list[CurveSeries] = Field(default_factory=list)


class FlowNode(BaseModel):
    id: str = Field(..., min_length=1, max_length=40)
    label: str = Field(..., min_length=1, max_length=60)
    sublabel: str = Field(default="", max_length=80)


class FlowEdge(BaseModel):
    src: str = Field(..., min_length=1, max_length=40)
    dst: str = Field(..., min_length=1, max_length=40)
    label: str = Field(default="", max_length=40)


class ChartDatum(BaseModel):
    label: str = Field(..., min_length=1, max_length=48)
    value: float
    unit: str = Field(default="", max_length=16)
    highlight: bool = False


class SceneVisualSpec(BaseModel):
    visual_kind: VisualKind = "auto"
    bullet_points: list[str] = Field(default_factory=list)
    equations: list[str] = Field(default_factory=list)
    equation_steps: list[EquationStep] = Field(default_factory=list)
    flow_nodes: list[FlowNode] = Field(default_factory=list)
    flow_edges: list[FlowEdge] = Field(default_factory=list)
    concept_split: ConceptSplitSpec | None = None
    matrix_grid: MatrixGridSpec | None = None
    scaling_curve: ScalingCurveSpec | None = None
    chart_title: str = Field(default="", max_length=100)
    chart_items: list[ChartDatum] = Field(default_factory=list)
    callout: str = Field(default="", max_length=220)


class StoryboardScene(BaseModel):
    scene_id: str = Field(..., min_length=1, max_length=40)
    beat_type: BeatType = "hook"
    title: str = Field(..., min_length=1, max_length=90)
    subtitle: str = Field(default="", max_length=140)
    narration: str = Field(..., min_length=1, max_length=1800)
    beats: list[VisualBeat] = Field(default_factory=list)
    duration_sec: float = Field(default=12.0, ge=3.0, le=90.0)
    citations: list[str] = Field(default_factory=list)
    visual: SceneVisualSpec = Field(default_factory=SceneVisualSpec)


class VideoStoryboard(BaseModel):
    paper_title: str = Field(..., min_length=1, max_length=240)
    arxiv_id: str | None = None
    style_preset: StylePreset = "light"
    target_duration_sec: int = Field(default=120, ge=30, le=600)
    generation_mode: GenerationMode = "heuristic"
    scenes: list[StoryboardScene] = Field(..., min_length=1, max_length=10)


class RenderConfig(BaseModel):
    quality: VideoQuality = "low"
    tts_mode: TTSMode = "edge"
    tts_voice: str = "en-US-AndrewNeural"
    max_retries: int = Field(default=3, ge=0, le=5)
    enable_vision_qa: bool = False
    burn_subtitles: bool = False
    use_llm_coder: bool = True
    tts_base_url: str = "https://api.openai.com/v1"
    tts_api_key: str = ""
    tts_model: str = "tts-1"


class RenderEvent(BaseModel):
    step: str
    status: Literal["info", "success", "warning", "error"] = "info"
    message: str
    scene_id: str | None = None
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    code: str | None = None


class SceneRenderReport(BaseModel):
    scene_id: str
    class_name: str
    attempts: int
    used_fallback_template: bool = False
    vision_qa_passed: bool | None = None
    audio_duration_sec: float
    error: str = ""


class RenderResult(BaseModel):
    ok: bool
    mp4_path: str = ""
    srt_path: str = ""
    bundle_path: str = ""
    total_duration_sec: float = 0.0
    error: str = ""
    scene_reports: list[SceneRenderReport] = Field(default_factory=list)
