"""Pydantic schemas for the Paper Scalpel 2.0 Storyboard IR and Manim Video Pipeline."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

StylePreset = Literal["arxiv_obsidian", "3b1b_dark", "chalkboard", "paper_light"]
BeatType = Literal["hook", "architecture", "equation", "benchmark", "ablation", "verdict"]
VideoQuality = Literal["low", "medium", "high"]
TTSMode = Literal["edge", "openai", "silent"]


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
    bullet_points: list[str] = Field(default_factory=list)
    equations: list[str] = Field(default_factory=list)
    flow_nodes: list[FlowNode] = Field(default_factory=list)
    flow_edges: list[FlowEdge] = Field(default_factory=list)
    chart_title: str = Field(default="", max_length=100)
    chart_items: list[ChartDatum] = Field(default_factory=list)
    callout: str = Field(default="", max_length=220)


class StoryboardScene(BaseModel):
    scene_id: str = Field(..., min_length=1, max_length=40)
    beat_type: BeatType = "hook"
    title: str = Field(..., min_length=1, max_length=90)
    subtitle: str = Field(default="", max_length=140)
    narration: str = Field(..., min_length=1, max_length=1800)
    duration_sec: float = Field(default=12.0, ge=3.0, le=90.0)
    citations: list[str] = Field(default_factory=list)
    visual: SceneVisualSpec = Field(default_factory=SceneVisualSpec)


class VideoStoryboard(BaseModel):
    paper_title: str = Field(..., min_length=1, max_length=240)
    arxiv_id: str | None = None
    style_preset: StylePreset = "3b1b_dark"
    target_duration_sec: int = Field(default=120, ge=30, le=600)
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
