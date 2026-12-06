"""BYO-API Manim Paper Explainer Video Engine for Paper Scalpel 2.0."""

from __future__ import annotations

from paper_scalpel.video.director import StoryboardDirector
from paper_scalpel.video.pipeline import VideoPipeline
from paper_scalpel.video.sandbox import render_scene_sandboxed, validate_manim_ast
from paper_scalpel.video.schema import (
    BeatType,
    ChartDatum,
    FlowEdge,
    FlowNode,
    RenderConfig,
    RenderEvent,
    RenderResult,
    SceneVisualSpec,
    StoryboardScene,
    StylePreset,
    VideoStoryboard,
)

__all__ = [
    "BeatType",
    "ChartDatum",
    "FlowEdge",
    "FlowNode",
    "RenderConfig",
    "RenderEvent",
    "RenderResult",
    "SceneVisualSpec",
    "StoryboardDirector",
    "StoryboardScene",
    "StylePreset",
    "VideoPipeline",
    "VideoStoryboard",
    "render_scene_sandboxed",
    "validate_manim_ast",
]
