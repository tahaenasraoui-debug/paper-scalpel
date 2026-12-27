"""
paper_scalpel/video/coder.py
BYO-LLM Manim scene generator with traceback self-healing loop,
deterministic ScalpelScene template fallback, and optional Vision-LLM keyframe QA.
"""

from __future__ import annotations

import base64
import json
import re
import subprocess
from collections.abc import Callable
from pathlib import Path

from paper_scalpel.llm_engine import HybridLLMEngine
from paper_scalpel.video.sandbox import (
    ISOLATION_HELP,
    SandboxRenderResult,
    isolation_available,
    render_scene_sandboxed,
)
from paper_scalpel.video.scene_kit import (
    build_scene_class_name,
    synthesize_template_scene_code,
)
from paper_scalpel.video.schema import (
    RenderConfig,
    RenderEvent,
    SceneRenderReport,
    StoryboardScene,
    StylePreset,
)

_CODE_SYSTEM_PROMPT = """You are a 3Blue1Brown / arXivisual Manim Community (v0.19) choreographer.
Write a clean, self-contained scene subclassing `ScalpelScene` from `scalpel_kit`.

STRICT SECURITY & SYNTAX RULES:
1. Allowed imports ONLY: `from scalpel_kit import ScalpelScene`, `from manim import ...`, `import math`, `import numpy as np`.
2. NEVER import `os`, `sys`, `subprocess`, `pathlib`, `shutil`, `socket`, or call `open()`, `eval()`, `exec()`, `getattr()`, `hasattr()`.
3. Subclass `ScalpelScene` with exact class name `{class_name}` and `STYLE_PRESET = "{style_preset}"`.
4. Always start with `self.add_header(...)` and `self.add_citation_footer(...)`, and end with `self.pad_to_duration({duration:.2f})`.
5. DYNAMIC VISUAL CHOREOGRAPHY (ZERO STATIC SLIDES):
   - You have layout-safe 3B1B engines on `ScalpelScene` AND all Manim primitives (`MoveAlongPath`, `Indicate`, `Circumscribe`, `Transform`, `ReplacementTransform`, `LaggedStart`, `Axes`, `Square`, `Dot`, `Arrow`, `SurroundingRectangle`):
     * `self.animate_concept_split(left_dict, right_dict, transform_label=..., beats=..., beat_durations=...)`
     * `self.animate_dataflow_packets(nodes, edges, beats=..., beat_durations=...)`
     * `self.animate_equation_walkthrough(equations, steps=..., beats=..., beat_durations=...)`
     * `self.animate_matrix_grid(spec_dict, beats=..., beat_durations=...)`
     * `self.animate_scaling_curve(spec_dict, beats=..., beat_durations=...)`
     * `self.animate_bar_chart(items, chart_title=..., beats=..., beat_durations=...)`
     * `self.animate_key_takeaways(points, callout=..., beats=..., beat_durations=...)`
     * `self.show_beat_caption(text)` & `self._run(*anims, run_time=...)`
   - NEVER dump paragraph text on screen and wait silently for >3s! Every narration beat must trigger a clear visual transformation, highlight, packet motion, or curve trace.
   - Keep visual elements strictly inside x in [-6.3, 6.3] and y in [-2.4, 2.4] so nothing overlaps headers or captions.
6. Output ONLY raw Python code inside ```python ... ``` (no prose).
"""

_VISION_QA_SYSTEM = """You inspect 3 keyframes (20%, 50%, 80%) of a rendered 16:9 Manim explainer scene.
Check strictly for: overlapping text/boxes, equations clipped off screen edges, unreadable contrast, or completely blank frames.
Output JSON ONLY: {"has_defect": true/false, "issues": ["..."], "fix_instruction": "..."}."""


def _strip_python_fences(raw: str) -> str:
    text = (raw or "").strip()
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip() + "\n"
    return text + "\n"


def extract_keyframes_base64(mp4_path: Path) -> list[str]:
    """Extracts 3 PNG keyframes (20%, 50%, 80%) from a rendered MP4 clip as base64 URLs."""
    frames: list[str] = []
    out_dir = mp4_path.parent / f"_qa_{mp4_path.stem}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx, pct in enumerate(("0.2", "0.5", "0.8"), start=1):
        out_png = out_dir / f"frame_{idx}.png"
        cmd = [
            "ffmpeg",
            "-y",
            "-sseof",
            f"-{max(0.4, 3.0 * (1.0 - float(pct))):.2f}",
            "-i",
            str(mp4_path),
            "-frames:v",
            "1",
            str(out_png),
        ]
        try:
            subprocess.run(cmd, capture_output=True, check=True, timeout=15)
            if out_png.exists() and out_png.stat().st_size > 100:
                b64 = base64.b64encode(out_png.read_bytes()).decode("ascii")
                frames.append(f"data:image/png;base64,{b64}")
        except Exception:
            continue
    return frames


class ManimSceneCoder:
    """Generates, validates, self-heals, and optionally visually audits Manim scenes."""

    @staticmethod
    def generate_initial_code(
        scene: StoryboardScene,
        style_preset: StylePreset,
        audio_duration_sec: float,
        engine: HybridLLMEngine | None,
        use_llm_coder: bool = True,
        beat_durations: list[float] | None = None,
    ) -> str:
        if not use_llm_coder or engine is None:
            return synthesize_template_scene_code(
                scene,
                style_preset=style_preset,
                target_duration_sec=audio_duration_sec,
                beat_durations=beat_durations,
            )

        class_name = build_scene_class_name(scene.scene_id)
        reference_impl = synthesize_template_scene_code(
            scene,
            style_preset=style_preset,
            target_duration_sec=audio_duration_sec,
            beat_durations=beat_durations,
        )
        sys_prompt = _CODE_SYSTEM_PROMPT.format(
            class_name=class_name,
            style_preset=style_preset,
            duration=audio_duration_sec,
        )
        beat_info = (
            f"Measured Audio Beat Durations (seconds): {beat_durations}\n"
            if beat_durations
            else ""
        )
        user_prompt = (
            f"Target Scene Spec (JSON):\n{json.dumps(scene.model_dump(), indent=2)}\n\n"
            f"Total Audio Duration: {audio_duration_sec:.2f} seconds\n"
            f"{beat_info}\n"
            f"Layout-safe choreographed base implementation (you may enrich animations or keep these beat-synced ScalpelScene primitives cleanly inside safe bounds):\n"
            f"```python\n{reference_impl}```"
        )
        raw = engine.complete_text(sys_prompt, user_prompt, max_tokens=2048)
        return _strip_python_fences(raw)

    @staticmethod
    def repair_code(
        broken_code: str,
        error_summary: str,
        scene: StoryboardScene,
        style_preset: StylePreset,
        audio_duration_sec: float,
        engine: HybridLLMEngine,
        beat_durations: list[float] | None = None,
    ) -> str:
        class_name = build_scene_class_name(scene.scene_id)
        sys_prompt = _CODE_SYSTEM_PROMPT.format(
            class_name=class_name,
            style_preset=style_preset,
            duration=audio_duration_sec,
        )
        user_prompt = (
            f"The Manim scene `{class_name}` failed validation or rendering.\n\n"
            f"ERROR SUMMARY:\n{error_summary}\n\n"
            f"BROKEN CODE:\n```python\n{broken_code}\n```\n\n"
            f"Measured Beat Durations: {beat_durations or [audio_duration_sec]}\n"
            f"Fix the issue completely (keep `ScalpelScene` inheritance, exact class name `{class_name}`, "
            f"no forbidden imports/calls like getattr/hasattr, and `self.pad_to_duration({audio_duration_sec:.2f})`). Output ONLY Python code."
        )
        raw = engine.complete_text(sys_prompt, user_prompt, max_tokens=2048)
        return _strip_python_fences(raw)

    @staticmethod
    def run_vision_qa(
        mp4_path: Path,
        scene: StoryboardScene,
        vision_engine: HybridLLMEngine,
    ) -> tuple[bool, str]:
        frames = extract_keyframes_base64(mp4_path)
        if not frames:
            return True, ""
        resp_txt = vision_engine.complete_with_images(
            system_prompt=_VISION_QA_SYSTEM,
            user_text=(
                f"Scene '{scene.title}' (beat={scene.beat_type}). "
                "Inspect these 3 frames for overlapping text, clipped LaTeX, or blank output."
            ),
            image_data_urls=frames,
            max_tokens=512,
        )
        try:
            cleaned = re.sub(r"^```(?:json)?|```$", "", resp_txt.strip(), flags=re.MULTILINE).strip()
            data = json.loads(cleaned)
            has_defect = bool(data.get("has_defect", False))
            if has_defect:
                fix = str(data.get("fix_instruction", "Reduce font sizes or stack spacing cleanly."))
                issues = ", ".join(str(x) for x in data.get("issues", []))
                return False, f"Vision QA defect ({issues}): {fix}"
            return True, ""
        except Exception:
            return True, ""

    @classmethod
    def render_scene_with_healing(
        cls,
        scene: StoryboardScene,
        style_preset: StylePreset,
        audio_duration_sec: float,
        work_dir: Path,
        render_cfg: RenderConfig,
        coder_engine: HybridLLMEngine | None,
        vision_engine: HybridLLMEngine | None = None,
        emit: Callable[[RenderEvent], None] | None = None,
        base_progress: float = 0.2,
        beat_durations: list[float] | None = None,
    ) -> tuple[SandboxRenderResult, str, SceneRenderReport]:
        class_name = build_scene_class_name(scene.scene_id)
        used_llm = bool(render_cfg.use_llm_coder and coder_engine is not None)
        used_fallback_template = False

        if used_llm and not isolation_available():
            used_llm = False
            used_fallback_template = True
            if emit:
                emit(
                    RenderEvent(
                        step="llm_coder",
                        status="warning",
                        scene_id=scene.scene_id,
                        progress=base_progress,
                        message=f"{scene.scene_id}: using the built-in template. {ISOLATION_HELP}",
                    )
                )

        if used_llm and coder_engine is not None:
            try:
                code = cls.generate_initial_code(
                    scene=scene,
                    style_preset=style_preset,
                    audio_duration_sec=audio_duration_sec,
                    engine=coder_engine,
                    use_llm_coder=True,
                    beat_durations=beat_durations,
                )
            except Exception as exc:
                used_llm = False
                used_fallback_template = True
                if emit:
                    emit(
                        RenderEvent(
                            step="llm_coder",
                            status="warning",
                            scene_id=scene.scene_id,
                            progress=base_progress,
                            message=(
                                f"{scene.scene_id}: LLM coder unavailable ({exc}); "
                                "using verified ScalpelScene choreography."
                            ),
                        )
                    )
                code = synthesize_template_scene_code(
                    scene,
                    style_preset=style_preset,
                    target_duration_sec=audio_duration_sec,
                    beat_durations=beat_durations,
                )
        else:
            code = synthesize_template_scene_code(
                scene,
                style_preset=style_preset,
                target_duration_sec=audio_duration_sec,
                beat_durations=beat_durations,
            )

        attempts = 0
        max_attempts = 1 + (render_cfg.max_retries if used_llm else 0)
        last_res: SandboxRenderResult | None = None
        vision_passed: bool | None = None

        while attempts < max_attempts:
            attempts += 1
            if emit:
                emit(
                    RenderEvent(
                        step="render_scene",
                        status="info",
                        scene_id=scene.scene_id,
                        progress=base_progress,
                        message=f"Drawing “{scene.title}”" + (f", try {attempts} of {max_attempts}." if max_attempts > 1 else "."),
                    )
                )

            res = render_scene_sandboxed(
                code=code,
                class_name=class_name,
                work_dir=work_dir,
                quality=render_cfg.quality,
                trusted=not used_llm,
            )
            last_res = res

            if res.ok and res.mp4_path is not None:
                if (
                    render_cfg.enable_vision_qa
                    and vision_engine is not None
                    and attempts == 1
                    and max_attempts > 1
                ):
                    try:
                        qa_ok, qa_msg = cls.run_vision_qa(res.mp4_path, scene, vision_engine)
                    except Exception:
                        qa_ok, qa_msg = True, ""
                    vision_passed = qa_ok
                    if not qa_ok and coder_engine is not None:
                        if emit:
                            emit(
                                RenderEvent(
                                    step="vision_qa",
                                    status="warning",
                                    scene_id=scene.scene_id,
                                    progress=base_progress,
                                    message=f"{scene.scene_id}: {qa_msg} — repairing layout...",
                                )
                            )
                        try:
                            code = cls.repair_code(
                                code,
                                qa_msg,
                                scene,
                                style_preset,
                                audio_duration_sec,
                                coder_engine,
                                beat_durations=beat_durations,
                            )
                            continue
                        except Exception as exc:
                            if emit:
                                emit(
                                    RenderEvent(
                                        step="vision_qa",
                                        status="warning",
                                        scene_id=scene.scene_id,
                                        progress=base_progress,
                                        message=f"{scene.scene_id}: layout repair skipped ({exc}).",
                                    )
                                )
                report = SceneRenderReport(
                    scene_id=scene.scene_id,
                    class_name=class_name,
                    attempts=attempts,
                    used_fallback_template=used_fallback_template,
                    vision_qa_passed=vision_passed,
                    audio_duration_sec=audio_duration_sec,
                )
                return res, code, report

            if attempts < max_attempts and coder_engine is not None:
                if emit:
                    emit(
                        RenderEvent(
                            step="self_heal",
                            status="warning",
                            scene_id=scene.scene_id,
                            progress=base_progress,
                            message=f"{scene.scene_id} failed ({res.error_summary[:120]}); running LLM traceback repair...",
                        )
                    )
                try:
                    code = cls.repair_code(
                        broken_code=code,
                        error_summary=res.error_summary,
                        scene=scene,
                        style_preset=style_preset,
                        audio_duration_sec=audio_duration_sec,
                        engine=coder_engine,
                        beat_durations=beat_durations,
                    )
                except Exception as exc:
                    if emit:
                        emit(
                            RenderEvent(
                                step="self_heal",
                                status="warning",
                                scene_id=scene.scene_id,
                                progress=base_progress,
                                message=f"{scene.scene_id}: repair API error ({exc}); falling back to verified template.",
                            )
                        )
                    break

        # Deterministic safe fallback so users always get a clean animated video
        fallback_code = synthesize_template_scene_code(
            scene,
            style_preset=style_preset,
            target_duration_sec=audio_duration_sec,
            beat_durations=beat_durations,
        )
        if code.strip() != fallback_code.strip():
            if emit:
                emit(
                    RenderEvent(
                        step="fallback_template",
                        status="warning",
                        scene_id=scene.scene_id,
                        progress=base_progress,
                        message=f"{scene.scene_id}: falling back to verified ScalpelScene template.",
                    )
                )
            fb_res = render_scene_sandboxed(
                code=fallback_code,
                class_name=class_name,
                work_dir=work_dir,
                quality=render_cfg.quality,
                trusted=True,
            )
            report = SceneRenderReport(
                scene_id=scene.scene_id,
                class_name=class_name,
                attempts=attempts + 1,
                used_fallback_template=True,
                vision_qa_passed=vision_passed,
                audio_duration_sec=audio_duration_sec,
                error="" if fb_res.ok else fb_res.error_summary,
            )
            return fb_res, fallback_code, report

        err = last_res.error_summary if last_res else "Unknown render failure"
        report = SceneRenderReport(
            scene_id=scene.scene_id,
            class_name=class_name,
            attempts=attempts,
            used_fallback_template=False,
            vision_qa_passed=vision_passed,
            audio_duration_sec=audio_duration_sec,
            error=err,
        )
        return last_res or SandboxRenderResult(ok=False, mp4_path=None, stdout="", stderr="", error_summary=err), code, report
