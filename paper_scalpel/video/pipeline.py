"""
paper_scalpel/video/pipeline.py
End-to-end orchestrator: Storyboard -> Audio-first TTS -> Sandboxed Self-Healing Manim
-> FFmpeg Mastering -> Master MP4 + SRT + Editable Python Bundle.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path

from paper_scalpel.llm_engine import HybridLLMEngine
from paper_scalpel.video.coder import ManimSceneCoder
from paper_scalpel.video.composer import VideoComposer
from paper_scalpel.video.narrator import NarrationEngine, SceneAudioResult, probe_media_duration
from paper_scalpel.video.schema import (
    RenderConfig,
    RenderEvent,
    RenderResult,
    SceneRenderReport,
    VideoStoryboard,
)


class VideoPipeline:
    """Executes the complete paper-to-Manim video generation pipeline."""

    @classmethod
    def render_storyboard(
        cls,
        storyboard: VideoStoryboard,
        output_dir: Path,
        render_config: RenderConfig | None = None,
        coder_engine: HybridLLMEngine | None = None,
        vision_engine: HybridLLMEngine | None = None,
        on_event: Callable[[RenderEvent], None] | None = None,
        output_filename: str = "explainer.mp4",
    ) -> RenderResult:
        cfg = render_config or RenderConfig()
        output_dir.mkdir(parents=True, exist_ok=True)
        out_mp4 = output_dir / output_filename
        out_srt = output_dir / "subtitles.srt"
        out_zip = output_dir / "manim_project_bundle.zip"

        def _emit(ev: RenderEvent) -> None:
            if on_event is not None:
                on_event(ev)

        scenes = storyboard.scenes
        total_scenes = len(scenes)
        if total_scenes == 0:
            return RenderResult(ok=False, error="Storyboard contains zero scenes.")

        with tempfile.TemporaryDirectory(prefix="scalpel_render_") as tmp_str:
            work_dir = Path(tmp_str)
            audio_dir = work_dir / "audio"
            muxed_dir = work_dir / "muxed"
            muxed_dir.mkdir(parents=True, exist_ok=True)

            # Stage 1: Audio-first TTS narration + duration probing
            _emit(
                RenderEvent(
                    step="narration",
                    status="info",
                    progress=0.05,
                    message=f"Synthesizing narration tracks ({cfg.tts_mode} mode) for {total_scenes} scenes...",
                )
            )
            audio_results: list[SceneAudioResult] = []
            for idx, sc in enumerate(scenes, start=1):
                ares = NarrationEngine.generate_scene_audio(sc, audio_dir, cfg)
                if ares.warning:
                    _emit(
                        RenderEvent(
                            step="narration",
                            status="warning",
                            scene_id=sc.scene_id,
                            progress=0.05 + 0.10 * (idx / total_scenes),
                            message=f"{sc.scene_id}: {ares.warning}",
                        )
                    )
                audio_results.append(ares)

            durations = [a.duration_sec for a in audio_results]
            beat_durs_per_scene = [a.beat_durations for a in audio_results]
            beat_txts_per_scene = [a.beat_texts for a in audio_results]
            NarrationEngine.write_srt(
                scenes,
                durations,
                out_srt,
                beat_durations_per_scene=beat_durs_per_scene,
                beat_texts_per_scene=beat_txts_per_scene,
            )

            # Stage 2: Code generation + AST sandbox + ManimCE render + self-heal
            scene_codes: dict[str, str] = {}
            muxed_clips: list[Path] = []
            reports: list[SceneRenderReport] = []

            for idx, (sc, ares) in enumerate(zip(scenes, audio_results, strict=True), start=1):
                base_prog = 0.18 + 0.65 * ((idx - 1) / total_scenes)
                scene_work = work_dir / f"work_{sc.scene_id}"
                res, final_code, report = ManimSceneCoder.render_scene_with_healing(
                    scene=sc,
                    style_preset=storyboard.style_preset,
                    audio_duration_sec=ares.duration_sec,
                    work_dir=scene_work,
                    render_cfg=cfg,
                    coder_engine=coder_engine,
                    vision_engine=vision_engine,
                    emit=_emit,
                    base_progress=base_prog,
                    beat_durations=ares.beat_durations or None,
                )
                scene_codes[sc.scene_id] = final_code
                reports.append(report)

                if not res.ok or res.mp4_path is None:
                    err_msg = f"Scene {sc.scene_id} failed to render: {res.error_summary}"
                    _emit(
                        RenderEvent(
                            step="render_scene",
                            status="error",
                            scene_id=sc.scene_id,
                            progress=base_prog,
                            message=err_msg,
                            code=final_code,
                        )
                    )
                    return RenderResult(ok=False, error=err_msg, scene_reports=reports)

                muxed_path = muxed_dir / f"{idx:02d}_{sc.scene_id}.mp4"
                VideoComposer.mux_scene_with_audio(
                    video_path=res.mp4_path,
                    audio_path=ares.audio_path,
                    audio_duration_sec=ares.duration_sec,
                    out_path=muxed_path,
                    quality=cfg.quality,
                )
                muxed_clips.append(muxed_path)
                _emit(
                    RenderEvent(
                        step="scene_done",
                        status="success",
                        scene_id=sc.scene_id,
                        progress=0.18 + 0.65 * (idx / total_scenes),
                        message=f"Rendered & synced {sc.scene_id} ({ares.duration_sec:.1f}s).",
                        code=final_code,
                    )
                )

            # Stage 3: FFmpeg Mastering + Project ZIP Bundle
            _emit(
                RenderEvent(
                    step="compose",
                    status="info",
                    progress=0.90,
                    message="Concatenating scenes and packaging editable Manim Python bundle...",
                )
            )
            VideoComposer.concat_scenes(
                muxed_clips=muxed_clips,
                out_mp4=out_mp4,
                srt_path=out_srt,
                burn_subtitles=cfg.burn_subtitles,
            )
            VideoComposer.create_project_bundle(
                storyboard=storyboard,
                scene_codes=scene_codes,
                srt_path=out_srt,
                out_zip=out_zip,
            )
            total_dur = probe_media_duration(out_mp4)
            _emit(
                RenderEvent(
                    step="complete",
                    status="success",
                    progress=1.0,
                    message=f"Master video ready ({total_dur:.1f}s): {out_mp4.name}",
                )
            )

            return RenderResult(
                ok=True,
                mp4_path=str(out_mp4),
                srt_path=str(out_srt),
                bundle_path=str(out_zip),
                total_duration_sec=total_dur,
                scene_reports=reports,
            )
