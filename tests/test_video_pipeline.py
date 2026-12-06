from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from paper_scalpel.models import ExtractedEquation, ExtractedTable, ParsedPaper
from paper_scalpel.video.coder import ManimSceneCoder
from paper_scalpel.video.composer import VideoComposer
from paper_scalpel.video.director import StoryboardDirector
from paper_scalpel.video.narrator import NarrationEngine, probe_media_duration
from paper_scalpel.video.sandbox import SandboxRenderResult
from paper_scalpel.video.schema import RenderConfig, StoryboardScene


def _demo_paper() -> ParsedPaper:
    return ParsedPaper(
        title="FastFormer: Sub-Quadratic Routing",
        authors_or_header="A. Author",
        page_count=6,
        raw_markdown="raw",
        cleaned_markdown="clean",
        sections={
            "Abstract": "FastFormer cuts sequence complexity from quadratic to linear across long benchmarks.",
            "Methodology": "We compute linear kernel projections followed by normalized aggregation.",
            "Experiments & Benchmarks": "FastFormer reaches 81.2 on GLUE.",
        },
        tables=[
            ExtractedTable(
                table_id="Table-1",
                page_number=4,
                caption="Table 1: GLUE Scores",
                markdown="| Model | GLUE |\n| --- | --- |\n| Baseline | 78.1 |\n| FastFormer | 81.2 |",
                row_count=3,
                col_count=2,
            )
        ],
        equations=[
            ExtractedEquation(eq_id="Eq-1", label="1", latex=r"z = \phi(Q)K^T V", section="Methodology")
        ],
    )


def test_heuristic_and_llm_storyboard_generation() -> None:
    paper = _demo_paper()
    heuristic = StoryboardDirector.build_heuristic_storyboard(paper)
    assert len(heuristic.scenes) == 5
    assert heuristic.scenes[3].visual.chart_items[1].value == 81.2

    mock_engine = MagicMock()
    mock_engine.config.max_output_tokens = 2048
    mock_engine.complete_json.return_value = {
        "scenes": [
            {
                "scene_id": "scene_1",
                "beat_type": "hook",
                "title": "Linear Attention Intro",
                "narration": "FastFormer replaces quadratic attention with linear kernel projections.",
                "duration_sec": 10.0,
                "citations": ["Sec. 1"],
                "visual": {"bullet_points": ["O(N) complexity"], "equations": [r"z = \phi(Q)K^T V"]},
            }
        ]
    }
    sb = StoryboardDirector.generate_storyboard(paper, mock_engine)
    assert sb.paper_title == paper.title
    assert len(sb.scenes) == 1


def test_coder_self_healing_loop_repairs_broken_manim_code(tmp_path: Path) -> None:
    scene = StoryboardScene(
        scene_id="scene_1",
        beat_type="equation",
        title="Kernel Eq",
        narration="Here is the equation.",
        duration_sec=5.0,
        citations=["Eq. 1"],
    )
    fake_engine = MagicMock()
    fake_engine.complete_text.side_effect = [
        "```python\nfrom scalpel_kit import ScalpelScene\nclass ScalpelScene1(ScalpelScene):\n    def construct(self):\n        self.broken_call()\n```",
        "```python\nfrom scalpel_kit import ScalpelScene\nclass ScalpelScene1(ScalpelScene):\n    def construct(self):\n        self.add_header('Kernel Eq')\n        self.pad_to_duration(5.0)\n```",
    ]
    fake_mp4 = tmp_path / "ok.mp4"
    fake_mp4.write_bytes(b"mp4")

    with patch(
        "paper_scalpel.video.coder.render_scene_sandboxed",
        side_effect=[
            SandboxRenderResult(ok=False, mp4_path=None, stdout="", stderr="", error_summary="AttributeError: broken_call"),
            SandboxRenderResult(ok=True, mp4_path=fake_mp4, stdout="", stderr=""),
        ],
    ) as mock_render:
        res, final_code, report = ManimSceneCoder.render_scene_with_healing(
            scene=scene,
            style_preset="3b1b_dark",
            audio_duration_sec=5.0,
            work_dir=tmp_path,
            render_cfg=RenderConfig(tts_mode="silent", max_retries=2, use_llm_coder=True),
            coder_engine=fake_engine,
        )

    assert res.ok is True
    assert report.attempts == 2
    assert report.used_fallback_template is False
    assert "add_header" in final_code
    assert mock_render.call_count == 2


def test_coder_vision_qa_triggers_repair(tmp_path: Path) -> None:
    scene = StoryboardScene(
        scene_id="scene_1",
        beat_type="hook",
        title="Vision QA Test",
        narration="Check overlap.",
        duration_sec=5.0,
    )
    coder_engine = MagicMock()
    coder_engine.complete_text.side_effect = [
        "```python\nfrom scalpel_kit import ScalpelScene\nclass ScalpelScene1(ScalpelScene):\n    def construct(self): self.pad_to_duration(5.0)\n```",
        "```python\nfrom scalpel_kit import ScalpelScene\nclass ScalpelScene1(ScalpelScene):\n    def construct(self): self.add_header('Fixed'); self.pad_to_duration(5.0)\n```",
    ]
    vision_engine = MagicMock()
    vision_engine.complete_with_images.return_value = '{"has_defect": true, "issues": ["overlapping label"], "fix_instruction": "Adjust spacing"}'

    fake_mp4 = tmp_path / "clip.mp4"
    fake_mp4.write_bytes(b"mp4")

    with (
        patch(
            "paper_scalpel.video.coder.render_scene_sandboxed",
            return_value=SandboxRenderResult(ok=True, mp4_path=fake_mp4, stdout="", stderr=""),
        ),
        patch(
            "paper_scalpel.video.coder.extract_keyframes_base64",
            return_value=["data:image/png;base64,AA=="],
        ),
    ):
        res, final_code, report = ManimSceneCoder.render_scene_with_healing(
            scene=scene,
            style_preset="3b1b_dark",
            audio_duration_sec=5.0,
            work_dir=tmp_path,
            render_cfg=RenderConfig(tts_mode="silent", max_retries=2, enable_vision_qa=True),
            coder_engine=coder_engine,
            vision_engine=vision_engine,
        )

    assert res.ok is True
    assert report.attempts == 2
    assert report.vision_qa_passed is False
    assert "Fixed" in final_code


def test_silent_wav_srt_and_bundle_creation(tmp_path: Path) -> None:
    wav_path = tmp_path / "s1.wav"
    dur = NarrationEngine.synthesize_silent_wav(wav_path, 2.0)
    assert dur == 2.0
    assert wav_path.exists()
    probed = probe_media_duration(wav_path)
    assert 1.8 <= probed <= 2.3

    sb = StoryboardDirector.build_attention_demo_storyboard()
    srt_path = NarrationEngine.write_srt(sb.scenes, [5.0] * len(sb.scenes), tmp_path / "subs.srt")
    assert "00:00:00,000 --> 00:00:05,000" in srt_path.read_text(encoding="utf-8")

    bundle = VideoComposer.create_project_bundle(
        storyboard=sb,
        scene_codes={sc.scene_id: "# python" for sc in sb.scenes},
        srt_path=srt_path,
        out_zip=tmp_path / "bundle.zip",
    )
    assert bundle.exists()


def test_coder_falls_back_cleanly_when_llm_raises_404(tmp_path: Path) -> None:
    scene = StoryboardScene(
        scene_id="scene_1",
        beat_type="hook",
        title="Missing Model Fallback",
        narration="Fallback test.",
        duration_sec=5.0,
    )
    bad_engine = MagicMock()
    bad_engine.complete_text.side_effect = RuntimeError(
        "LLM API returned HTTP 404: model 'qwen2.5:7b-instruct' not found"
    )
    fake_mp4 = tmp_path / "ok.mp4"
    fake_mp4.write_bytes(b"mp4")
    events = []

    with patch(
        "paper_scalpel.video.coder.render_scene_sandboxed",
        return_value=SandboxRenderResult(ok=True, mp4_path=fake_mp4, stdout="", stderr=""),
    ):
        res, final_code, report = ManimSceneCoder.render_scene_with_healing(
            scene=scene,
            style_preset="3b1b_dark",
            audio_duration_sec=5.0,
            work_dir=tmp_path,
            render_cfg=RenderConfig(tts_mode="silent", max_retries=2, use_llm_coder=True),
            coder_engine=bad_engine,
            emit=events.append,
        )

    assert res.ok is True
    assert report.used_fallback_template is True
    assert "ScalpelScene" in final_code
    assert any(ev.status == "warning" and "404" in ev.message for ev in events)
