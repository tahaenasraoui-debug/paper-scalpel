from __future__ import annotations

import socket
from pathlib import Path

import pytest

from paper_scalpel.video import sandbox
from paper_scalpel.video.director import StoryboardDirector
from paper_scalpel.video.sandbox import (
    ISOLATION_HELP,
    build_sandbox_env,
    isolation_available,
    render_scene_sandboxed,
    validate_manim_ast,
)
from paper_scalpel.video.scene_kit import synthesize_template_scene_code
from paper_scalpel.video.schema import (
    ConceptSplitSpec,
    CurveSeries,
    EquationStep,
    FlowEdge,
    FlowNode,
    MatrixGridSpec,
    ScalingCurveSpec,
    SceneVisualSpec,
    SplitSide,
    StoryboardScene,
    VisualBeat,
)


def test_ast_sandbox_rejects_dangerous_constructs() -> None:
    malicious_samples = [
        "import os\nfrom scalpel_kit import ScalpelScene\nclass S(ScalpelScene):\n    def construct(self): os.system('id')",
        "import subprocess\nfrom manim import Scene\nclass S(Scene):\n    def construct(self): pass",
        "from scalpel_kit import ScalpelScene\nclass S(ScalpelScene):\n    def construct(self): open('/etc/passwd')",
        "from scalpel_kit import ScalpelScene\nclass S(ScalpelScene):\n    def construct(self): eval('1+1')",
        "from scalpel_kit import ScalpelScene\nclass S(ScalpelScene):\n    def construct(self): ().__class__.__bases__",
        "from scalpel_kit import ScalpelScene\nclass S(ScalpelScene):\n    def construct(self): __import__('os')",
        "from scalpel_kit import ScalpelScene\nclass S(ScalpelScene):\n    def construct(self): getattr(self, 'camera')",
        "from scalpel_kit import ScalpelScene\nclass S(ScalpelScene):\n    def construct(self):\n        f = open\n        f('/etc/passwd')",
        "from scalpel_kit import ScalpelScene\nclass S(ScalpelScene):\n    def construct(self): [eval][0]('1')",
        "x = 1 + 1",  # Missing Scene class
    ]

    for sample in malicious_samples:
        violations = validate_manim_ast(sample)
        assert len(violations) > 0, f"Expected AST rejection for:\n{sample}"


def test_ast_sandbox_accepts_all_demo_template_scenes() -> None:
    sb = StoryboardDirector.build_attention_demo_storyboard()
    for sc in sb.scenes:
        code = synthesize_template_scene_code(sc, sb.style_preset)
        violations = validate_manim_ast(code)
        assert violations == [], f"Unexpected violation on {sc.scene_id}: {violations}"


def test_sandbox_env_strips_parent_api_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-openai")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-secret")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret")

    env = build_sandbox_env(tmp_path)
    assert "OPENAI_API_KEY" not in env
    assert "ANTHROPIC_API_KEY" not in env
    assert "GEMINI_API_KEY" not in env
    assert "AWS_SECRET_ACCESS_KEY" not in env
    assert env["HOME"] == str(tmp_path)
    assert env["PYTHONPATH"] == str(tmp_path)


def test_render_scene_sandboxed_blocks_before_subprocess(tmp_path: Path) -> None:
    bad_code = "import os\nfrom scalpel_kit import ScalpelScene\nclass Bad(ScalpelScene):\n    def construct(self): pass"
    res = render_scene_sandboxed(bad_code, "Bad", tmp_path)
    assert res.ok is False
    assert res.violations and len(res.violations) > 0
    assert not (tmp_path / "Bad.py").exists()


def test_ast_sandbox_accepts_all_seven_visual_kinds() -> None:
    sample_scenes = [
        StoryboardScene(
            scene_id="scene_1",
            beat_type="hook",
            title="Split",
            narration="Left vs Right.",
            beats=[VisualBeat(narration="Left."), VisualBeat(narration="Right.")],
            visual=SceneVisualSpec(
                visual_kind="concept_split",
                concept_split=ConceptSplitSpec(
                    left=SplitSide(heading="Old", badge="Slow", items=["Serial"]),
                    right=SplitSide(heading="New", badge="Fast", items=["Parallel"]),
                    transform_label="Shift",
                ),
            ),
        ),
        StoryboardScene(
            scene_id="scene_2",
            beat_type="architecture",
            title="Flow",
            narration="Packets flow.",
            visual=SceneVisualSpec(
                visual_kind="dataflow_packets",
                flow_nodes=[FlowNode(id="a", label="In"), FlowNode(id="b", label="Out")],
                flow_edges=[FlowEdge(src="a", dst="b", label="go")],
            ),
        ),
        StoryboardScene(
            scene_id="scene_3",
            beat_type="equation",
            title="Eq",
            narration="Math steps.",
            visual=SceneVisualSpec(
                visual_kind="equation_walkthrough",
                equations=[r"y = Wx + b"],
                equation_steps=[EquationStep(symbol="W", meaning="Projection")],
            ),
        ),
        StoryboardScene(
            scene_id="scene_4",
            beat_type="ablation",
            title="Grid",
            narration="Tensor grid.",
            visual=SceneVisualSpec(
                visual_kind="matrix_grid",
                matrix_grid=MatrixGridSpec(title="Cache Grid", mode="quantize"),
            ),
        ),
        StoryboardScene(
            scene_id="scene_5",
            beat_type="ablation",
            title="Curve",
            narration="Scaling.",
            visual=SceneVisualSpec(
                visual_kind="scaling_curve",
                scaling_curve=ScalingCurveSpec(
                    title="Cost",
                    series=[CurveSeries(label="Quad", kind="quadratic"), CurveSeries(label="Lin", kind="linear", highlight=True)],
                ),
            ),
        ),
    ]
    for sc in sample_scenes:
        code = synthesize_template_scene_code(sc, "arxiv_obsidian", beat_durations=[4.0, 4.0])
        assert validate_manim_ast(code) == [], f"AST error on {sc.visual.visual_kind}"


needs_bwrap = pytest.mark.skipif(not isolation_available(), reason="bwrap is not usable here")

_SCENE = "from manim import *\nclass S(Scene):\n    def construct(self):\n        {body}\n"


def test_ai_code_never_runs_without_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sandbox, "isolation_available", lambda: False)
    monkeypatch.setattr(sandbox.subprocess, "run", lambda *a, **k: pytest.fail("code was run"))
    res = render_scene_sandboxed(_SCENE.format(body="self.wait(0.1)"), "S", tmp_path)
    assert res.ok is False
    assert res.error_summary == ISOLATION_HELP


def _render_escape_attempt(tmp_path: Path, body: str) -> str:
    """Runs code that gets past the AST check, so only the isolation can stop it."""
    pytest.importorskip("manim")
    code = _SCENE.format(body=body)
    assert validate_manim_ast(code) == []
    res = render_scene_sandboxed(code, "S", tmp_path / "work")
    return res.stdout + res.stderr


@needs_bwrap
def test_isolation_hides_files_and_the_home_folder(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("private")
    body = (
        "from manim.utils.file_ops import os; "
        f"raise ValueError('seen=' + str([os.path.exists(p) for p in ({str(secret)!r}, {str(Path.home() / '.bashrc')!r}, '/etc/passwd')]))"
    )
    assert "seen=[False, False, False]" in _render_escape_attempt(tmp_path, body).replace("\n", " ")


@needs_bwrap
def test_isolation_keeps_writes_off_the_real_disk(tmp_path: Path) -> None:
    outside = tmp_path / "planted.npy"
    _render_escape_attempt(tmp_path, f"np.save({str(outside)!r}, np.zeros(1))")
    assert not outside.exists()


@needs_bwrap
def test_isolation_has_no_network(tmp_path: Path) -> None:
    with socket.create_server(("127.0.0.1", 0)) as server:
        server.settimeout(0.2)
        url = f"http://127.0.0.1:{server.getsockname()[1]}/"
        body = f"from numpy.lib._datasource import DataSource; raise ValueError('reached=' + str(DataSource(None).exists({url!r})))"
        assert "reached=False" in _render_escape_attempt(tmp_path, body)
        with pytest.raises(TimeoutError):
            server.accept()


@needs_bwrap
def test_isolated_scene_with_latex_renders(tmp_path: Path) -> None:
    pytest.importorskip("manim")
    if sandbox.shutil.which("latex") is None:
        pytest.skip("LaTeX is not installed")
    res = render_scene_sandboxed(_SCENE.format(body="self.add(MathTex('x^2')); self.wait(0.1)"), "S", tmp_path)
    assert res.ok, res.error_summary
