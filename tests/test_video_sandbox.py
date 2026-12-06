from __future__ import annotations

from pathlib import Path

import pytest

from paper_scalpel.video.director import StoryboardDirector
from paper_scalpel.video.sandbox import (
    build_sandbox_env,
    render_scene_sandboxed,
    validate_manim_ast,
)
from paper_scalpel.video.scene_kit import synthesize_template_scene_code


def test_ast_sandbox_rejects_dangerous_constructs() -> None:
    malicious_samples = [
        "import os\nfrom scalpel_kit import ScalpelScene\nclass S(ScalpelScene):\n    def construct(self): os.system('id')",
        "import subprocess\nfrom manim import Scene\nclass S(Scene):\n    def construct(self): pass",
        "from scalpel_kit import ScalpelScene\nclass S(ScalpelScene):\n    def construct(self): open('/etc/passwd')",
        "from scalpel_kit import ScalpelScene\nclass S(ScalpelScene):\n    def construct(self): eval('1+1')",
        "from scalpel_kit import ScalpelScene\nclass S(ScalpelScene):\n    def construct(self): ().__class__.__bases__",
        "from scalpel_kit import ScalpelScene\nclass S(ScalpelScene):\n    def construct(self): __import__('os')",
        "from scalpel_kit import ScalpelScene\nclass S(ScalpelScene):\n    def construct(self): getattr(self, 'camera')",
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
