"""
paper_scalpel/video/sandbox.py
Runs ManimCE scenes in an isolated subprocess.

The security boundary is bubblewrap (`bwrap`): no network, no home folder, and only the
scene's own work folder is writable. AI-written code never runs without it. The AST check
is a fast first filter that gives the model useful errors; it is not a boundary by itself.
"""

from __future__ import annotations

import ast
import functools
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from paper_scalpel.video.scene_kit import SCALPEL_KIT_SOURCE
from paper_scalpel.video.schema import VideoQuality

ALLOWED_IMPORTS: frozenset[str] = frozenset({"manim", "math", "numpy", "scalpel_kit", "__future__"})

FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "__build_class__",
    }
)

FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {
        "__builtins__",
        "__import__",
        "__loader__",
        "__spec__",
        "__subclasses__",
        "__globals__",
        "__class__",
        "__bases__",
        "__mro__",
        "__dict__",
    }
)

_QUALITY_FLAG: dict[VideoQuality, str] = {
    "low": "-ql",
    "medium": "-qm",
    "high": "-qh",
}


@dataclass
class SandboxRenderResult:
    ok: bool
    mp4_path: Path | None
    stdout: str
    stderr: str
    error_summary: str = ""
    violations: list[str] | None = None


def validate_manim_ast(code: str) -> list[str]:
    """
    Validates generated Manim Python source via AST inspection.
    Returns a list of security/syntax violations (empty list means safe).
    """
    if not code or not code.strip():
        return ["Generated scene code is empty."]

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError at line {exc.lineno}: {exc.msg}"]

    violations: list[str] = []
    has_scene_class = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg not in ALLOWED_IMPORTS:
                    violations.append(
                        f"Forbidden import '{alias.name}' (allowed: manim, math, numpy, scalpel_kit)."
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                violations.append("Relative imports are forbidden in generated Manim scenes.")
            mod_name = node.module or ""
            root_pkg = mod_name.split(".")[0]
            if root_pkg not in ALLOWED_IMPORTS:
                violations.append(
                    f"Forbidden import from '{mod_name}' (allowed: manim, math, numpy, scalpel_kit)."
                )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                violations.append(f"Forbidden builtin call '{node.func.id}()'.")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_CALLS:
                violations.append(f"Forbidden method call '.{node.func.attr}()'.")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                violations.append(f"Forbidden dunder attribute access '.{node.attr}'.")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_CALLS:
                violations.append(f"Forbidden builtin '{node.id}'.")
            elif node.id in FORBIDDEN_NAMES or (
                node.id.startswith("__") and node.id.endswith("__")
            ):
                violations.append(f"Forbidden dunder identifier '{node.id}'.")
        elif isinstance(node, ast.ClassDef):
            for base in node.bases:
                if isinstance(base, ast.Name) and base.id in ("Scene", "ScalpelScene", "MovingCameraScene", "ThreeDScene"):
                    has_scene_class = True

    if not has_scene_class:
        violations.append("Scene file must define a class inheriting from ScalpelScene or Scene.")

    return violations


def extract_clean_traceback(stderr: str, stdout: str = "") -> str:
    """
    Strips ANSI color codes and Manim/Rich box-drawing borders to surface the actual
    Python / LaTeX exception line and offending scene frame for self-healing repair.
    """
    combined = "\n".join(part for part in (stderr, stdout) if part and part.strip())
    if not combined:
        return ""

    no_ansi = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", combined)
    cleaned_lines: list[str] = []
    for raw_ln in no_ansi.splitlines():
        trimmed = raw_ln.strip()
        if not trimmed or any(ch in trimmed for ch in ("╭", "╮", "╰", "╯")):
            continue
        if re.fullmatch(r"[─┬┴┼═╔╗╚╝║\s]+", trimmed):
            continue
        # Remove outer and column-divider Rich box bars cleanly
        stripped = trimmed.strip("│║ ").replace("│", " ").replace("║", " ")
        stripped = re.sub(r"\s{2,}", " ", stripped).strip()
        if stripped:
            cleaned_lines.append(stripped)

    if not cleaned_lines:
        return no_ansi.strip()[-600:]

    exc_pattern = re.compile(
        r"^(?:[A-Za-z_]*?(?:Error|Exception|Warning)|! LaTeX Error|SyntaxError|ValueError|"
        r"NameError|TypeError|AttributeError|IndexError|KeyError|ZeroDivisionError|"
        r"RuntimeError|ImportError)\b"
    )
    exc_indices = [i for i, ln in enumerate(cleaned_lines) if exc_pattern.search(ln)]
    if exc_indices:
        last_exc = exc_indices[-1]
        start = max(0, last_exc - 10)
        end = min(len(cleaned_lines), last_exc + 3)
        selected = cleaned_lines[start:end]
        # Pin any offending ScalpelScene line if it appeared slightly earlier
        scene_frames = [
            ln for ln in cleaned_lines[:start] if "Scalpel" in ln or ".py:" in ln
        ][-2:]
        return "\n".join([*scene_frames, *selected])

    return "\n".join(cleaned_lines[-18:])


def build_sandbox_env(work_dir: Path) -> dict[str, str]:
    """
    Constructs a strictly stripped environment dictionary for the Manim subprocess.
    Guaranteed never to leak LLM/cloud API keys or user home directory secrets.
    """
    mpl_dir = work_dir / ".mplconfig"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    return {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": str(work_dir),
        "TMPDIR": str(work_dir),
        "PYTHONPATH": str(work_dir),
        "MPLCONFIGDIR": str(mpl_dir),
        "MANIM_DISABLE_CACHING": "1",
        "LC_ALL": "C.UTF-8",
        "LANG": "C.UTF-8",
        # Equations come from papers and models: stop LaTeX reading outside the work folder.
        "openin_any": "p",
        "openout_any": "p",
        "shell_escape": "f",
    }


ISOLATION_HELP = (
    "AI-written scenes need bubblewrap (bwrap) isolation, which is not available here. "
    "On Linux, install the 'bubblewrap' package."
)


@functools.lru_cache(maxsize=1)
def isolation_available() -> bool:
    """True when bwrap is installed and this system lets it create a sandbox."""
    bwrap = shutil.which("bwrap")
    if not sys.platform.startswith("linux") or bwrap is None:
        return False
    try:
        probe = subprocess.run(
            [bwrap, "--unshare-all", "--die-with-parent", "--ro-bind", "/", "/", "true"],
            capture_output=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return probe.returncode == 0


def _python_paths() -> list[str]:
    """Folders the current interpreter needs, including each symlink a virtualenv goes through."""
    paths = {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix}
    exe = Path(sys.executable)
    while exe.is_symlink():
        exe = exe.parent / os.readlink(exe)
        paths.add(str(exe.parent))
    return sorted(p for p in paths if p != "/" and not p.startswith("/usr/") and p != "/usr")


def build_isolated_command(cmd: list[str], work_dir: Path, env: dict[str, str]) -> list[str]:
    """Wraps `cmd` so it sees only system files, Python and `work_dir`, with no network."""
    wrapped = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv"]
    wrapped += ["--ro-bind", "/usr", "/usr"]
    for name in ("/bin", "/sbin", "/lib", "/lib64"):
        path = Path(name)
        if path.is_symlink():
            wrapped += ["--symlink", os.readlink(path), name]
        elif path.exists():
            wrapped += ["--ro-bind", name, name]
    for name in ("/etc/fonts", "/etc/texmf", "/var/lib/texmf", "/etc/alternatives", "/etc/ld.so.cache"):
        wrapped += ["--ro-bind-try", name, name]
    wrapped += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    for name in _python_paths():
        wrapped += ["--ro-bind", name, name]
    wrapped += ["--bind", str(work_dir), str(work_dir), "--chdir", str(work_dir)]
    for key, value in env.items():
        wrapped += ["--setenv", key, value]
    return [*wrapped, "--", *cmd]


def _apply_posix_rlimits(cpu_seconds: int) -> None:
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 5))
    except Exception:
        pass


def render_scene_sandboxed(
    code: str,
    class_name: str,
    work_dir: Path,
    quality: VideoQuality = "low",
    timeout_sec: int = 120,
    trusted: bool = False,
) -> SandboxRenderResult:
    """
    Renders one scene. Pass `trusted=True` only for code from our own templates: those may
    run without bwrap where it is missing. Everything else is refused there.
    """
    isolated = isolation_available()
    if not isolated and not trusted:
        return SandboxRenderResult(
            ok=False, mp4_path=None, stdout="", stderr="", error_summary=ISOLATION_HELP
        )

    violations = validate_manim_ast(code)
    if violations:
        return SandboxRenderResult(
            ok=False,
            mp4_path=None,
            stdout="",
            stderr="",
            error_summary="; ".join(violations),
            violations=violations,
        )

    work_dir = work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    kit_file = work_dir / "scalpel_kit.py"
    kit_file.write_text(SCALPEL_KIT_SOURCE, encoding="utf-8")

    scene_file = work_dir / f"{class_name}.py"
    scene_file.write_text(code, encoding="utf-8")
    media_dir = work_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    q_flag = _QUALITY_FLAG.get(quality, "-ql")
    cmd = [
        sys.executable,
        "-m",
        "manim",
        "render",
        q_flag,
        "--media_dir",
        str(media_dir),
        "--disable_caching",
        "--progress_bar",
        "none",
        str(scene_file),
        class_name,
    ]

    safe_env = build_sandbox_env(work_dir)
    if isolated:
        cmd = build_isolated_command(cmd, work_dir, safe_env)

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(work_dir),
            env=safe_env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            preexec_fn=(lambda: _apply_posix_rlimits(timeout_sec)) if os.name == "posix" else None,
        )
    except subprocess.TimeoutExpired as exc:
        return SandboxRenderResult(
            ok=False,
            mp4_path=None,
            stdout=str(exc.stdout or ""),
            stderr=str(exc.stderr or ""),
            error_summary=f"Manim render timed out after {timeout_sec}s.",
        )

    if proc.returncode != 0:
        err_tail = extract_clean_traceback(proc.stderr or "", proc.stdout or "")
        return SandboxRenderResult(
            ok=False,
            mp4_path=None,
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
            error_summary=err_tail or f"Manim exited with code {proc.returncode}.",
        )

    mp4_candidates = sorted(
        media_dir.rglob(f"{class_name}.mp4"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not mp4_candidates:
        mp4_candidates = [
            p
            for p in sorted(media_dir.rglob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
            if "partial_movie_files" not in p.parts
        ]

    if not mp4_candidates:
        return SandboxRenderResult(
            ok=False,
            mp4_path=None,
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
            error_summary="Manim succeeded but produced no MP4 file.",
        )

    return SandboxRenderResult(
        ok=True,
        mp4_path=mp4_candidates[0],
        stdout=proc.stdout or "",
        stderr=proc.stderr or "",
    )
