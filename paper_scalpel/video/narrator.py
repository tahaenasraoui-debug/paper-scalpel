"""
paper_scalpel/video/narrator.py
Audio-first TTS engine generating per-scene narration clips, measuring exact
durations via ffprobe, and assembling synchronized SRT subtitles.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from paper_scalpel.video.schema import RenderConfig, StoryboardScene, TTSMode

logger = logging.getLogger(__name__)

EDGE_TIMEOUT_SEC = 20.0

_FRONTMATTER_CMDS: dict[str, int] = {
    "title": 1,
    "author": 1,
    "affiliation": 1,
    "institution": 1,
    "department": 1,
    "streetaddress": 1,
    "city": 1,
    "state": 1,
    "country": 1,
    "postcode": 1,
    "email": 1,
    "orcid": 1,
    "thanks": 1,
    "date": 1,
    "renewcommand": 2,
    "newcommand": 2,
    "providecommand": 2,
    "ccsdesc": 1,
    "keywords": 1,
    "acmConference": 3,
    "acmBooktitle": 1,
    "acmDOI": 1,
    "acmISBN": 1,
    "acmPrice": 1,
    "setcopyright": 1,
    "copyrightyear": 1,
    "acmYear": 1,
    "received": 1,
    "shortauthors": 1,
    "label": 1,
    "cite": 1,
    "citep": 1,
    "citet": 1,
    "citealp": 1,
    "citealt": 1,
    "ref": 1,
    "eqref": 1,
    "autoref": 1,
    "Cref": 1,
    "cref": 1,
    "maketitle": 0,
    "noindent": 0,
    "centering": 0,
}

_GREEK_SPOKEN: dict[str, str] = {
    "alpha": "alpha",
    "beta": "beta",
    "gamma": "gamma",
    "delta": "delta",
    "epsilon": "epsilon",
    "varepsilon": "epsilon",
    "zeta": "zeta",
    "eta": "eta",
    "theta": "theta",
    "lambda": "lambda",
    "mu": "mu",
    "nu": "nu",
    "pi": "pi",
    "rho": "rho",
    "sigma": "sigma",
    "tau": "tau",
    "phi": "phi",
    "varphi": "phi",
    "psi": "psi",
    "omega": "omega",
    "Delta": "delta",
    "Gamma": "gamma",
    "Theta": "theta",
    "Lambda": "lambda",
    "Sigma": "sigma",
    "Phi": "phi",
    "Omega": "omega",
    "ell": "l",
}


def _scan_balanced_braces(text: str, open_idx: int) -> int:
    n = len(text)
    if open_idx >= n or text[open_idx] != "{":
        return -1
    depth = 0
    i = open_idx
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return -1


def _strip_frontmatter_cmds(text: str) -> str:
    cmd_names = "|".join(sorted(_FRONTMATTER_CMDS.keys(), key=len, reverse=True))
    pattern = re.compile(rf"\\({cmd_names})\*?(?![a-zA-Z])")
    out: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        m = pattern.search(text, pos)
        if not m:
            out.append(text[pos:])
            break
        out.append(text[pos : m.start()])
        arg_count = _FRONTMATTER_CMDS.get(m.group(1), 1)
        cursor = m.end()
        for _ in range(2):
            while cursor < n and text[cursor] in " \t":
                cursor += 1
            if cursor < n and text[cursor] == "[":
                end_b = text.find("]", cursor + 1)
                if end_b != -1 and end_b - cursor < 160:
                    cursor = end_b + 1
                else:
                    break
            else:
                break
        consumed = 0
        while consumed < arg_count:
            scan = cursor
            while scan < n and text[scan] in " \t\n\r":
                scan += 1
            if scan < n and text[scan] == "{":
                end_br = _scan_balanced_braces(text, scan)
                if end_br != -1:
                    cursor = end_br
                    consumed += 1
                    continue
            break
        pos = cursor
    return "".join(out)


def sanitize_for_tts(text: str) -> str:
    """
    Converts raw academic prose / partial LaTeX / Markdown into crisp, natural
    spoken English with ZERO backslashes, braces, markdown symbols, or citation keys.
    """
    if not text:
        return ""

    out = str(text)
    # Strip any cached LaTeX preamble / environment markup
    out = re.sub(r"\\begin\{(?:CCSXML|teaserfigure|figure\*?|table\*?)\}[\s\S]*?\\end\{(?:CCSXML|teaserfigure|figure\*?|table\*?)\}", " ", out)
    out = re.sub(r"\\(?:begin|end)\{[^{}]*\}(?:\[[^\]]*\])?", " ", out)
    out = _strip_frontmatter_cmds(out)

    # Remove markdown headings, fences, links, raw URLs/emails
    out = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", out)
    out = re.sub(r"```[\s\S]*?```", " ", out)
    out = re.sub(r"`([^`]*)`", r"\1", out)
    out = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", out)
    out = re.sub(r"https?://\S+", "", out)
    out = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", "", out)

    # Remove leaked bracket citation keys & labels such as [sec:m-bias], [qwen25_2024], [1, 2], [Eq. (1)]
    out = re.sub(
        r"\[(?:(?:sec|fig|tbl|tab|eq|alg|app|subsec):[^\]]*|(?:Eq|Sec|Fig|Table)\.\s*[^\]]*|[A-Za-z0-9_,-]*_[A-Za-z0-9_,-]*|[\d,\s\-]+)\]",
        "",
        out,
        flags=re.IGNORECASE,
    )

    # Convert common math expressions into natural speech BEFORE stripping braces/commands
    out = re.sub(r"O\(\s*[nN]\s*\^\s*\{?2\}?\s*\)", "order N squared", out)
    out = re.sub(r"O\(\s*[nN]\s*\\?log\s*[nN]\s*\)", "order N log N", out)
    out = re.sub(r"O\(\s*[nN]\s*\)", "order N", out)
    out = re.sub(r"O\(\s*1\s*\)", "constant time", out)
    out = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"square root of \1", out)
    out = re.sub(r"\bsqrt\(\s*([^)]+)\s*\)", r"square root of \1", out)
    out = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"\1 over \2", out)
    out = re.sub(r"\\mathbb\{R\}(?:\s*\^\s*\{?([^{}\s$]+)\}?)?", "real space", out)
    out = re.sub(r"\\mathbb\{([A-Za-z]+)\}", r"\1", out)

    # Replace LaTeX operators and Greek symbols
    for cmd, spoken in _GREEK_SPOKEN.items():
        out = re.sub(rf"\\{cmd}(?![a-zA-Z])", f" {spoken} ", out)

    op_map = {
        "in": " in ",
        "notin": " not in ",
        "approx": " approximately ",
        "le": " less than or equal to ",
        "leq": " less than or equal to ",
        "ge": " greater than or equal to ",
        "geq": " greater than or equal to ",
        "neq": " not equal to ",
        "times": " times ",
        "cdot": " dot ",
        "rightarrow": " to ",
        "to": " to ",
        "infty": " infinity ",
        "sum": " sum ",
        "argmin": " arg min ",
        "argmax": " arg max ",
    }
    for cmd, spoken in op_map.items():
        out = re.sub(rf"\\{re.escape(cmd)}(?![a-zA-Z])", spoken, out)

    out = out.replace(r"\%", "%").replace(r"\&", " and ").replace(r"\$", "$").replace(r"\#", " ")
    out = out.replace(">=", " greater than or equal to ").replace("<=", " less than or equal to ")
    out = out.replace("->", " to ").replace("=>", " implies ")

    # Unwrap simple one-argument TeX commands (\mathbf{W}, \tilde{x}, \text{softmax})
    for _ in range(4):
        updated = re.sub(r"\\[a-zA-Z]+\*?\s*\{([^{}]*)\}", r"\1", out)
        if updated == out:
            break
        out = updated

    # Remove any lingering backslash commands and escaped delimiters
    out = re.sub(r"\\[a-zA-Z]+\*?", " ", out)
    out = out.replace(r"\{", " ").replace(r"\}", " ").replace(r"\_", " ")
    out = re.sub(r"[\\{}$^~#*`]", " ", out)

    # Convert subscript identifiers like d_k or W_k -> "d k", "W k"
    for _ in range(2):
        out = re.sub(r"\b([A-Za-z0-9]+)_([A-Za-z0-9]+)\b", r"\1 \2", out)

    # Strip leftover leading/trailing markdown bullets or double spaces
    out = re.sub(r"(?m)^\s*[-•]\s+", "", out)
    out = re.sub(r"\(\s*\)", "", out)
    out = re.sub(r"\s+([,.;:!?])", r"\1", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def trim_to_sentence_budget(text: str, max_words: int = 55) -> str:
    """Trims text strictly at complete sentence boundaries — never cutting mid-word."""
    clean = sanitize_for_tts(text)
    if not clean:
        return ""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]
    if not sentences:
        return clean
    chosen: list[str] = []
    word_count = 0
    for sent in sentences:
        sw = len(sent.split())
        if chosen and word_count + sw > max_words:
            break
        chosen.append(sent)
        word_count += sw
        if word_count >= max_words:
            break
    result = " ".join(chosen).strip()
    if result and result[-1] not in ".!?":
        result += "."
    return result


@dataclass
class SceneAudioResult:
    scene_id: str
    audio_path: Path
    duration_sec: float
    effective_mode: TTSMode
    warning: str = ""
    beat_durations: list[float] = field(default_factory=list)
    beat_texts: list[str] = field(default_factory=list)
    spoken_text: str = ""


def _run_coro_sync(coro) -> None:
    """Runs an async coroutine safely whether or not an event loop is already active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(coro)
        return

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(lambda: asyncio.run(coro)).result()


def probe_media_duration(path: Path) -> float:
    """Returns exact audio/video duration in seconds using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=20)
    data = json.loads(res.stdout or "{}")
    dur = float(data.get("format", {}).get("duration", 0.0) or 0.0)
    return max(0.5, dur)


def format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hrs, rem = divmod(ms_total, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


class NarrationEngine:
    """Generates scene audio clips before rendering so animation timing matches speech."""

    @staticmethod
    def estimate_speech_seconds(text: str, floor_sec: float = 4.5) -> float:
        words = len((text or "").split())
        return max(floor_sec, round(words / 2.35, 2))

    @classmethod
    def synthesize_silent_wav(cls, out_path: Path, duration_sec: float) -> float:
        dur = max(1.0, float(duration_sec))
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=mono",
            "-t",
            f"{dur:.3f}",
            "-c:a",
            "pcm_s16le",
            str(out_path),
        ]
        subprocess.run(cmd, capture_output=True, check=True, timeout=30)
        return dur

    @classmethod
    def _synthesize_edge_tts(cls, text: str, voice: str, out_mp3: Path) -> None:
        import edge_tts

        async def _save() -> None:
            comm = edge_tts.Communicate(text=text, voice=voice or "en-US-AndrewNeural")
            await asyncio.wait_for(comm.save(str(out_mp3)), EDGE_TIMEOUT_SEC)

        # The free service drops or stalls a request now and then, and the next one usually works.
        try:
            _run_coro_sync(_save())
        except Exception as exc:
            logger.info("Edge voice failed once, trying again: %r", exc)
            _run_coro_sync(_save())

    @classmethod
    def _synthesize_openai_tts(
        cls,
        text: str,
        out_mp3: Path,
        config: RenderConfig,
    ) -> None:
        base_url = config.tts_base_url.rstrip("/")
        if not config.tts_api_key.strip():
            raise ValueError("BYO OpenAI TTS requires a non-empty TTS API key.")

        payload = {
            "model": config.tts_model or "tts-1",
            "input": text,
            "voice": config.tts_voice or "alloy",
            "response_format": "mp3",
        }
        headers = {
            "Authorization": f"Bearer {config.tts_api_key.strip()}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=httpx.Timeout(60.0, connect=10.0)) as client:
            resp = client.post(f"{base_url}/audio/speech", json=payload, headers=headers)
            resp.raise_for_status()
            out_mp3.write_bytes(resp.content)

    @classmethod
    def _synthesize_single_clip(
        cls,
        text: str,
        stem_path: Path,
        config: RenderConfig,
        floor_sec: float = 3.0,
    ) -> tuple[Path, float, TTSMode, str]:
        mp3_path = stem_path.with_suffix(".mp3")
        wav_path = stem_path.with_suffix(".wav")
        clean_text = sanitize_for_tts(text) or "Next visual step."

        if config.tts_mode == "edge":
            try:
                cls._synthesize_edge_tts(clean_text, config.tts_voice, mp3_path)
                if mp3_path.exists() and mp3_path.stat().st_size > 256:
                    dur = probe_media_duration(mp3_path)
                    return mp3_path, dur, "edge", ""
            except Exception as exc:
                logger.warning("Voice failed (%s): %r", config.tts_mode, exc)
                est = cls.estimate_speech_seconds(clean_text, floor_sec=floor_sec)
                dur = cls.synthesize_silent_wav(wav_path, est)
                return (
                    wav_path,
                    dur,
                    "silent",
                    "The free Edge voice could not be reached, so this scene is silent.",
                )

        if config.tts_mode == "openai":
            try:
                cls._synthesize_openai_tts(clean_text, mp3_path, config)
                if mp3_path.exists() and mp3_path.stat().st_size > 256:
                    dur = probe_media_duration(mp3_path)
                    return mp3_path, dur, "openai", ""
            except Exception as exc:
                logger.warning("Voice failed (%s): %r", config.tts_mode, exc)
                est = cls.estimate_speech_seconds(clean_text, floor_sec=floor_sec)
                dur = cls.synthesize_silent_wav(wav_path, est)
                return (
                    wav_path,
                    dur,
                    "silent",
                    "The cloud voice failed, so this scene is silent. Check the voice settings.",
                )

        est = max(float(floor_sec), cls.estimate_speech_seconds(clean_text, floor_sec=3.0))
        dur = cls.synthesize_silent_wav(wav_path, est)
        return wav_path, dur, "silent", ""

    @staticmethod
    def _concat_audio_clips(clips: list[Path], out_wav: Path) -> Path:
        if len(clips) == 1:
            return clips[0]
        cmd: list[str] = ["ffmpeg", "-y"]
        filter_chains: list[str] = []
        concat_inputs: list[str] = []
        for idx, clip in enumerate(clips):
            cmd.extend(["-i", str(clip)])
            filter_chains.append(
                f"[{idx}:a]aresample=44100,aformat=channel_layouts=mono[a{idx}]"
            )
            concat_inputs.append(f"[a{idx}]")
        filter_complex = (
            ";".join(filter_chains)
            + ";"
            + "".join(concat_inputs)
            + f"concat=n={len(clips)}:v=0:a=1[outa]"
        )
        cmd.extend(
            [
                "-filter_complex",
                filter_complex,
                "-map",
                "[outa]",
                "-ar",
                "44100",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(out_wav),
            ]
        )
        subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=60)
        return out_wav

    @classmethod
    def generate_scene_audio(
        cls,
        scene: StoryboardScene,
        out_dir: Path,
        config: RenderConfig,
    ) -> SceneAudioResult:
        out_dir.mkdir(parents=True, exist_ok=True)
        raw_beats = [sanitize_for_tts(b.narration) for b in scene.beats]
        beat_texts = [t for t in raw_beats if t]

        if not beat_texts:
            clean_narration = sanitize_for_tts(scene.narration) or sanitize_for_tts(scene.title)
            stem = out_dir / scene.scene_id
            clip_path, dur, mode, warn = cls._synthesize_single_clip(
                clean_narration,
                stem,
                config,
                floor_sec=max(4.0, float(scene.duration_sec)),
            )
            return SceneAudioResult(
                scene_id=scene.scene_id,
                audio_path=clip_path,
                duration_sec=dur,
                effective_mode=mode,
                warning=warn,
                beat_durations=[dur],
                beat_texts=[clean_narration],
                spoken_text=clean_narration,
            )

        per_beat_floor = max(2.2, float(scene.duration_sec) / max(1, len(beat_texts)))
        beat_clips: list[Path] = []
        beat_durations: list[float] = []
        modes: list[TTSMode] = []
        warnings: list[str] = []

        for idx, b_txt in enumerate(beat_texts, start=1):
            stem = out_dir / f"{scene.scene_id}_b{idx}"
            clip_path, b_dur, b_mode, b_warn = cls._synthesize_single_clip(
                b_txt,
                stem,
                config,
                floor_sec=per_beat_floor if config.tts_mode == "silent" else 1.5,
            )
            beat_clips.append(clip_path)
            beat_durations.append(b_dur)
            modes.append(b_mode)
            if b_warn and b_warn not in warnings:
                warnings.append(b_warn)

        concat_wav = out_dir / f"{scene.scene_id}.wav"
        final_clip = cls._concat_audio_clips(beat_clips, concat_wav)
        total_dur = probe_media_duration(final_clip)

        # Normalize beat_durations proportionally so sum(beat_durations) matches final_clip exact length
        raw_sum = sum(beat_durations) or 1.0
        beat_durations = [max(0.4, round(d * (total_dur / raw_sum), 3)) for d in beat_durations]
        effective_mode: TTSMode = (
            config.tts_mode
            if all(m == config.tts_mode for m in modes)
            else ("silent" if all(m == "silent" for m in modes) else modes[0])
        )
        return SceneAudioResult(
            scene_id=scene.scene_id,
            audio_path=final_clip,
            duration_sec=total_dur,
            effective_mode=effective_mode,
            warning="; ".join(warnings),
            beat_durations=beat_durations,
            beat_texts=beat_texts,
            spoken_text=" ".join(beat_texts),
        )

    @staticmethod
    def write_srt(
        scenes: list[StoryboardScene],
        durations: list[float],
        out_srt: Path,
        beat_durations_per_scene: list[list[float]] | None = None,
        beat_texts_per_scene: list[list[str]] | None = None,
    ) -> Path:
        entries: list[str] = []
        cursor = 0.0
        srt_idx = 1

        for scene_idx, (sc, dur) in enumerate(zip(scenes, durations, strict=True)):
            b_durs = (
                beat_durations_per_scene[scene_idx]
                if beat_durations_per_scene and scene_idx < len(beat_durations_per_scene)
                else None
            )
            b_txts = (
                beat_texts_per_scene[scene_idx]
                if beat_texts_per_scene and scene_idx < len(beat_texts_per_scene)
                else None
            )

            if b_durs and b_txts and len(b_durs) == len(b_txts):
                for b_dur, b_txt in zip(b_durs, b_txts, strict=True):
                    clean_line = sanitize_for_tts(b_txt) or sc.title
                    start_ts = format_srt_timestamp(cursor)
                    end_ts = format_srt_timestamp(cursor + b_dur)
                    entries.append(f"{srt_idx}\n{start_ts} --> {end_ts}\n{clean_line}\n")
                    cursor += b_dur
                    srt_idx += 1
            else:
                clean_line = sanitize_for_tts(sc.narration) or sc.title
                start_ts = format_srt_timestamp(cursor)
                end_ts = format_srt_timestamp(cursor + dur)
                entries.append(f"{srt_idx}\n{start_ts} --> {end_ts}\n{clean_line}\n")
                cursor += dur
                srt_idx += 1

        out_srt.write_text("\n".join(entries), encoding="utf-8")
        return out_srt
