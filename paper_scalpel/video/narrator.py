"""
paper_scalpel/video/narrator.py
Audio-first TTS engine generating per-scene narration clips, measuring exact
durations via ffprobe, and assembling synchronized SRT subtitles.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import httpx

from paper_scalpel.video.schema import RenderConfig, StoryboardScene, TTSMode


@dataclass
class SceneAudioResult:
    scene_id: str
    audio_path: Path
    duration_sec: float
    effective_mode: TTSMode
    warning: str = ""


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
            await comm.save(str(out_mp3))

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
    def generate_scene_audio(
        cls,
        scene: StoryboardScene,
        out_dir: Path,
        config: RenderConfig,
    ) -> SceneAudioResult:
        out_dir.mkdir(parents=True, exist_ok=True)
        text = scene.narration.strip()
        mp3_path = out_dir / f"{scene.scene_id}.mp3"
        wav_path = out_dir / f"{scene.scene_id}.wav"

        if config.tts_mode == "edge":
            try:
                cls._synthesize_edge_tts(text, config.tts_voice, mp3_path)
                if mp3_path.exists() and mp3_path.stat().st_size > 256:
                    dur = probe_media_duration(mp3_path)
                    return SceneAudioResult(
                        scene_id=scene.scene_id,
                        audio_path=mp3_path,
                        duration_sec=dur,
                        effective_mode="edge",
                    )
            except Exception as exc:
                est = cls.estimate_speech_seconds(text, floor_sec=scene.duration_sec)
                dur = cls.synthesize_silent_wav(wav_path, est)
                return SceneAudioResult(
                    scene_id=scene.scene_id,
                    audio_path=wav_path,
                    duration_sec=dur,
                    effective_mode="silent",
                    warning=f"Edge TTS unavailable ({exc}); fell back to silent timing.",
                )

        if config.tts_mode == "openai":
            try:
                cls._synthesize_openai_tts(text, mp3_path, config)
                if mp3_path.exists() and mp3_path.stat().st_size > 256:
                    dur = probe_media_duration(mp3_path)
                    return SceneAudioResult(
                        scene_id=scene.scene_id,
                        audio_path=mp3_path,
                        duration_sec=dur,
                        effective_mode="openai",
                    )
            except Exception as exc:
                est = cls.estimate_speech_seconds(text, floor_sec=scene.duration_sec)
                dur = cls.synthesize_silent_wav(wav_path, est)
                return SceneAudioResult(
                    scene_id=scene.scene_id,
                    audio_path=wav_path,
                    duration_sec=dur,
                    effective_mode="silent",
                    warning=f"Cloud TTS failed ({exc}); fell back to silent timing.",
                )

        est = max(float(scene.duration_sec), cls.estimate_speech_seconds(text, floor_sec=4.0))
        dur = cls.synthesize_silent_wav(wav_path, est)
        return SceneAudioResult(
            scene_id=scene.scene_id,
            audio_path=wav_path,
            duration_sec=dur,
            effective_mode="silent",
        )

    @staticmethod
    def write_srt(
        scenes: list[StoryboardScene],
        durations: list[float],
        out_srt: Path,
    ) -> Path:
        entries: list[str] = []
        cursor = 0.0
        for idx, (sc, dur) in enumerate(zip(scenes, durations, strict=True), start=1):
            start_ts = format_srt_timestamp(cursor)
            end_ts = format_srt_timestamp(cursor + dur)
            entries.append(f"{idx}\n{start_ts} --> {end_ts}\n{sc.narration.strip()}\n")
            cursor += dur
        out_srt.write_text("\n".join(entries), encoding="utf-8")
        return out_srt
