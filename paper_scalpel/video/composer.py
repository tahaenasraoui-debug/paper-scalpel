"""
paper_scalpel/video/composer.py
FFmpeg mastering pipeline: muxes each Manim scene with synced narration audio,
normalizes codecs/frame rates, concatenates into final MP4, burns optional SRTs,
and exports an editable Manim Python project ZIP bundle.
"""

from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path

from paper_scalpel.video.narrator import probe_media_duration
from paper_scalpel.video.scene_kit import SCALPEL_KIT_SOURCE, build_scene_class_name
from paper_scalpel.video.schema import VideoQuality, VideoStoryboard

_TARGET_RESOLUTION: dict[VideoQuality, tuple[int, int]] = {
    "low": (854, 480),
    "medium": (1280, 720),
    "high": (1920, 1080),
}


class VideoComposer:
    """Combines per-scene Manim clips and narration tracks into final deliverables."""

    @staticmethod
    def mux_scene_with_audio(
        video_path: Path,
        audio_path: Path,
        audio_duration_sec: float,
        out_path: Path,
        quality: VideoQuality = "low",
    ) -> Path:
        """
        Muxes video + audio into normalized H.264/AAC MP4. Clones last video frame
        when clip is shorter than narration so audio is never clipped.
        """
        width, height = _TARGET_RESOLUTION.get(quality, (854, 480))
        vid_dur = probe_media_duration(video_path)
        pad_needed = max(0.0, audio_duration_sec - vid_dur)
        target_dur = max(audio_duration_sec, 0.5)

        vf_parts = [
            f"scale={width}:{height}:force_original_aspect_ratio=decrease",
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2",
            "fps=30",
        ]
        if pad_needed > 0.02:
            vf_parts.append(f"tpad=stop_mode=clone:stop_duration={pad_needed + 0.25:.3f}")

        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-i",
            str(audio_path),
            "-vf",
            ",".join(vf_parts),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "44100",
            "-ac",
            "1",
            "-t",
            f"{target_dur:.3f}",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=90)
        return out_path

    @staticmethod
    def concat_scenes(
        muxed_clips: list[Path],
        out_mp4: Path,
        srt_path: Path | None = None,
        burn_subtitles: bool = False,
    ) -> Path:
        if not muxed_clips:
            raise ValueError("Cannot concatenate empty clip list.")

        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        concat_list = out_mp4.parent / "concat_list.txt"
        concat_list.write_text(
            "".join(f"file '{p.resolve()}'\n" for p in muxed_clips),
            encoding="utf-8",
        )

        raw_concat = out_mp4.parent / f"_raw_{out_mp4.name}"
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(raw_concat),
        ]
        subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=120)

        if burn_subtitles and srt_path is not None and srt_path.exists():
            escaped_srt = str(srt_path.resolve()).replace("\\", "\\\\").replace(":", "\\:")
            burn_cmd = [
                "ffmpeg",
                "-y",
                "-i",
                str(raw_concat),
                "-vf",
                f"subtitles='{escaped_srt}':force_style='FontSize=18,PrimaryColour=&H00E7F6EF,BackColour=&H800E1512,BorderStyle=3'",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ]
            subprocess.run(burn_cmd, capture_output=True, text=True, check=True, timeout=120)
            raw_concat.unlink(missing_ok=True)
        else:
            raw_concat.replace(out_mp4)

        return out_mp4

    @staticmethod
    def create_project_bundle(
        storyboard: VideoStoryboard,
        scene_codes: dict[str, str],
        srt_path: Path,
        out_zip: Path,
    ) -> Path:
        """Packages editable Manim Python scenes, `scalpel_kit.py`, storyboard, and render script."""
        out_zip.parent.mkdir(parents=True, exist_ok=True)
        render_cmds = ["#!/usr/bin/env bash", "set -euo pipefail"]
        for sc in storyboard.scenes:
            cls_name = build_scene_class_name(sc.scene_id)
            render_cmds.append(f"manim -qh {sc.scene_id}.py {cls_name}")

        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("scalpel_kit.py", SCALPEL_KIT_SOURCE)
            zf.writestr("storyboard.json", storyboard.model_dump_json(indent=2))
            if srt_path.exists():
                zf.write(srt_path, arcname="subtitles.srt")
            for scene_id, code in scene_codes.items():
                zf.writestr(f"{scene_id}.py", code)
            zf.writestr("render_all.sh", "\n".join(render_cmds) + "\n")
        return out_zip
