from __future__ import annotations

import json
import math
import subprocess
from fractions import Fraction
from pathlib import Path


def _ffprobe(video_path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(video_path),
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def _aspect_ratio(width: int, height: int) -> str:
    if height == 0:
        return "unknown"
    g = math.gcd(width, height)
    return f"{width // g}:{height // g}"


def _parse_fps(rate: str | None) -> float:
    if not rate:
        return 0.0
    try:
        return float(Fraction(rate))
    except (ValueError, ZeroDivisionError):
        return 0.0


def run(video_path: Path) -> dict:
    probe = _ffprobe(video_path)
    streams = probe.get("streams", [])
    fmt = probe.get("format", {})

    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if video is None:
        raise ValueError(f"no video stream in {video_path}")

    width = int(video["width"])
    height = int(video["height"])
    fps = _parse_fps(video.get("avg_frame_rate") or video.get("r_frame_rate"))

    return {
        "duration_s": float(fmt.get("duration", 0.0)),
        "fps": fps,
        "width": width,
        "height": height,
        "aspect_ratio": _aspect_ratio(width, height),
        "video_codec": video.get("codec_name", "unknown"),
        "audio_codec": audio.get("codec_name") if audio else None,
        "sample_rate": int(audio["sample_rate"]) if audio and audio.get("sample_rate") else None,
        "container": fmt.get("format_name", "unknown"),
    }
