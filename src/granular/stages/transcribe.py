from __future__ import annotations

import subprocess
from pathlib import Path

from ..config import PipelineConfig


def _extract_audio(video_path: Path, out_path: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)


def run(video_path: Path, workspace: Path, config: PipelineConfig) -> dict:
    from faster_whisper import WhisperModel

    audio_path = workspace / "audio.wav"
    if not audio_path.exists():
        _extract_audio(video_path, audio_path)

    device = config.whisper_device
    if device == "auto":
        device = "cpu"

    model = WhisperModel(
        config.whisper_model, device=device, compute_type=config.whisper_compute_type
    )
    segments, info = model.transcribe(str(audio_path), vad_filter=True, word_timestamps=False)

    out_segments = []
    speech_regions = []
    for seg in segments:
        out_segments.append(
            {
                "start_s": float(seg.start),
                "end_s": float(seg.end),
                "text": seg.text.strip(),
                "confidence": float(seg.avg_logprob) if seg.avg_logprob is not None else None,
            }
        )
        speech_regions.append({"start_s": float(seg.start), "end_s": float(seg.end)})

    return {
        "transcript": {"segments": out_segments, "language": info.language},
        "speech_regions": speech_regions,
    }
