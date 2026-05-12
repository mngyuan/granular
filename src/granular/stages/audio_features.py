from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from ..config import PipelineConfig


def _ensure_audio(video_path: Path, workspace: Path) -> Path:
    audio_path = workspace / "audio.wav"
    if audio_path.exists():
        return audio_path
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
        str(audio_path),
    ]
    subprocess.run(cmd, check=True)
    return audio_path


def run(video_path: Path, workspace: Path, config: PipelineConfig) -> dict:
    import librosa

    audio_path = _ensure_audio(video_path, workspace)
    y, sr = librosa.load(str(audio_path), sr=22050, mono=True)

    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    tempo_arr = np.atleast_1d(np.asarray(tempo))
    overall_bpm = float(tempo_arr[0]) if tempo_arr.size and tempo_arr[0] > 0 else None

    return {
        "overall_bpm": overall_bpm,
        "music_regions": [],
    }
