from __future__ import annotations

import logging
import subprocess
from pathlib import Path

from ..config import PipelineConfig

log = logging.getLogger(__name__)


def _sample_times(clip: dict, config: PipelineConfig) -> list[float]:
    start, end = clip["start_s"], clip["end_s"]
    duration = end - start
    if duration <= 0:
        return [start]
    if duration < config.short_clip_threshold_s:
        return [start + duration * f for f in config.short_clip_samples]
    times = []
    t = start
    while t < end:
        times.append(t)
        t += config.long_clip_interval_s
    if times[-1] < end - 0.1:
        times.append(end - 0.1)
    return times


def _extract_frame(video_path: Path, ts: float, out_path: Path) -> bool:
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-ss",
        f"{ts:.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-q:v",
        "3",
        "-pix_fmt",
        "yuvj420p",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)
    return out_path.exists()


def run(
    video_path: Path,
    workspace: Path,
    clip_ranges: list[dict],
    config: PipelineConfig,
) -> dict:
    frames_dir = workspace / "frames"
    frames_dir.mkdir(exist_ok=True)

    per_clip: list[list[dict]] = []
    for idx, clip in enumerate(clip_ranges):
        samples = []
        for j, ts in enumerate(_sample_times(clip, config)):
            out = frames_dir / f"clip{idx:04d}_f{j:02d}.jpg"
            if not out.exists() and not _extract_frame(video_path, ts, out):
                log.warning("no frame produced at ts=%.3f (clip %d)", ts, idx)
                continue
            samples.append({"timestamp_s": ts, "path": str(out)})
        per_clip.append(samples)
    return {"per_clip": per_clip}
