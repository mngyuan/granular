from __future__ import annotations

from collections import Counter

import numpy as np

from ..config import PipelineConfig
from ..schema import AudioAnalysis, ClipAnalysis


def avg_shot_length(clips: list[ClipAnalysis]) -> float | None:
    if not clips:
        return None
    return float(np.mean([c.duration_s for c in clips]))


def cut_pacing(clips: list[ClipAnalysis]) -> dict[str, float] | None:
    if not clips:
        return None
    durations = np.array([c.duration_s for c in clips])
    return {
        "p10": float(np.percentile(durations, 10)),
        "p50": float(np.percentile(durations, 50)),
        "p90": float(np.percentile(durations, 90)),
        "min": float(durations.min()),
        "max": float(durations.max()),
    }


def video_dominant_colors(clips: list[ClipAnalysis], k: int = 5) -> list[tuple[int, int, int]]:
    bucket: Counter[tuple[int, int, int]] = Counter()
    for clip in clips:
        for frame in clip.frames:
            for c in frame.dominant_colors[:k]:
                quant = (c[0] // 16 * 16, c[1] // 16 * 16, c[2] // 16 * 16)
                bucket[quant] += 1
    return [c for c, _ in bucket.most_common(k)]


def _annotate_speech_per_clip(clips: list[ClipAnalysis], audio: AudioAnalysis) -> None:
    if not audio.speech_regions:
        return
    starts = np.array([r.start_s for r in audio.speech_regions])
    ends = np.array([r.end_s for r in audio.speech_regions])
    for clip in clips:
        overlapping = (starts < clip.end_s) & (ends > clip.start_s)
        clip.speech_present = bool(overlapping.any())
        if clip.speech_present:
            mask_starts = starts[overlapping]
            mask_ends = ends[overlapping]
            first_speech = max(clip.start_s, mask_starts.min())
            last_speech = min(clip.end_s, mask_ends.max())
            clip.audio_deadspace_pre_s = float(first_speech - clip.start_s)
            clip.audio_deadspace_post_s = float(clip.end_s - last_speech)


def run(clips: list[ClipAnalysis], audio: AudioAnalysis, config: PipelineConfig) -> None:
    _annotate_speech_per_clip(clips, audio)
