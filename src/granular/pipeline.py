from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable

from .cache import load_stage, save_stage, workspace
from .config import PipelineConfig
from .schema import (
    AudioAnalysis,
    ClipAnalysis,
    ThematicSummary,
    VideoAnalysis,
    VideoMetadata,
)
from .stages import (
    aggregate,
    audio_features,
    caption,
    colors,
    detect,
    frames,
    llm,
    metadata,
    shots,
    tag,
    transcribe,
)

log = logging.getLogger("granular.pipeline")


def _cached(ws: Path, name: str, use_cache: bool, fn: Callable[[], dict]) -> dict:
    if use_cache:
        existing = load_stage(ws, name)
        if existing is not None:
            log.info("cache hit: %s", name)
            return existing
    t0 = time.perf_counter()
    out = fn()
    log.info("stage %s: %.2fs", name, time.perf_counter() - t0)
    save_stage(ws, name, out)
    return out


def analyze(video_path: Path, config: PipelineConfig) -> VideoAnalysis:
    ws = workspace(config.work_dir, video_path)
    log.info("workspace: %s", ws)

    meta_dict = _cached(ws, "metadata", config.cache, lambda: metadata.run(video_path))
    meta = VideoMetadata.model_validate(meta_dict)

    audio_dict: dict = {"transcript": {"segments": []}}
    if config.enable_transcribe:
        audio_dict = _cached(
            ws, "transcribe", config.cache, lambda: transcribe.run(video_path, ws, config)
        )
    if config.enable_audio_features:
        af = _cached(
            ws, "audio_features", config.cache, lambda: audio_features.run(video_path, ws, config)
        )
        audio_dict.update(af)
    audio = AudioAnalysis.model_validate(audio_dict)

    shots_dict = _cached(ws, "shots", config.cache, lambda: shots.run(video_path, config))
    clip_ranges = shots_dict["clips"]

    sampled = _cached(
        ws,
        "frames",
        config.cache,
        lambda: frames.run(video_path, ws, clip_ranges, config),
    )

    clips: list[ClipAnalysis] = []
    for idx, clip_range in enumerate(clip_ranges):
        frame_samples = sampled["per_clip"][idx]
        per_frame = []
        for fs in frame_samples:
            per_frame.append(
                {
                    "sample": fs,
                    "caption": None,
                    "objects": [],
                    "person_count": 0,
                    "tags": {},
                    "dominant_colors": colors.frame_dominant_colors(Path(fs["path"])),
                    "onscreen_text": None,
                }
            )
        clips.append(
            ClipAnalysis.model_validate(
                {
                    "index": idx,
                    "start_s": clip_range["start_s"],
                    "end_s": clip_range["end_s"],
                    "frames": per_frame,
                }
            )
        )

    if config.enable_caption:
        caption.run(clips, config)
    if config.enable_detect:
        detect.run(clips, config)
    if config.enable_tag:
        tag.run(clips, config)

    aggregate.run(clips, audio, config)

    summary: ThematicSummary | None = None
    if config.enable_llm_summary:
        summary = llm.run(clips, audio, config)

    result = VideoAnalysis(
        source_path=str(video_path.resolve()),
        metadata=meta,
        audio=audio,
        clips=clips,
        avg_shot_length_s=aggregate.avg_shot_length(clips),
        cut_pacing_percentiles=aggregate.cut_pacing(clips),
        dominant_colors=aggregate.video_dominant_colors(clips),
        thematic_summary=summary,
    )
    save_stage(ws, "analysis", result.model_dump(mode="json"))
    return result
