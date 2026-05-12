from __future__ import annotations

from pathlib import Path

from ..config import PipelineConfig


def _pyscenedetect(video_path: Path, threshold: float) -> list[dict]:
    from scenedetect import ContentDetector, SceneManager, open_video

    video = open_video(str(video_path))
    sm = SceneManager()
    sm.add_detector(ContentDetector(threshold=threshold))
    sm.detect_scenes(video)
    scenes = sm.get_scene_list()
    return [
        {"start_s": s.get_seconds(), "end_s": e.get_seconds()} for s, e in scenes
    ]


def run(video_path: Path, config: PipelineConfig) -> dict:
    if config.shot_detector == "pyscenedetect":
        clips = _pyscenedetect(video_path, config.shot_threshold)
    else:
        raise NotImplementedError(f"shot detector {config.shot_detector!r}")

    if not clips:
        from .metadata import run as run_metadata
        meta = run_metadata(video_path)
        clips = [{"start_s": 0.0, "end_s": meta["duration_s"]}]

    return {"clips": clips}
