from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field


class PipelineConfig(BaseModel):
    work_dir: Path = Path("./work")
    cache: bool = True

    whisper_model: str = "small"
    whisper_device: str = "auto"
    whisper_compute_type: str = "int8"

    shot_detector: str = "pyscenedetect"
    shot_threshold: float = 27.0

    short_clip_threshold_s: float = 12.0
    short_clip_samples: list[float] = Field(default_factory=lambda: [0.0, 0.33, 0.66, 1.0])
    long_clip_interval_s: float = 3.0

    captioner: str = "florence2-base"
    detector: str = "yolo26-n"
    tagger: str = "siglip2"

    enable_caption: bool = True
    enable_detect: bool = True
    enable_tag: bool = True
    enable_transcribe: bool = True
    enable_audio_features: bool = True

    enable_shotvl: bool = False
    enable_camerabench: bool = False
    enable_llm_summary: bool = False

    tag_prompts: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "indoor_outdoor": ["indoors", "outdoors"],
            "time_of_day": ["daytime", "golden hour", "nighttime", "overcast day"],
            "weather": ["sunny", "cloudy", "rainy", "snowy", "foggy"],
        }
    )
    tag_templates: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "indoor_outdoor": [
                "a photo taken {}",
                "a scene shot {}",
                "this picture was taken {}",
            ],
            "time_of_day": [
                "a photo taken during {}",
                "a scene shot at {}",
                "this picture was captured at {}",
            ],
            "weather": [
                "a photo taken on a {} day",
                "a scene with {} weather",
                "this picture shows {} conditions",
            ],
        }
    )
