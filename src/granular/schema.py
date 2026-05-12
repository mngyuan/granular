from __future__ import annotations

from pydantic import BaseModel, Field


class VideoMetadata(BaseModel):
    duration_s: float
    fps: float
    width: int
    height: int
    aspect_ratio: str
    video_codec: str
    audio_codec: str | None = None
    sample_rate: int | None = None
    container: str


class TimeRange(BaseModel):
    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


class TranscriptSegment(TimeRange):
    text: str
    confidence: float | None = None


class Transcript(BaseModel):
    segments: list[TranscriptSegment] = Field(default_factory=list)
    language: str | None = None


class SpeechRegion(TimeRange):
    pass


class MusicRegion(TimeRange):
    bpm: float | None = None


class AudioAnalysis(BaseModel):
    transcript: Transcript = Field(default_factory=Transcript)
    speech_regions: list[SpeechRegion] = Field(default_factory=list)
    music_regions: list[MusicRegion] = Field(default_factory=list)
    overall_bpm: float | None = None


class FrameSample(BaseModel):
    timestamp_s: float
    path: str


class DetectedObject(BaseModel):
    label: str
    confidence: float
    bbox: tuple[float, float, float, float]


class FrameAnalysis(BaseModel):
    sample: FrameSample
    caption: str | None = None
    objects: list[DetectedObject] = Field(default_factory=list)
    person_count: int = 0
    tags: dict[str, float] = Field(default_factory=dict)
    dominant_colors: list[tuple[int, int, int]] = Field(default_factory=list)
    onscreen_text: str | None = None


class ShotType(BaseModel):
    label: str
    confidence: float
    source: str


class CameraMove(BaseModel):
    label: str
    confidence: float
    source: str


class ClipAnalysis(BaseModel):
    index: int
    start_s: float
    end_s: float
    frames: list[FrameAnalysis] = Field(default_factory=list)
    tags: dict[str, float] = Field(default_factory=dict)
    shot_type: ShotType | None = None
    camera_move: CameraMove | None = None
    is_screen_recording: bool = False
    speech_present: bool = False
    audio_deadspace_pre_s: float | None = None
    audio_deadspace_post_s: float | None = None

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


class ThematicSummary(BaseModel):
    summary: str | None = None
    sentiment: str | None = None
    themes: list[str] = Field(default_factory=list)
    audio_blocks: list[TimeRange] = Field(default_factory=list)


class VideoAnalysis(BaseModel):
    source_path: str
    metadata: VideoMetadata
    audio: AudioAnalysis = Field(default_factory=AudioAnalysis)
    clips: list[ClipAnalysis] = Field(default_factory=list)
    avg_shot_length_s: float | None = None
    cut_pacing_percentiles: dict[str, float] | None = None
    dominant_colors: list[tuple[int, int, int]] = Field(default_factory=list)
    thematic_summary: ThematicSummary | None = None
