export type Detection = {
  label: string;
  confidence: number;
  bbox: [number, number, number, number]; // [x1, y1, x2, y2] normalized 0..1
};

export type FrameSample = {
  timestamp_s: number;
  path: string;
};

export type Frame = {
  sample: FrameSample;
  caption: string | null;
  objects: Detection[];
  person_count: number;
  tags: Record<string, number>;
  dominant_colors: [number, number, number][];
  onscreen_text: string | null;
};

export type Clip = {
  index: number;
  start_s: number;
  end_s: number;
  frames: Frame[];
  shot_type: string | null;
  camera_move: string | null;
  is_screen_recording: boolean;
  speech_present: boolean;
  audio_deadspace_pre_s?: number;
  audio_deadspace_post_s?: number;
};

export type Metadata = {
  duration_s: number;
  fps: number;
  width: number;
  height: number;
  aspect_ratio: string;
  video_codec: string;
  audio_codec: string | null;
  sample_rate: number | null;
  container: string;
};

export type Analysis = {
  source_path: string;
  metadata: Metadata;
  clips: Clip[];
  avg_shot_length_s: number;
  cut_pacing_percentiles: { p10: number; p50: number; p90: number; min: number; max: number };
  dominant_colors: [number, number, number][];
  thematic_summary: string | null;
};
