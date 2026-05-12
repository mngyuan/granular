# Video analysis specification

A system which takes a video as an input and outputs structured data about the content, editing, and other characteristics of the video. This forms the first / core piece of other potential systems and tools like an edit similarity matching system, an intelligent auto-editing tool, or an edit style transfer system.

# Extraction / labeling

Data to extract from video:

- Wide / medium / close (\*)
- Number of people in frame
- Object detection
- Image description
  - Sample frames and generate text description with CLIP or similar
- Camera moves (\*)
- Time of day
- Weather
- Indoor / outdoor
- Lens / depth of field (\*)
- Onscreen text
- Clip placement in timeline
- Pacing of cuts
- Speech presence (audio matching with transcription)
- Shot length
- Presence of music / mix of speech
- BPM of music
- Screen recording or not
- FPS / aspect ratio
- Dominant colors
- Blocking
- Audio deadspace
  - If there is speech in the clip, how long before / after the speech the clip starts / ends, measuring empty time in the clip.

(\*) These are more subjective and may require a complex model such as VLM based approaches, i.e. with CameraBench (Qwen-2.5-VL finetuned) / ShotBench (ShotVL).

# A general pipeline for analysis

1. Preprocessing

- ffprobe for metadata
- whisper (or similar) for transcription
  - potentially pre-sliced down with Silero speech detection
- BPM detection for music
  - potentially also using a music detection model to slice down
- pyscenedetect or ffmpeg for splitting clips (shot detection)

2. Per clip analysis

- Frame sampling for image tools
  - Image to text description (with CLIP or similar)
  - Classification
  - Object detection (YOLOv8 or similar)
  - Segmentation (for blocking) (with SAM3 or similar)

Frames could be sampled at 0%, 33%, 66%, and 100% of the runtime of the clip, for shorter clips (let's say since it's 4 samples we want at most 3 seconds between samples so for clips < 12s), or at a fixed interval of every n seconds, for longer clips.

3. Whole video analysis

- Cut pacing
- Average shot length
- Dominant colors
- VLM based analyses
- LLM based analyses on transcribed speech / CLIP descriptions
  - Audio blocking based on thematic content
  - Sentiment / emotional level projection
  - Potentially using locally hosted LLMs like Qwen or Gemma, to save on API costs

4. Postprocessing

- Aggregation of results into a structured format (e.g., JSON)
- Potentially generating a summary or report based on the extracted data
- Comparison with benchmarks / other processed videos (after enough videos have been processed)
