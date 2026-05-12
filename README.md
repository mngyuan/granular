# granular

Video analysis pipeline that takes a video and outputs structured data about its content, editing, and other characteristics. Intended as the first building block for downstream tools like edit-similarity matching, intelligent auto-editing, or edit-style transfer.

See `video-analysis-spec.md` for the full feature spec.

## File structure

```
granular/
├── pyproject.toml          # Python 3.11–3.12; extras: [shots], [audio], [vision]
├── .python-version
├── video-analysis-spec.md  # source-of-truth feature spec
├── src/granular/
│   ├── schema.py           # Pydantic output schema (the contract)
│   ├── config.py           # PipelineConfig — feature flags and model selectors
│   ├── cache.py            # video fingerprint + per-stage JSON cache
│   ├── pipeline.py         # stage driver: cache-or-run, in dependency order
│   ├── cli.py              # `granular run video.mp4 -o out.json`
│   └── stages/
│       ├── metadata.py         # ffprobe
│       ├── shots.py            # PySceneDetect
│       ├── frames.py           # ffmpeg frame sampling per spec scheme
│       ├── colors.py           # K-means dominant colors per frame
│       ├── transcribe.py       # faster-whisper (with Silero VAD)
│       ├── audio_features.py   # librosa BPM
│       ├── caption.py          # Florence-2 image captioning
│       ├── detect.py           # YOLO object detection + person count
│       ├── tag.py              # SigLIP zero-shot tagging (indoor/outdoor, time of day, weather)
│       ├── aggregate.py        # avg shot length, cut pacing, video-level colors, deadspace
│       └── llm.py              # stub for future LLM-driven thematic summary
└── benchmarks/
    ├── bench.py            # caption / transcribe / shots harness
    ├── inputs/             # drop short clips here
    └── results/            # per-run JSON + side-by-side markdown table
```

## Models used

Prototype defaults are deliberately conservative — small, fast, well-supported — with a path to swap each component for a SOTA alternative once benchmarked on local hardware.

| Stage | Default | Notes / alternatives |
|---|---|---|
| Metadata | `ffprobe` | — |
| Shot detection | PySceneDetect `ContentDetector` | TransNetV2 if dissolves/fades are common; AutoShot for ~4% F1 gain on short-form |
| Frame sampling | `ffmpeg` per spec scheme (0/33/66/100% for clips <12s, fixed interval otherwise) | — |
| Transcription | `faster-whisper` small, int8, with VAD | `lightning-whisper-mlx` / `mlx-whisper` for speed on Apple Silicon; `WhisperX` for diarization + word-level alignment |
| BPM | `librosa.beat.beat_track` | `madmom` (more accurate, harder install); `essentia` |
| Captioning | Florence-2-base (~270M) | Florence-2-large for better quality; Qwen3-VL 4B/8B if reasoning needed (much heavier on a 16 GB M1) |
| Detection / people count | YOLO26-n (Ultralytics) | YOLOv11 if YOLO26 weights unavailable; **SAM 3** for open-vocab detection + segmentation in one pass (slow on Apple Silicon) |
| Zero-shot tagging | `google/siglip-base-patch16-256` | SigLIP-2 when stable on your transformers version; OpenCLIP as fallback |
| Dominant colors | K-means on downsampled RGB | LAB-space K-means for better perceptual grouping |
| Shot type (W/M/CU) | not implemented (`*` in spec) | Heuristic from largest person bbox; or ShotVL (Qwen2.5-VL-3B fine-tune, 65.1% on ShotBench) behind a flag |
| Camera moves | not implemented (`*` in spec) | Optical-flow heuristic via OpenCV; or CameraBench Qwen2.5-VL fine-tune behind a flag |
| Lens / DoF | not implemented (`*` in spec) | Background-blur heuristic via Laplacian variance on SAM-masked subject vs background; or Depth Anything v2 |
| Thematic summary | stub returning `None` | Future seam: `LLMSummarizer` Protocol with `--llm=anthropic|openai|ollama` |

ShotVL and CameraBench are both Qwen2.5-VL fine-tunes; ideally a single base model could host both via LoRA swap, but most are released as full SFT weights, so plan on loading them sequentially behind separate flags.

## Getting started

### 1. Recreate the venv on Python 3.12

PyTorch, Ultralytics, PySceneDetect, and several audio libs lag the latest CPython by months. Use 3.12 for the prototype.

```sh
rm -rf venv
python3.12 -m venv venv
source venv/bin/activate
pip install -e ".[shots,audio,vision]"
```

`ffmpeg` and `ffprobe` must also be on `$PATH` (`brew install ffmpeg`).

### 2. Sanity-run the cheap path (no ML)

Verifies wiring without paying model-download cost:

```sh
granular run path/to/clip.mp4 -o out.json -v \
  --no-caption --no-detect --no-tag --no-transcribe --no-audio-features
```

This exercises ffprobe → shots → frames → colors → aggregate.

### 3. Full pipeline

```sh
granular run path/to/clip.mp4 -o out.json -v
```

First run downloads model weights (Florence-2, YOLO, SigLIP, Whisper) — expect a few hundred MB.

Useful flags:

| Flag | Effect |
|---|---|
| `--no-cache` | Force re-run of all stages |
| `--no-caption` / `--no-detect` / `--no-tag` | Skip individual ML stages |
| `--no-transcribe` / `--no-audio-features` | Skip audio stages |
| `--captioner florence2-large` | Swap caption model |
| `--detector yolo11-n` | Swap detector (e.g. if YOLO26 weights unavailable) |
| `--whisper-model medium` | Larger ASR model |
| `--work-dir ./work` | Cache directory (per-video subdir keyed by fingerprint) |

### 4. Benchmark candidate models on your hardware

Drop 3–5 short clips (~30 s each, mix of content types: dialogue, action, screen recording) into `benchmarks/inputs/`, then:

```sh
python benchmarks/bench.py caption --models florence2-base,florence2-large
python benchmarks/bench.py transcribe --models faster-whisper-small,faster-whisper-medium
python benchmarks/bench.py shots --models pyscenedetect
```

Each run writes `benchmarks/results/<task>-<timestamp>/`:

- `results.json` — raw metrics (cold-load time, per-item time, RSS delta, outputs)
- `table.md` — side-by-side table for eyeballing

The point is **relative comparison on your hardware with your content**, not statistical rigor. Use this before adopting any new model into the pipeline.

## Pipeline shape

Each stage is a function `run(video_path, workspace, config) -> dict` (or `run(clips, config) -> None` for per-frame mutators). The driver in `pipeline.py`:

1. Computes a workspace path from a video fingerprint (path + size + mtime).
2. For each stage: if cached output exists and `--no-cache` not set, load from disk; otherwise run and persist.
3. Models are lazy-imported inside stage functions with `@lru_cache(maxsize=1)` on the loader — importing `granular` doesn't pull in torch, and weights load at most once per process.
4. Final `VideoAnalysis` is written to the requested output path.

This means iterating on the captioning prompt doesn't re-transcribe; swapping the detector model doesn't re-detect shots.

## Status

Vertical-slice prototype. Implemented: metadata, shots, frames, colors, transcription, BPM, captioning, detection, zero-shot tagging, aggregation, deadspace from VAD. Stubbed with clear seams: shot type, camera moves, lens/DoF, OCR, thematic summary (LLM), music-region segmentation.
