"""Local benchmark harness for comparing models on your hardware.

Usage:
    python benchmarks/bench.py caption --models florence2-base,florence2-large
    python benchmarks/bench.py transcribe --models faster-whisper-small,faster-whisper-medium
    python benchmarks/bench.py shots --models pyscenedetect

Place a few short clips (10-30s each) in benchmarks/inputs/. Results go to
benchmarks/results/<task>-<timestamp>/ as results.json plus a side-by-side table.md.

Metrics captured per (input, model): cold-load time, total runtime, per-item runtime,
peak RSS delta, raw output. Eyeball the table to choose; it is not statistical rigor.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import psutil

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "inputs"
RESULTS = ROOT / "results"

sys.path.insert(0, str(ROOT.parent / "src"))


def _peak_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024


def _extract_frames(video: Path, out_dir: Path, n: int = 8) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nokey=1:noprint_wrappers=1", str(video)],
        check=True, capture_output=True, text=True,
    )
    duration = float(probe.stdout.strip())
    paths: list[Path] = []
    for i in range(n):
        ts = duration * (i + 0.5) / n
        out = out_dir / f"{video.stem}_f{i:02d}.jpg"
        if not out.exists():
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{ts:.3f}",
                 "-i", str(video), "-frames:v", "1", "-q:v", "3", str(out)],
                check=True,
            )
        paths.append(out)
    return paths


def _measure(fn: Callable[[], Any]) -> tuple[Any, float, float]:
    gc.collect()
    rss_before = _peak_rss_mb()
    t0 = time.perf_counter()
    out = fn()
    elapsed = time.perf_counter() - t0
    rss_after = _peak_rss_mb()
    return out, elapsed, rss_after - rss_before


# ---------- captioning ----------

def _caption_florence2(variant: str, frames: list[Path]) -> tuple[list[str], float]:
    from granular.stages.caption import _caption_florence2 as run_florence

    t0 = time.perf_counter()
    captions = run_florence([str(p) for p in frames], variant)
    return captions, time.perf_counter() - t0


def _caption_qwen3vl(variant: str, frames: list[Path]) -> tuple[list[str], float]:
    import torch
    from PIL import Image
    from transformers import AutoModelForCausalLM, AutoProcessor

    repo = {"qwen3-vl-4b": "Qwen/Qwen3-VL-4B-Instruct"}[variant]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device != "cpu" else torch.float32
    processor = AutoProcessor.from_pretrained(repo, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        repo, trust_remote_code=True, torch_dtype=dtype
    ).to(device).eval()
    captions: list[str] = []
    t0 = time.perf_counter()
    for fp in frames:
        image = Image.open(fp).convert("RGB")
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "Describe this image in one sentence."},
        ]}]
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt",
            return_dict=True,
        ).to(device)
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=128, do_sample=False)
        text = processor.batch_decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        captions.append(text.strip())
    return captions, time.perf_counter() - t0


def bench_caption(models: list[str], inputs: list[Path], n_frames: int) -> list[dict]:
    rows: list[dict] = []
    for video in inputs:
        frames = _extract_frames(video, RESULTS / "_frames" / video.stem, n=n_frames)
        for model in models:
            print(f"[caption] {model} on {video.name}", flush=True)

            def _go(model=model, frames=frames):
                if model.startswith("florence2"):
                    return _caption_florence2(model, frames)
                if model.startswith("qwen3-vl"):
                    return _caption_qwen3vl(model, frames)
                raise ValueError(f"unknown caption model: {model}")

            (captions, model_elapsed), total_elapsed, rss_delta = _measure(_go)
            rows.append({
                "task": "caption",
                "video": video.name,
                "model": model,
                "n_frames": len(frames),
                "total_s": round(total_elapsed, 2),
                "model_s": round(model_elapsed, 2),
                "load_s": round(total_elapsed - model_elapsed, 2),
                "per_frame_s": round(model_elapsed / max(1, len(frames)), 3),
                "rss_delta_mb": round(rss_delta, 1),
                "outputs": list(zip([str(f) for f in frames], captions)),
            })
    return rows


# ---------- transcription ----------

def _audio_path(video: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    audio = out_dir / f"{video.stem}.wav"
    if not audio.exists():
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video),
             "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(audio)],
            check=True,
        )
    return audio


def bench_transcribe(models: list[str], inputs: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for video in inputs:
        audio = _audio_path(video, RESULTS / "_audio")
        for model in models:
            print(f"[transcribe] {model} on {video.name}", flush=True)

            def _go(model=model, audio=audio):
                if model.startswith("faster-whisper-"):
                    from faster_whisper import WhisperModel
                    size = model.split("faster-whisper-", 1)[1]
                    t0 = time.perf_counter()
                    m = WhisperModel(size, device="cpu", compute_type="int8")
                    load = time.perf_counter() - t0
                    t0 = time.perf_counter()
                    segs, info = m.transcribe(str(audio), vad_filter=True)
                    text = " ".join(s.text.strip() for s in segs)
                    return text, load, time.perf_counter() - t0
                raise ValueError(f"unknown transcribe model: {model}")

            (text, load_s, run_s), total_elapsed, rss_delta = _measure(_go)
            rows.append({
                "task": "transcribe",
                "video": video.name,
                "model": model,
                "load_s": round(load_s, 2),
                "model_s": round(run_s, 2),
                "total_s": round(total_elapsed, 2),
                "rss_delta_mb": round(rss_delta, 1),
                "text": text[:400],
            })
    return rows


# ---------- shots ----------

def bench_shots(models: list[str], inputs: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for video in inputs:
        for model in models:
            print(f"[shots] {model} on {video.name}", flush=True)

            def _go(model=model, video=video):
                if model == "pyscenedetect":
                    from granular.stages.shots import _pyscenedetect
                    return _pyscenedetect(video, threshold=27.0)
                raise ValueError(f"unknown shots model: {model}")

            (clips, model_elapsed), total_elapsed, rss_delta = _measure(_go)
            rows.append({
                "task": "shots",
                "video": video.name,
                "model": model,
                "total_s": round(total_elapsed, 2),
                "n_shots": len(clips),
                "rss_delta_mb": round(rss_delta, 1),
                "shot_lengths": [round(c["end_s"] - c["start_s"], 2) for c in clips],
            })
    return rows


# ---------- output ----------

def _write_results(task: str, rows: list[dict]) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = RESULTS / f"{task}-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(rows, indent=2, default=str))
    (out_dir / "table.md").write_text(_markdown_table(rows))
    print(f"\nresults: {out_dir}")
    return out_dir


def _markdown_table(rows: list[dict]) -> str:
    if not rows:
        return "(no rows)\n"
    keys = [k for k in rows[0] if k not in {"outputs", "text", "shot_lengths"}]
    lines = ["| " + " | ".join(keys) + " |", "| " + " | ".join("---" for _ in keys) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(k, "")) for k in keys) + " |")
    if "outputs" in rows[0]:
        lines.append("\n## Sample outputs\n")
        for r in rows:
            lines.append(f"\n### {r['video']} — {r['model']}")
            for path, cap in r.get("outputs", [])[:3]:
                lines.append(f"- `{Path(path).name}`: {cap}")
    elif "text" in rows[0]:
        lines.append("\n## Transcripts (first 400 chars)\n")
        for r in rows:
            lines.append(f"\n### {r['video']} — {r['model']}\n\n{r['text']}")
    elif "shot_lengths" in rows[0]:
        lines.append("\n## Shot lengths (s)\n")
        for r in rows:
            lines.append(f"\n### {r['video']} — {r['model']}\n\n{r['shot_lengths']}")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["caption", "transcribe", "shots"])
    p.add_argument("--models", required=True, help="comma-separated model identifiers")
    p.add_argument("--inputs", default=str(INPUTS), help="dir of input videos")
    p.add_argument("--n-frames", type=int, default=8, help="frames per video for caption task")
    args = p.parse_args()

    inputs_dir = Path(args.inputs)
    videos = sorted(
        v for v in inputs_dir.iterdir()
        if v.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
    )
    if not videos:
        sys.exit(f"no videos found in {inputs_dir}")

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.task == "caption":
        rows = bench_caption(models, videos, args.n_frames)
    elif args.task == "transcribe":
        rows = bench_transcribe(models, videos)
    elif args.task == "shots":
        rows = bench_shots(models, videos)
    else:
        sys.exit(f"unknown task: {args.task}")

    _write_results(args.task, rows)


if __name__ == "__main__":
    main()
