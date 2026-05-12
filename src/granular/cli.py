from __future__ import annotations

import json
import logging
from pathlib import Path

import typer

from .config import PipelineConfig
from .pipeline import analyze

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command()
def run(
    video: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    output: Path = typer.Option(Path("analysis.json"), "-o", "--output"),
    work_dir: Path = typer.Option(Path("./work"), "--work-dir"),
    no_cache: bool = typer.Option(False, "--no-cache"),
    no_caption: bool = typer.Option(False, "--no-caption"),
    no_detect: bool = typer.Option(False, "--no-detect"),
    no_tag: bool = typer.Option(False, "--no-tag"),
    no_transcribe: bool = typer.Option(False, "--no-transcribe"),
    no_audio_features: bool = typer.Option(False, "--no-audio-features"),
    captioner: str = typer.Option("florence2-base", "--captioner"),
    detector: str = typer.Option("yolo26-n", "--detector"),
    whisper_model: str = typer.Option("small", "--whisper-model"),
    verbose: bool = typer.Option(False, "-v", "--verbose"),
) -> None:
    """Analyze a video and write structured JSON metadata."""
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    config = PipelineConfig(
        work_dir=work_dir,
        cache=not no_cache,
        enable_caption=not no_caption,
        enable_detect=not no_detect,
        enable_tag=not no_tag,
        enable_transcribe=not no_transcribe,
        enable_audio_features=not no_audio_features,
        captioner=captioner,
        detector=detector,
        whisper_model=whisper_model,
    )
    result = analyze(video, config)
    output.write_text(json.dumps(result.model_dump(mode="json"), indent=2, default=str))
    typer.echo(f"wrote {output}")


if __name__ == "__main__":
    app()
