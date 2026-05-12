"""Stub for future LLM-driven thematic analysis.

When implemented, this stage will accept the transcript + per-frame captions + tags
and produce a ThematicSummary. Switch on ``config.enable_llm_summary`` plus a model
selector (e.g. ``--llm=anthropic|openai|ollama``) routed via a ``LLMSummarizer`` Protocol.
"""

from __future__ import annotations

from ..config import PipelineConfig
from ..schema import AudioAnalysis, ClipAnalysis, ThematicSummary


def run(
    clips: list[ClipAnalysis], audio: AudioAnalysis, config: PipelineConfig
) -> ThematicSummary | None:
    return None
