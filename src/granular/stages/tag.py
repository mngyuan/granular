from __future__ import annotations

from functools import lru_cache

from ..config import PipelineConfig
from ..schema import ClipAnalysis


@lru_cache(maxsize=1)
def _load_siglip2(model_name: str):
    import torch
    from transformers import AutoModel, AutoProcessor

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device != "cpu" else torch.float32
    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()
    return processor, model, device, dtype


def _expand_prompts(
    prompts: dict[str, list[str]],
    templates: dict[str, list[str]],
) -> tuple[list[str], list[tuple[str, list[str]]], list[int]]:
    """Expand each (group, label) into N templated phrases.

    Returns (flat_phrases, label_groups, templates_per_label) where
    templates_per_label[i] is the number of phrases generated for the i-th
    flat label slot — used to average logits back down per (group, label).
    """
    flat_phrases: list[str] = []
    label_groups: list[tuple[str, list[str]]] = []
    templates_per_label: list[int] = []
    for group, labels in prompts.items():
        label_groups.append((group, labels))
        tmpls = templates.get(group) or ["{}"]
        for label in labels:
            phrases = [t.format(label) for t in tmpls]
            flat_phrases.extend(phrases)
            templates_per_label.append(len(phrases))
    return flat_phrases, label_groups, templates_per_label


def _tag_siglip2(
    image_paths: list[str],
    prompts: dict[str, list[str]],
    templates: dict[str, list[str]],
) -> list[dict[str, float]]:
    import numpy as np
    import torch
    from PIL import Image

    repo = "google/siglip-base-patch16-256"
    processor, model, device, dtype = _load_siglip2(repo)

    flat_phrases, label_groups, tmpls_per_label = _expand_prompts(prompts, templates)

    images = [Image.open(p).convert("RGB") for p in image_paths]
    inputs = processor(text=flat_phrases, images=images, return_tensors="pt", padding=True).to(
        device
    )
    with torch.inference_mode():
        out = model(
            **{k: v.to(dtype) if v.dtype.is_floating_point else v for k, v in inputs.items()}
        )
    phrase_logits = out.logits_per_image.float().cpu().numpy()

    # Average phrase-level logits down to one logit per (group, label).
    n_images = phrase_logits.shape[0]
    n_labels = len(tmpls_per_label)
    label_logits = np.zeros((n_images, n_labels), dtype=np.float32)
    col = 0
    for li, k in enumerate(tmpls_per_label):
        label_logits[:, li] = phrase_logits[:, col : col + k].mean(axis=1)
        col += k

    results: list[dict[str, float]] = []
    for row in label_logits:
        scores: dict[str, float] = {}
        i = 0
        for group, labels in label_groups:
            group_logits = row[i : i + len(labels)]
            i += len(labels)
            probs = np.exp(group_logits - group_logits.max())
            probs = probs / probs.sum()
            for lbl, prob in zip(labels, probs, strict=True):
                scores[f"{group}:{lbl}"] = float(prob)
        results.append(scores)
    return results


def _aggregate_clip_tags(
    frame_tag_dicts: list[dict[str, float]],
    prompts: dict[str, list[str]],
) -> dict[str, float]:
    """Mean per-frame probs per (group, label), then renormalize per group."""
    import numpy as np

    if not frame_tag_dicts:
        return {}
    out: dict[str, float] = {}
    for group, labels in prompts.items():
        keys = [f"{group}:{lbl}" for lbl in labels]
        means = np.array(
            [np.mean([fd.get(k, 0.0) for fd in frame_tag_dicts]) for k in keys],
            dtype=np.float32,
        )
        s = means.sum()
        if s > 0:
            means = means / s
        for k, v in zip(keys, means, strict=True):
            out[k] = float(v)
    return out


def run(clips: list[ClipAnalysis], config: PipelineConfig) -> None:
    if config.tagger == "none":
        return

    paths: list[str] = []
    locs: list[tuple[int, int]] = []
    for ci, clip in enumerate(clips):
        for fi, frame in enumerate(clip.frames):
            paths.append(frame.sample.path)
            locs.append((ci, fi))

    if not paths:
        return

    if config.tagger == "siglip2":
        per_image = _tag_siglip2(paths, config.tag_prompts, config.tag_templates)
    else:
        raise NotImplementedError(f"tagger {config.tagger!r}")

    for (ci, fi), tags in zip(locs, per_image, strict=True):
        clips[ci].frames[fi].tags = tags

    for clip in clips:
        clip.tags = _aggregate_clip_tags(
            [f.tags for f in clip.frames if f.tags],
            config.tag_prompts,
        )
