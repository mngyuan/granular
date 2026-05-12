from __future__ import annotations

from functools import lru_cache

from ..config import PipelineConfig
from ..schema import ClipAnalysis


@lru_cache(maxsize=1)
def _load_florence2(model_name: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device != "cpu" else torch.float32
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, trust_remote_code=True, torch_dtype=dtype
    ).to(device)
    return processor, model, device, dtype


def _caption_florence2(image_paths: list[str], variant: str) -> list[str]:
    import torch
    from PIL import Image

    repo = {
        "florence2-base": "microsoft/Florence-2-base",
        "florence2-large": "microsoft/Florence-2-large",
    }[variant]
    processor, model, device, dtype = _load_florence2(repo)
    prompt = "<DETAILED_CAPTION>"
    out: list[str] = []
    for p in image_paths:
        image = Image.open(p).convert("RGB")
        inputs = processor(text=prompt, images=image, return_tensors="pt").to(device, dtype)
        with torch.inference_mode():
            ids = model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=256,
                do_sample=False,
                num_beams=3,
            )
        text = processor.batch_decode(ids, skip_special_tokens=False)[0]
        parsed = processor.post_process_generation(
            text, task=prompt, image_size=(image.width, image.height)
        )
        out.append(str(parsed.get(prompt, "")).strip())
    return out


def run(clips: list[ClipAnalysis], config: PipelineConfig) -> None:
    if config.captioner == "none":
        return

    paths: list[str] = []
    locs: list[tuple[int, int]] = []
    for ci, clip in enumerate(clips):
        for fi, frame in enumerate(clip.frames):
            paths.append(frame.sample.path)
            locs.append((ci, fi))

    if not paths:
        return

    if config.captioner.startswith("florence2"):
        captions = _caption_florence2(paths, config.captioner)
    else:
        raise NotImplementedError(f"captioner {config.captioner!r}")

    for (ci, fi), cap in zip(locs, captions, strict=True):
        clips[ci].frames[fi].caption = cap
