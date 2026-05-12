from __future__ import annotations

from functools import lru_cache

from ..config import PipelineConfig
from ..schema import ClipAnalysis, DetectedObject


@lru_cache(maxsize=1)
def _load_yolo(weights: str):
    from ultralytics import YOLO

    return YOLO(weights)


_YOLO_WEIGHTS = {
    "yolo26-n": "yolo26n.pt",
    "yolo26-s": "yolo26s.pt",
    "yolo11-n": "yolo11n.pt",
}


def _detect_yolo(image_paths: list[str], variant: str) -> list[list[DetectedObject]]:
    weights = _YOLO_WEIGHTS[variant]
    model = _load_yolo(weights)
    results = model.predict(image_paths, verbose=False)
    out: list[list[DetectedObject]] = []
    for r in results:
        objs: list[DetectedObject] = []
        if r.boxes is None:
            out.append(objs)
            continue
        h, w = r.orig_shape
        names = r.names
        for box, conf, cls in zip(
            r.boxes.xyxy.cpu().numpy(),
            r.boxes.conf.cpu().numpy(),
            r.boxes.cls.cpu().numpy(),
            strict=True,
        ):
            x1, y1, x2, y2 = box
            objs.append(
                DetectedObject(
                    label=names[int(cls)],
                    confidence=float(conf),
                    bbox=(float(x1 / w), float(y1 / h), float(x2 / w), float(y2 / h)),
                )
            )
        out.append(objs)
    return out


def run(clips: list[ClipAnalysis], config: PipelineConfig) -> None:
    if config.detector == "none":
        return

    paths: list[str] = []
    locs: list[tuple[int, int]] = []
    for ci, clip in enumerate(clips):
        for fi, frame in enumerate(clip.frames):
            paths.append(frame.sample.path)
            locs.append((ci, fi))

    if not paths:
        return

    if config.detector.startswith("yolo"):
        per_image = _detect_yolo(paths, config.detector)
    else:
        # SAM 3 path goes here. See models/registry for future routing.
        raise NotImplementedError(f"detector {config.detector!r}")

    for (ci, fi), objs in zip(locs, per_image, strict=True):
        frame = clips[ci].frames[fi]
        frame.objects = objs
        frame.person_count = sum(1 for o in objs if o.label == "person")
