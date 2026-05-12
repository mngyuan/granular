from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def frame_dominant_colors(image_path: Path, k: int = 5, sample: int = 10000) -> list[tuple[int, int, int]]:
    from sklearn.cluster import KMeans

    img = Image.open(image_path).convert("RGB")
    img.thumbnail((256, 256))
    arr = np.asarray(img).reshape(-1, 3)
    if len(arr) > sample:
        idx = np.random.default_rng(0).choice(len(arr), size=sample, replace=False)
        arr = arr[idx]
    km = KMeans(n_clusters=min(k, len(arr)), n_init=4, random_state=0).fit(arr)
    counts = np.bincount(km.labels_)
    order = np.argsort(-counts)
    return [tuple(int(c) for c in km.cluster_centers_[i]) for i in order]
