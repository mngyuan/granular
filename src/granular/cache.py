from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def video_fingerprint(path: Path) -> str:
    st = path.stat()
    h = hashlib.sha256()
    h.update(str(path.resolve()).encode())
    h.update(str(st.st_size).encode())
    h.update(str(int(st.st_mtime)).encode())
    return h.hexdigest()[:16]


def workspace(work_dir: Path, video_path: Path) -> Path:
    fp = video_fingerprint(video_path)
    ws = work_dir / f"{video_path.stem}-{fp}"
    ws.mkdir(parents=True, exist_ok=True)
    return ws


def stage_path(workspace: Path, name: str) -> Path:
    return workspace / f"{name}.json"


def load_stage(workspace: Path, name: str) -> Any | None:
    p = stage_path(workspace, name)
    if not p.exists():
        return None
    with p.open() as f:
        return json.load(f)


def save_stage(workspace: Path, name: str, data: Any) -> None:
    p = stage_path(workspace, name)
    with p.open("w") as f:
        json.dump(data, f, indent=2, default=str)
