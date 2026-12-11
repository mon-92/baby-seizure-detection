"""Download the MediaPipe model files. This is the only code that uses the network."""

import urllib.request
from pathlib import Path

_BASE = "https://storage.googleapis.com/mediapipe-models"
MODELS = {
    "pose_landmarker_full.task": (
        f"{_BASE}/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"
    ),
    "face_landmarker.task": (
        f"{_BASE}/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    ),
}


def ensure_models(directory: Path) -> dict[str, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, url in MODELS.items():
        path = directory / name
        if not path.exists():
            print(f"Downloading {name} ...", flush=True)
            partial = path.with_suffix(".part")
            urllib.request.urlretrieve(url, partial)
            partial.rename(path)
        paths[name] = path
    return paths
