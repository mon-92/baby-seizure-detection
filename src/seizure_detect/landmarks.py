"""Turn video frames into movement signals with MediaPipe. Frames are not stored."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .models import ensure_models
from .signals import Sample

_SHOULDERS, _HIPS = (11, 12), (23, 24)
_LIMBS = {"left_wrist": 15, "right_wrist": 16, "left_ankle": 27, "right_ankle": 28}
# (top, bottom, corner, corner), left and right being the subject's own.
_APERTURES = {
    "left_eye": (386, 374, 362, 263),
    "right_eye": (159, 145, 33, 133),
    "mouth": (13, 14, 61, 291),
}


class Landmark(Protocol):
    x: float
    y: float
    visibility: float | None


def limb_signals(
    pose: Sequence[Landmark], width: int, height: int, min_visibility: float = 0.5
) -> dict[str, tuple[float, ...]]:
    """Limb positions relative to the torso, in torso lengths."""

    def point(index: int) -> np.ndarray:
        return np.array([pose[index].x * width, pose[index].y * height])

    def visible(index: int) -> bool:
        return (pose[index].visibility or 0.0) >= min_visibility

    if not all(visible(i) for i in (*_SHOULDERS, *_HIPS)):
        return {}
    shoulders = (point(_SHOULDERS[0]) + point(_SHOULDERS[1])) / 2
    hips = (point(_HIPS[0]) + point(_HIPS[1])) / 2
    torso = float(np.linalg.norm(shoulders - hips))
    if torso < 1.0:
        return {}
    centre = (shoulders + hips) / 2

    signals: dict[str, tuple[float, ...]] = {}
    for name, index in _LIMBS.items():
        if visible(index):
            x, y = (point(index) - centre) / torso
            signals[name] = (float(x), float(y))
    return signals


def face_signals(face: Sequence[Landmark], width: int, height: int) -> dict[str, tuple[float, ...]]:
    """Eye and mouth opening, relative to their own width."""

    def distance(a: int, b: int) -> float:
        return float(np.hypot((face[a].x - face[b].x) * width, (face[a].y - face[b].y) * height))

    signals: dict[str, tuple[float, ...]] = {}
    for name, (top, bottom, left, right) in _APERTURES.items():
        span = distance(left, right)
        if span >= 1.0:
            signals[name] = (distance(top, bottom) / span,)
    return signals


class Tracker:
    def __init__(self, model_dir: Path) -> None:
        import mediapipe as mp

        paths = ensure_models(model_dir)
        vision = mp.tasks.vision

        def base(name: str) -> Any:
            return mp.tasks.BaseOptions(model_asset_path=str(paths[name]))

        self._mp = mp
        self._pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=base("pose_landmarker_full.task"),
                running_mode=vision.RunningMode.VIDEO,
            )
        )
        self._face = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=base("face_landmarker.task"),
                running_mode=vision.RunningMode.VIDEO,
            )
        )

    def process(self, rgb: np.ndarray, time: float) -> Sample:
        """`time` is in seconds and must increase from one call to the next."""
        height, width = rgb.shape[:2]
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int(time * 1000)
        values: dict[str, tuple[float, ...]] = {}
        pose = self._pose.detect_for_video(image, timestamp_ms)
        if pose.pose_landmarks:
            values |= limb_signals(pose.pose_landmarks[0], width, height)
        face = self._face.detect_for_video(image, timestamp_ms)
        if face.face_landmarks:
            values |= face_signals(face.face_landmarks[0], width, height)
        return Sample(time, values)

    def close(self) -> None:
        self._pose.close()
        self._face.close()
