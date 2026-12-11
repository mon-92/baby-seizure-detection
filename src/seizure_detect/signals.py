"""Per-frame movement signals shared by the camera, synthetic data and the detector."""

from dataclasses import dataclass

# Limb positions are in torso lengths relative to the body centre, so that camera
# distance and whole-body movement (being carried or rocked) mostly cancel out.
# Face apertures are opening height divided by eye or mouth width.
LIMB_CHANNELS = ("left_wrist", "right_wrist", "left_ankle", "right_ankle")
FACE_CHANNELS = ("left_eye", "right_eye", "mouth")


@dataclass(frozen=True)
class Sample:
    """One frame. A channel that could not be tracked is left out."""

    time: float
    values: dict[str, tuple[float, ...]]
