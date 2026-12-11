from dataclasses import dataclass

import pytest

from seizure_detect.landmarks import face_signals, limb_signals


@dataclass
class Point:
    x: float = 0.5
    y: float = 0.5
    visibility: float | None = 1.0


def pose(shift: float = 0.0) -> list[Point]:
    points = [Point() for _ in range(33)]
    for index, y in ((11, 0.3), (12, 0.3), (23, 0.5), (24, 0.5)):
        points[index] = Point(0.5 + shift, y)
    points[15] = Point(0.7 + shift, 0.4)
    return points


def test_limbs_are_unchanged_when_the_whole_body_moves() -> None:
    still = limb_signals(pose(), 100, 100)["left_wrist"]
    moved = limb_signals(pose(shift=0.1), 100, 100)["left_wrist"]
    assert still == pytest.approx((1.0, 0.0))
    assert moved == pytest.approx(still)


def test_hidden_limbs_and_torso_are_left_out() -> None:
    points = pose()
    points[15].visibility = 0.1
    assert "left_wrist" not in limb_signals(points, 100, 100)
    points[11].visibility = 0.1
    assert limb_signals(points, 100, 100) == {}


def test_eye_aperture_is_relative_to_eye_width() -> None:
    face = [Point() for _ in range(478)]
    face[362], face[263] = Point(0.4, 0.5), Point(0.6, 0.5)
    face[386], face[374] = Point(0.5, 0.47), Point(0.5, 0.53)
    assert face_signals(face, 100, 100)["left_eye"][0] == pytest.approx(0.3)
