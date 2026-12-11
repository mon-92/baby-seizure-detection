"""Artificial movement signals for testing the software.

These are simple mathematical shapes, not models of real infant seizures.
"""

from collections.abc import Iterator

import numpy as np

from .signals import FACE_CHANNELS, LIMB_CHANNELS, Sample

SCENARIOS = ("still", "fidget", "jitter", "jerks", "patting")


def generate(
    scenario: str, seconds: float = 20.0, fps: float = 30.0, seed: int = 0
) -> Iterator[Sample]:
    """still: noise only. fidget: slow random movement. jitter: fast 8 Hz tremor.
    jerks: 2 Hz movement of the left side. patting: 2 Hz movement from outside,
    which stage 1 cannot tell apart from jerks (that is what stage 2 is for).
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose from {SCENARIOS}")
    rng = np.random.default_rng(seed)
    drift = {name: np.zeros(2) for name in LIMB_CHANNELS}

    for frame in range(int(seconds * fps)):
        time = frame / fps
        values: dict[str, tuple[float, ...]] = {}
        for name in LIMB_CHANNELS:
            position = rng.normal(0.0, 0.003, 2)
            if scenario == "fidget":
                drift[name] = 0.97 * drift[name] + rng.normal(0.0, 0.025, 2)
                position += drift[name]
            elif scenario == "jitter":
                position += 0.1 * np.sin(2 * np.pi * 8.0 * time)
            elif scenario == "jerks" and name.startswith("left"):
                position += 0.15 * np.sin(2 * np.pi * 2.0 * time)
            elif scenario == "patting":
                position += 0.1 * np.sin(2 * np.pi * 2.0 * time)
            values[name] = (float(position[0]), float(position[1]))
        for name in FACE_CHANNELS:
            values[name] = (float(0.08 + rng.normal(0.0, 0.002)),)
        yield Sample(time, values)
