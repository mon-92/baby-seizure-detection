"""Rhythm analysis of a single movement channel."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]


@dataclass(frozen=True)
class Rhythm:
    frequency_hz: float
    rhythmicity: float  # share of movement power close to the dominant frequency, 0 to 1
    amplitude: float  # RMS movement after removing slow drift
    quietest_amplitude: float  # RMS movement in the stillest second


def analyse(times: Floats, values: Floats, sample_rate: float = 30.0) -> Rhythm:
    """Describe the periodic movement in `values`, shaped (frames, dimensions).

    Frames may arrive at uneven intervals, so the signal is resampled first.
    """
    grid = np.arange(times[0], times[-1], 1.0 / sample_rate)
    resampled = np.stack([np.interp(grid, times, column) for column in values.T], axis=1)

    # Remove position and steady drift with a straight-line fit.
    design = np.stack([grid - grid[0], np.ones_like(grid)], axis=1)
    coefficients = np.linalg.lstsq(design, resampled, rcond=None)[0]
    residual = resampled - design @ coefficients

    energy = np.sum(residual**2, axis=1)
    amplitude = float(np.sqrt(energy.mean()))
    seconds = np.array_split(energy, max(1, round(len(grid) / sample_rate)))
    quietest = float(np.sqrt(min(second.mean() for second in seconds)))

    spectrum = np.fft.rfft(residual * np.hanning(len(grid))[:, None], axis=0)
    power = np.sum(np.abs(spectrum) ** 2, axis=1)
    frequencies = np.fft.rfftfreq(len(grid), 1.0 / sample_rate)

    moving = frequencies >= 0.5
    total = float(power[moving].sum())
    if total <= 0.0:
        return Rhythm(0.0, 0.0, amplitude, quietest)

    peak = float(frequencies[moving][np.argmax(power[moving])])
    near_peak = moving & (np.abs(frequencies - peak) <= 0.5)
    return Rhythm(peak, float(power[near_peak].sum()) / total, amplitude, quietest)
