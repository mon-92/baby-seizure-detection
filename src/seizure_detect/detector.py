"""Stage 1: raise a candidate when rhythmic movement persists."""

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .features import Rhythm, analyse
from .signals import FACE_CHANNELS, Sample


@dataclass(frozen=True)
class DetectorConfig:
    """Starting values chosen on synthetic signals. They are NOT clinically validated."""

    window_s: float = 4.0
    step_s: float = 0.5
    persist_s: float = 2.0  # how long a fully rhythmic window must last, after it fills
    min_hz: float = 0.8
    max_hz: float = 5.0
    min_rhythmicity: float = 0.6
    min_limb_amplitude: float = 0.04  # torso lengths
    min_face_amplitude: float = 0.015  # aperture ratio
    min_coverage: float = 0.8  # share of frames in which the channel was tracked
    end_after_s: float = 2.0  # pause that ends a reported episode, avoiding repeat alerts


@dataclass(frozen=True)
class Check:
    """Why one channel did or did not count as rhythmic in the latest window."""

    rhythm: Rhythm | None  # None when it was not tracked well enough to analyse
    failed: tuple[str, ...]  # names of the parameters it did not satisfy


@dataclass(frozen=True)
class Candidate:
    start: float  # beginning of the first window that showed the rhythm
    detected: float
    channels: dict[str, Rhythm]


@dataclass
class Detector:
    config: DetectorConfig = field(default_factory=DetectorConfig)
    _samples: deque[Sample] = field(default_factory=deque)
    _next_check: float | None = None
    _rhythm_since: float | None = None
    _onset: float = 0.0
    _reported: bool = False
    _last_rhythm: float = 0.0
    # Set to the episode's approximate length on the update where a reported episode ends.
    ended: float | None = None
    # Set on updates that analysed a window, empty otherwise.
    checks: dict[str, Check] = field(default_factory=dict)

    def update(self, sample: Sample) -> Candidate | None:
        """Add a frame. Returns a candidate once per continuous rhythmic episode."""
        config = self.config
        self.ended = None
        self.checks = {}
        self._samples.append(sample)
        while sample.time - self._samples[0].time > config.window_s:
            self._samples.popleft()

        if self._next_check is None:
            self._next_check = sample.time + config.window_s
        if sample.time < self._next_check:
            return None
        self._next_check = sample.time + config.step_s

        self.checks = {
            name: self._check(name)
            for name in sorted({name for s in self._samples for name in s.values})
        }
        channels = {
            name: check.rhythm
            for name, check in self.checks.items()
            if check.rhythm and not check.failed
        }
        if not channels:
            if self._reported:
                if sample.time - self._last_rhythm < config.end_after_s:
                    return None
                self.ended = self._last_rhythm - self._onset
            self._rhythm_since = None
            self._reported = False
            return None
        self._last_rhythm = sample.time

        if self._rhythm_since is None:
            self._rhythm_since = sample.time
            self._onset = self._samples[0].time
        if self._reported or sample.time - self._rhythm_since < config.persist_s:
            return None
        self._reported = True
        return Candidate(self._onset, sample.time, channels)

    def _check(self, name: str) -> Check:
        config = self.config
        tracked = [s for s in self._samples if name in s.values]
        if len(tracked) < config.min_coverage * len(self._samples) or len(tracked) < 8:
            return Check(None, ("min_coverage",))
        times = np.array([s.time for s in tracked])
        if times[-1] - times[0] < config.min_coverage * config.window_s:
            return Check(None, ("min_coverage",))
        rhythm = analyse(times, np.array([s.values[name] for s in tracked]))
        amplitude = "min_face_amplitude" if name in FACE_CHANNELS else "min_limb_amplitude"
        passed = {
            "min_hz": rhythm.frequency_hz >= config.min_hz,
            "max_hz": rhythm.frequency_hz <= config.max_hz,
            "min_rhythmicity": rhythm.rhythmicity >= config.min_rhythmicity,
            amplitude: rhythm.quietest_amplitude >= getattr(config, amplitude),
        }
        return Check(rhythm, tuple(key for key, ok in passed.items() if not ok))
