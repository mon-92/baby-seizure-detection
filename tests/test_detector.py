import numpy as np
import pytest

from seizure_detect.detector import Candidate, Detector
from seizure_detect.features import analyse
from seizure_detect.signals import Sample
from seizure_detect.synthetic import generate


def run(samples: list[Sample]) -> list[Candidate]:
    detector = Detector()
    return [candidate for s in samples if (candidate := detector.update(s))]


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("scenario", ["still", "fidget", "jitter"])
def test_non_rhythmic_or_out_of_band_movement_is_ignored(scenario: str, seed: int) -> None:
    assert run(list(generate(scenario, seed=seed))) == []


@pytest.mark.parametrize("seed", range(10))
def test_sustained_jerks_raise_one_candidate(seed: int) -> None:
    [candidate] = run(list(generate("jerks", seed=seed)))
    assert set(candidate.channels) == {"left_wrist", "left_ankle"}
    assert candidate.channels["left_wrist"].frequency_hz == pytest.approx(2.0, abs=0.3)
    assert candidate.start < 0.5
    assert candidate.detected <= 6.5


def test_patting_is_a_known_stage_one_false_positive() -> None:
    assert len(run(list(generate("patting")))) == 1


@pytest.mark.parametrize("length", [1.5, 3.0, 4.5])
def test_brief_rhythm_does_not_persist_long_enough(length: float) -> None:
    quiet = list(generate("still", seconds=20))
    burst = list(generate("jerks", seconds=20))
    mixed = [b if 6 <= b.time < 6 + length else q for q, b in zip(quiet, burst, strict=True)]
    assert run(mixed) == []


def test_candidate_survives_dropped_frames() -> None:
    samples = list(generate("jerks"))
    assert len(run([s for i, s in enumerate(samples) if i % 10])) == 1


def test_untracked_limbs_are_skipped() -> None:
    samples = [Sample(s.time, {}) for s in generate("jerks")]
    assert run(samples) == []


def test_analyse_removes_steady_drift() -> None:
    times = np.arange(0, 4, 1 / 30)
    values = (0.5 * times + 0.1 * np.sin(2 * np.pi * 3 * times))[:, None]
    rhythm = analyse(times, values)
    assert rhythm.frequency_hz == pytest.approx(3.0, abs=0.3)
    assert rhythm.amplitude == pytest.approx(0.1 / np.sqrt(2), rel=0.1)
