from pathlib import Path

import pytest

from seizure_detect import settings
from seizure_detect.alerts import AlertLog
from seizure_detect.cli import main
from seizure_detect.detector import Detector
from seizure_detect.synthetic import generate


def test_every_detector_parameter_is_tunable() -> None:
    assert set(settings.PARAMETERS) == set(settings.DEFAULTS)


def test_set_and_reset(tmp_path: Path) -> None:
    path = tmp_path / "tuning.json"
    settings.set_value(path, "persist_s", 5)
    settings.set_value(path, "max_hz", 6)
    assert (settings.load(path).persist_s, settings.load(path).max_hz) == (5, 6)
    settings.reset(path, "persist_s")
    assert (settings.load(path).persist_s, settings.load(path).max_hz) == (2, 6)
    settings.reset(path)
    assert not path.exists()


@pytest.mark.parametrize(
    ("name", "value"), [("window_s", 100.0), ("min_hz", 5.0), ("nonsense", 1.0)]
)
def test_bad_values_are_rejected_and_leave_the_file_alone(
    tmp_path: Path, name: str, value: float
) -> None:
    path = tmp_path / "tuning.json"
    settings.set_value(path, "max_hz", 4)
    before = path.read_text()
    with pytest.raises(ValueError):
        settings.set_value(path, name, value)
    assert path.read_text() == before


def test_tuning_changes_detection_and_is_recorded(tmp_path: Path) -> None:
    files = ["--tuning", str(tmp_path / "t.json"), "--log", str(tmp_path / "a.jsonl")]
    main([*files, "set", "min_limb_amplitude", "0.3"])
    main([*files, "synthetic", "jerks"])
    assert AlertLog(tmp_path / "a.jsonl").read() == []
    main([*files, "reset"])
    main([*files, "synthetic", "jerks"])
    [alert] = AlertLog(tmp_path / "a.jsonl").read()
    assert alert.settings["min_limb_amplitude"] == 0.04  # type: ignore[union-attr]


def test_checks_name_the_failed_parameter() -> None:
    detector = Detector()
    for sample in generate("jitter", seconds=5):
        detector.update(sample)
        if detector.checks:
            break
    assert detector.checks["left_wrist"].failed == ("max_hz",)
