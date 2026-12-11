from datetime import UTC, datetime
from pathlib import Path

from seizure_detect.alerts import Alert, AlertLog, EpisodeEnd
from seizure_detect.monitor import Summary, monitor
from seizure_detect.signals import Sample
from seizure_detect.synthetic import generate

NOW = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


def run(samples: list[Sample], path: Path) -> tuple[Summary, list[str], AlertLog]:
    said: list[str] = []
    log = AlertLog(path)
    log.prepare()
    summary = monitor(samples, "synthetic", log, said.append, clock=lambda: NOW)
    return summary, said, log


def splice(*moving: tuple[float, float], seconds: float = 30) -> list[Sample]:
    quiet = generate("still", seconds=seconds)
    jerks = generate("jerks", seconds=seconds)
    return [
        j if any(a <= j.time < b for a, b in moving) else q
        for q, j in zip(quiet, jerks, strict=True)
    ]


def test_alert_and_episode_end_are_logged(tmp_path: Path) -> None:
    summary, _, log = run(splice((0, 15)), tmp_path / "alerts.jsonl")
    alert, end = log.read()
    assert summary.alerts == 1
    assert isinstance(alert, Alert) and isinstance(end, EpisodeEnd)
    assert end.alert_id == alert.id
    assert 13 <= end.duration_s <= 16
    assert (NOW - alert.onset).total_seconds() == 6.0
    assert {m.body_part for m in alert.movements} == {"left_wrist", "left_ankle"}
    assert log.path.stat().st_mode & 0o077 == 0


def test_short_pause_does_not_raise_a_second_alert(tmp_path: Path) -> None:
    summary, _, _ = run(splice((0, 12), (13, 25)), tmp_path / "a.jsonl")
    assert summary.alerts == 1


def test_separate_episodes_raise_separate_alerts(tmp_path: Path) -> None:
    summary, _, _ = run(splice((0, 10), (18, 30)), tmp_path / "a.jsonl")
    assert summary.alerts == 2


def test_lost_tracking_is_reported_once_and_recovery_noted(tmp_path: Path) -> None:
    samples = [Sample(s.time, {}) if 2 <= s.time < 12 else s for s in generate("still", seconds=15)]
    _, said, _ = run(samples, tmp_path / "a.jsonl")
    assert len(said) == 2
    assert "NOT MONITORING" in said[0]
    assert said[1] == "Tracking restored."


def test_alert_is_shown_even_if_it_cannot_be_saved(tmp_path: Path) -> None:
    said: list[str] = []
    log = AlertLog(tmp_path / "missing-directory" / "a.jsonl")
    monitor(splice((0, 15)), "synthetic", log, said.append, clock=lambda: NOW)
    assert any("ALERT" in line for line in said)
    assert any("could not write" in line for line in said)
