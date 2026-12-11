"""Run samples through the detector, raising alerts and reporting loss of tracking."""

import sys
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import datetime

from .alerts import Alert, AlertLog, EpisodeEnd, Source, build_alert, describe
from .detector import Check, Detector, DetectorConfig
from .signals import LIMB_CHANNELS, Sample

TRACKING_LOST_S = 5.0


@dataclass
class Summary:
    frames: int = 0
    tracked: int = 0
    alerts: int = 0


def _clock() -> datetime:
    return datetime.now().astimezone()


def _explain(time: float, checks: dict[str, Check]) -> str:
    lines = [f"--- t={time:.1f}s  {'channel':<12}{'Hz':>5}{'rhythm':>8}{'quietest':>10}  result"]
    for name, check in checks.items():
        r = check.rhythm
        numbers = (
            f"{r.frequency_hz:>5.1f}{r.rhythmicity:>8.2f}{r.quietest_amplitude:>10.3f}"
            if r
            else f"{'-':>5}{'-':>8}{'-':>10}"
        )
        result = "fails " + ", ".join(check.failed) if check.failed else "RHYTHMIC"
        lines.append(f"            {name:<12}{numbers}  {result}")
    return "\n".join(lines)


def monitor(
    samples: Iterable[Sample],
    source: Source,
    log: AlertLog,
    say: Callable[[str], None],
    clock: Callable[[], datetime] = _clock,
    config: DetectorConfig | None = None,
    explain: bool = False,
) -> Summary:
    config = config or DetectorConfig()
    detector = Detector(config)
    summary = Summary()
    alert: Alert | None = None
    last_tracked: float | None = None
    warned = False

    def save(record: Alert | EpisodeEnd) -> None:
        try:
            log.append(record)
        except OSError as error:
            say(f"WARNING: could not write to the alert log: {error}")

    for sample in samples:
        summary.frames += 1
        if last_tracked is None:
            last_tracked = sample.time

        if any(name in sample.values for name in LIMB_CHANNELS):
            summary.tracked += 1
            last_tracked = sample.time
            if warned:
                say("Tracking restored.")
                warned = False
        elif not warned and sample.time - last_tracked >= TRACKING_LOST_S:
            say("WARNING: NOT MONITORING. No body is being tracked; check camera and position.")
            warned = True

        candidate = detector.update(sample)
        if explain and detector.checks:
            say(_explain(sample.time, detector.checks))
        if candidate:
            alert = build_alert(candidate, source, clock(), asdict(config))
            summary.alerts += 1
            # Tell people first: a failing disk must not delay or swallow an alert.
            say(("\a" if sys.stdout.isatty() else "") + describe(alert))
            save(alert)
        if alert and detector.ended is not None:
            duration = round(detector.ended, 1)
            say(f"Movement for alert {alert.id} stopped after about {duration:.0f} s.")
            save(EpisodeEnd(alert_id=alert.id, duration_s=duration))
            alert = None

    return summary
