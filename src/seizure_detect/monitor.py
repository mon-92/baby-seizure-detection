"""Run samples through the detector, raising alerts and reporting loss of tracking."""

import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime

from .alerts import Alert, AlertLog, EpisodeEnd, Source, build_alert, describe
from .detector import Detector
from .signals import LIMB_CHANNELS, Sample

TRACKING_LOST_S = 5.0


@dataclass
class Summary:
    frames: int = 0
    tracked: int = 0
    alerts: int = 0


def _clock() -> datetime:
    return datetime.now().astimezone()


def monitor(
    samples: Iterable[Sample],
    source: Source,
    log: AlertLog,
    say: Callable[[str], None],
    clock: Callable[[], datetime] = _clock,
) -> Summary:
    detector = Detector()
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
        if candidate:
            alert = build_alert(candidate, source, clock())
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
