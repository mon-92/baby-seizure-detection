"""Structured alert records. They hold movement measurements only: no images, names or paths."""

import os
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .detector import Candidate

Source = Literal["camera", "video", "synthetic"]
Verification = Literal["not_run", "confirmed", "rejected", "unsure", "unavailable"]


class Movement(BaseModel):
    model_config = ConfigDict(frozen=True)

    body_part: str
    frequency_hz: float
    amplitude: float


class Alert(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: Literal[1] = 1
    kind: Literal["alert"] = "alert"
    id: str
    source: Source
    onset: datetime
    raised: datetime
    movements: list[Movement]
    verification: Verification = "not_run"
    # Parameter values in force, so alerts stay comparable after tuning.
    settings: dict[str, float] = {}


class EpisodeEnd(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: Literal[1] = 1
    kind: Literal["episode_end"] = "episode_end"
    alert_id: str
    duration_s: float  # approximate


def build_alert(
    candidate: Candidate, source: Source, now: datetime, settings: dict[str, float]
) -> Alert:
    return Alert(
        id=uuid.uuid4().hex[:8],
        source=source,
        onset=now - timedelta(seconds=candidate.detected - candidate.start),
        raised=now,
        settings=settings,
        movements=[
            Movement(
                body_part=name,
                frequency_hz=round(rhythm.frequency_hz, 2),
                amplitude=round(rhythm.amplitude, 3),
            )
            for name, rhythm in candidate.channels.items()
        ],
    )


def describe(alert: Alert) -> str:
    parts = ", ".join(
        f"{m.body_part.replace('_', ' ')} {m.frequency_hz:.1f} Hz" for m in alert.movements
    )
    seconds = (alert.raised - alert.onset).total_seconds()
    return (
        f"ALERT {alert.id} at {alert.raised:%H:%M:%S}: rhythmic movement for {seconds:.0f} s "
        f"({parts}). Check the infant."
    )


class AlertLog:
    """Append-only JSON lines file, readable by the current user only."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def prepare(self) -> None:
        """Create the file now, so a bad location fails before monitoring starts."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        os.close(os.open(self.path, os.O_WRONLY | os.O_CREAT, 0o600))

    def append(self, record: Alert | EpisodeEnd) -> None:
        with self.path.open("a", encoding="utf-8") as file:
            file.write(record.model_dump_json() + "\n")
            file.flush()
            os.fsync(file.fileno())

    def read(self) -> list[Alert | EpisodeEnd]:
        if not self.path.exists():
            return []
        records: list[Alert | EpisodeEnd] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            model = EpisodeEnd if '"kind":"episode_end"' in line else Alert
            records.append(model.model_validate_json(line))
        return records
