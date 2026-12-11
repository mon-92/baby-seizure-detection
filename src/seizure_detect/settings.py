"""Tunable parameters: defaults, safe ranges and the local file that overrides them."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .detector import DetectorConfig


@dataclass(frozen=True)
class Parameter:
    low: float
    high: float
    unit: str
    raising_it: str


PARAMETERS = {
    "window_s": Parameter(2, 15, "s", "finer frequency, slower to alert"),
    "step_s": Parameter(0.1, 2, "s", "checks less often"),
    "persist_s": Parameter(0, 30, "s", "fewer brief false alerts, later alerts"),
    "min_hz": Parameter(0.5, 5, "Hz", "ignores slower movement"),
    "max_hz": Parameter(1, 12, "Hz", "includes faster tremor"),
    "min_rhythmicity": Parameter(0.2, 0.95, "0-1", "demands more regular movement"),
    "min_limb_amplitude": Parameter(0.005, 0.5, "torso", "ignores smaller limb movement"),
    "min_face_amplitude": Parameter(0.002, 0.3, "ratio", "ignores smaller face movement"),
    "min_coverage": Parameter(0.5, 1, "0-1", "demands steadier tracking"),
    "end_after_s": Parameter(0, 30, "s", "merges episodes across longer pauses"),
}

DEFAULTS: dict[str, float] = asdict(DetectorConfig())


def load(path: Path) -> DetectorConfig:
    """Defaults plus any overrides in `path`. Raises ValueError if they are not usable."""
    overrides = _read(path)
    values = DEFAULTS | overrides
    for name, value in values.items():
        if name not in PARAMETERS:
            raise ValueError(f"unknown parameter {name!r}")
        parameter = PARAMETERS[name]
        if not parameter.low <= value <= parameter.high:
            raise ValueError(f"{name} must be between {parameter.low:g} and {parameter.high:g}")
    if values["min_hz"] >= values["max_hz"]:
        raise ValueError("min_hz must be below max_hz")
    if values["step_s"] > values["window_s"]:
        raise ValueError("step_s must not exceed window_s")
    return DetectorConfig(**values)


def set_value(path: Path, name: str, value: float) -> None:
    previous = path.read_text() if path.exists() else None
    _write(path, _read(path) | {name: value})
    try:
        load(path)
    except ValueError:
        if previous is None:
            path.unlink()
        else:
            path.write_text(previous)
        raise


def reset(path: Path, name: str | None = None) -> None:
    if name is None:
        path.unlink(missing_ok=True)
        return
    if name not in PARAMETERS:
        raise ValueError(f"unknown parameter {name!r}")
    _write(path, {k: v for k, v in _read(path).items() if k != name})


def table(config: DetectorConfig) -> str:
    rows = [f"{'name':<20}{'value':>8}{'default':>9}  {'unit':<6} raising it"]
    for name, value in asdict(config).items():
        parameter = PARAMETERS[name]
        mark = "*" if value != DEFAULTS[name] else " "
        rows.append(
            f"{name:<20}{value:>7g}{mark}{DEFAULTS[name]:>9g}  "
            f"{parameter.unit:<6} {parameter.raising_it}"
        )
    return "\n".join([*rows, "* = changed from default"])


def _read(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or not all(isinstance(v, int | float) for v in data.values()):
        raise ValueError(f"{path} must hold a JSON object of numbers")
    return data


def _write(path: Path, values: dict[str, float]) -> None:
    path.write_text(json.dumps(values, indent=2) + "\n")
