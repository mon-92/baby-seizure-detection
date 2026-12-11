"""Guards the "nothing leaves this machine" property against dependency upgrades."""

import importlib.util
from pathlib import Path

# Some MediaPipe releases ship a usage logger that uploads to this host.
TELEMETRY_HOST = b"play.googleapis.com"


def test_mediapipe_binaries_contain_no_usage_logger() -> None:
    spec = importlib.util.find_spec("mediapipe")
    assert spec is not None and spec.origin is not None
    package = Path(spec.origin).parent
    binaries = [p for p in package.rglob("*") if p.suffix in {".so", ".pyd", ".dylib"}]
    assert binaries, "no native libraries found, so nothing was checked"
    assert [p.name for p in binaries if TELEMETRY_HOST in p.read_bytes()] == []
