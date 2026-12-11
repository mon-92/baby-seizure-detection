"""Command line entry point."""

import argparse
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from . import settings
from .alerts import Alert, AlertLog, EpisodeEnd
from .monitor import monitor
from .signals import Sample
from .synthetic import SCENARIOS, generate


def _video_samples(source: str | int, model_dir: Path) -> Iterator[Sample]:
    import cv2

    from .landmarks import Tracker

    tracker = Tracker(model_dir)
    capture = cv2.VideoCapture(source)
    try:
        if not capture.isOpened():
            raise SystemExit(f"Could not open video source {source!r}")
        live = isinstance(source, int)
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        started = time.monotonic()
        frame_number = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                if live:
                    raise SystemExit("\aERROR: NOT MONITORING. The camera stopped sending frames.")
                break
            at = time.monotonic() - started if live else frame_number / fps
            frame_number += 1
            yield tracker.process(np.asarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), at)
    finally:
        capture.release()
        tracker.close()


def _list_alerts(log: AlertLog) -> None:
    records = log.read()
    durations = {r.alert_id: r.duration_s for r in records if isinstance(r, EpisodeEnd)}
    alerts = [r for r in records if isinstance(r, Alert)]
    for alert in alerts:
        parts = ", ".join(m.body_part.replace("_", " ") for m in alert.movements)
        lasted = f"{durations[alert.id]:.0f} s" if alert.id in durations else "end not recorded"
        print(f"{alert.onset:%Y-%m-%d %H:%M:%S}  {alert.id}  {alert.source}  {lasted}  {parts}")
    print(f"{len(alerts)} alert(s) in {log.path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Research prototype. NOT a medical device; do not rely on it for safety."
    )
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--tuning", type=Path, default=Path("tuning.json"))
    parser.add_argument("--log", type=Path, default=Path("alerts/alerts.jsonl"))
    sources = parser.add_subparsers(dest="source", required=True)
    explained = argparse.ArgumentParser(add_help=False)
    explained.add_argument(
        "--explain", action="store_true", help="show why each body part passes or fails"
    )
    synthetic = sources.add_parser("synthetic", parents=[explained])
    synthetic.add_argument("scenario", choices=SCENARIOS)
    sources.add_parser("video", parents=[explained]).add_argument("path", type=Path)
    camera = sources.add_parser("camera", parents=[explained])
    camera.add_argument("--index", type=int, default=0)
    sources.add_parser("params", help="show tunable parameters")
    setter = sources.add_parser("set", help="change a parameter")
    setter.add_argument("name", choices=settings.PARAMETERS)
    setter.add_argument("value", type=float)
    resetter = sources.add_parser("reset", help="restore defaults (all, or one parameter)")
    resetter.add_argument("name", nargs="?", choices=settings.PARAMETERS)
    sources.add_parser("alerts", help="list saved alerts")
    args = parser.parse_args(argv)

    if args.source == "alerts":
        _list_alerts(AlertLog(args.log))
        return
    try:
        if args.source == "set":
            settings.set_value(args.tuning, args.name, args.value)
        elif args.source == "reset":
            settings.reset(args.tuning, args.name)
        config = settings.load(args.tuning)
    except ValueError as error:
        raise SystemExit(f"Not accepted: {error}") from error
    if args.source in ("params", "set", "reset"):
        print(settings.table(config))
        return

    if args.source == "synthetic":
        samples = generate(args.scenario)
    elif args.source == "video":
        samples = _video_samples(str(args.path), args.models)
    else:
        samples = _video_samples(args.index, args.models)

    log = AlertLog(args.log)
    log.prepare()
    print("Research prototype, NOT a medical device. It does not replace watching the infant.")
    print(f"Alerts are saved to {args.log.resolve()}. Press Ctrl+C to stop.", flush=True)
    try:
        summary = monitor(
            samples,
            args.source,
            log,
            lambda text: print(text, flush=True),
            config=config,
            explain=args.explain,
        )
    except KeyboardInterrupt:
        print("Stopped by user. NOT MONITORING.")
        return
    print(
        f"Finished: {summary.frames} frames, {summary.tracked} with body tracking, "
        f"{summary.alerts} alert(s)."
    )
