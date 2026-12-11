"""Command line entry point."""

import argparse
import json
import time
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .detector import Detector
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
                break
            at = time.monotonic() - started if live else frame_number / fps
            frame_number += 1
            yield tracker.process(np.asarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), at)
    finally:
        capture.release()
        tracker.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Research prototype. NOT a medical device; do not rely on it for safety."
    )
    parser.add_argument("--models", type=Path, default=Path("models"))
    sources = parser.add_subparsers(dest="source", required=True)
    sources.add_parser("synthetic").add_argument("scenario", choices=SCENARIOS)
    sources.add_parser("video").add_argument("path", type=Path)
    sources.add_parser("camera").add_argument("--index", type=int, default=0)
    args = parser.parse_args(argv)

    if args.source == "synthetic":
        samples = generate(args.scenario)
    elif args.source == "video":
        samples = _video_samples(str(args.path), args.models)
    else:
        samples = _video_samples(args.index, args.models)

    detector = Detector()
    frames = tracked = candidates = 0
    try:
        for sample in samples:
            frames += 1
            tracked += bool(sample.values)
            if candidate := detector.update(sample):
                candidates += 1
                print(json.dumps(asdict(candidate)), flush=True)
    except KeyboardInterrupt:
        pass
    print(f"{frames} frames, {tracked} with tracking, {candidates} candidate(s)")
