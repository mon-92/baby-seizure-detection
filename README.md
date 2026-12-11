# seizure-detect

A research prototype that watches for rhythmic infant movements, running entirely on a local machine.

> **Not a medical device.** It has not been clinically validated and has never been evaluated
> against real seizure recordings in this form. Do not use it to monitor a child, or in place of
> supervision or medical care.

## Status

This is a from-scratch rebuild of an earlier prototype whose code was lost.

| Part | State |
| --- | --- |
| Stage 1: landmark tracking and rhythm detection | Working, tested on synthetic signals only |
| Structured alerts | Planned |
| Stage 2: local vision-language model verification | Planned |
| Evaluation of false alarms and latency | Planned |

No accuracy or latency figures are claimed until this code can reproduce them.

## How stage 1 works

1. MediaPipe finds body and face landmarks in each frame.
2. Wrist and ankle positions are measured relative to the torso, so carrying or rocking the baby
   mostly cancels out. Eye and mouth opening are measured relative to their width.
3. Over a sliding 4-second window, each signal is checked for movement that is rhythmic
   (0.8 to 5 Hz), large enough, and present in every second.
4. If that continues for 2 more seconds, a candidate is raised (about 6 seconds after onset).

The thresholds are starting values chosen on synthetic signals, not clinical ones.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Python 3.11 to 3.13.

```bash
uv sync
uv run seizure-detect synthetic jerks      # no camera needed
uv run seizure-detect video clip.mp4
uv run seizure-detect camera --index 0
```

The first video or camera run downloads the MediaPipe models into `models/`.

## Privacy

- Frames are processed in memory and never written to disk or uploaded.
- The only intended network use is the one-time model download.
- **MediaPipe is pinned to 0.10.33.** Version 1.3.0 attempts to contact `play.googleapis.com`
  while processing video, to report usage metrics. `tests/test_privacy.py` fails if an upgrade
  brings that endpoint back.
- Recordings, images, model files and logs are excluded from git.

## Known limitations

- Outside movement, such as rhythmic patting, looks the same as jerking to stage 1.
- MediaPipe's models are not designed specifically for infants, and tracking quality on them
  has not been measured. Swaddling or a hidden torso stops limb tracking.
- A face that is small in the frame, as in a full-body view, may not be tracked.
- Seizures without rhythmic movement are not detected.

## Development

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
```

## Licence

MIT
