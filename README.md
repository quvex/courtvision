# courtvision

Recognise NBA half-court offensive play types (pick-and-roll, horns, floppy, isolation, post-up, handoff)
from player tracking data, and render 2D court animations of player movement.

Two data paths feed the same intermediate format, a `Possession` of per-player trajectories in court feet
at a fixed frame rate (see `src/courtvision/schema.py`):

1. **SportVU tracking logs** (public 2015-16 NBA data), used to build and evaluate the classifier.
2. **Broadcast clips** (local, not distributed), used by the computer-vision pipeline (milestone M4+).

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-extras      # creates .venv with Python 3.11, runtime + dev + data deps
uv run pre-commit install # optional: run lint/type checks on every commit
```

## Checks

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy src
uv run pytest
```

## Data

Nothing under `data/` is committed. See "Getting SportVU data" below.
