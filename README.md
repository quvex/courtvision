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

Nothing under `data/` is committed.

### Getting SportVU data

The 2015-16 SportVU logs are mirrored on GitHub at
[linouk23/NBA-Player-Movements](https://github.com/linouk23/NBA-Player-Movements)
(`data/2016.NBA.Raw.SportVU.Game.Logs/`, 636 games, about 6 MB `.7z` each and about 100 MB
JSON once extracted). A few archives in the mirror are empty (e.g. `01.14.2016.CLE.at.SAS`).
Download and extract a game by its file name:

```bash
uv run courtvision download-sportvu --game 01.01.2016.CHA.at.TOR --game 01.02.2016.DEN.at.GSW \
  --game 01.12.2016.SAS.at.DET --game 11.02.2015.OKC.at.HOU
# -> data/raw/sportvu/{0021500492,0021500504,0021500570,0021500049}.json
```

### Getting play-by-play

Possession boundaries (shot, turnover, foul) and offense come from the NBA play-by-play for the
same games, mirrored at
[sealneaward/nba-movement-data](https://github.com/sealneaward/nba-movement-data)
(`data/events/<game_id>.csv`, about 80 KB each):

```bash
uv run courtvision download-pbp --game-id 0021500492 --game-id 0021500504 \
  --game-id 0021500570 --game-id 0021500049
# -> data/raw/pbp/<game_id>.csv
```

### M1: segment possessions and plot a sample

```bash
uv run courtvision plot-possessions --config configs/m1_plots.yaml
# -> experiments/<date>-m1-plots/{config.yaml, summary.json, possession_XX.png}
```

PNGs are gitignored. The config and summary are committed, so the run is reproducible.
