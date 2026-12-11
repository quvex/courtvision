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

### Data report

```bash
uv run courtvision data-report   # -> docs/data_report.md: kept / dropped possessions per game and reason
```

### M2: label possessions

Read `docs/labelling_guide.md` first. Then:

```bash
uv run courtvision label         # opens the labelling window (config: configs/m2_labels.yaml)
uv run courtvision rule-label    # rule-based labels (Baseline 0) -> data/labels/rule_labels.csv
uv run courtvision label-stats   # label counts, unsure rate, note tags, recheck consistency,
                                 # agreement with the rules
```

| Key | Action |
|---|---|
| `1`-`6` | pick-and-roll, isolation, post-up, handoff, off-ball screen, other (saves and moves on) |
| `u` | toggle "unsure" for this label |
| `t` | type a note (Enter saves, Esc cancels); tags: `pop`, `spain`, `fake-dho`, `closeout` |
| `space` / `←` `→` (`shift` = 10) | play/pause / step frames |
| `[` `]` / `r` | speed 0.5x, 1x, 2x / replay |
| `n` / `b` | skip (it comes back next session) / back to the previous possession |
| `h` | toggle the ball-handler ring (handler detection can be wrong) |
| `q` | quit; every label is already saved |

- Labels are appended to `data/labels/labels.csv` (`possession_id, label, unsure, kind, timestamp,
  note`) after every key press, so quitting never loses work. Relabelling appends a new row; the
  latest one counts.
- The order is shuffled across games with a fixed seed and saved in `data/labels/order.json`.
- After each answer, the rule labeller's label and reason flash for about 1 s (never before you
  answer); it is stored in the `rule_label` column.
- After every 100 labels, 10 earlier possessions (not among the 50 most recent) come back
  without your earlier label, as a consistency check (`kind = recheck`).
