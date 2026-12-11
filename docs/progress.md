# Progress log

## Morning summary (overnight 2026-12-10, finished 23:59)

**All three items are done.** They're on the local branch `overnight-m0-m1` (not
pushed). Every commit passed ruff format, ruff check, mypy --strict and pytest.

| Item | Status |
|---|---|
| M0 skeleton (uv, ruff, mypy, pytest, pre-commit, CI, README, `schema.py`) | Done |
| M1 download, SportVU loader, half-court segmenter, 10 plots | Done: 334 possessions from 2 games |
| M3 features (speeds, spacing, ball handler changes, screen-like approaches) | Done, no models trained |
| M2 labelling, model training | Not started, as instructed |

**Final check output:** 66 tests pass, 95% line coverage. `download.py` (46%) and `cli.py` (69%)
are the uncovered parts: network and argument wiring, which I exercised manually.

**Skipped / not done**
- Nothing was skipped for getting stuck.
- CI workflow is written but has **never run**, because I didn't push. Check it on your first push.
- I didn't install the git pre-commit hook (`uv run pre-commit install`). That's your choice.
- `CLAUDE.md` is still untracked. Commit it if you want it in the repo.

**Please review (decisions made overnight, all in `docs/decisions.md`)**
1. Possession definition: geometry + clocks, no play-by-play, minimum 5 s.
2. Offense = team nearest the ball most often. It agrees with the attack direction in 332/334.
3. Right-side possessions are rotated 180 degrees (not mirrored) to attack the left basket.
4. Feature thresholds: handler radius 4 ft, screen distance 4 ft and 0.3 s.

**Open questions for you**
- Should possession boundaries come from the play-by-play (`EVENTMSGTYPE`) instead of geometry?
  That's more exact and gives outcomes (made/missed/turnover), but it's another download and join.
- Possession tails sometimes include a defensive rebound and the first steps of transition,
  before the shot clock resets (e.g. `possession_04.png`, a defender leaks to half court).
  Should the possession be trimmed at the shot (ball above about 10 ft heading to the rim)?
- Screen proxy: is "teammate within 4 ft of the ball handler" a reasonable first definition,
  or should M3 also require the handler's defender to be nearby?
- About 6 play types: which ones exactly? This decides the M2 label set.

**Commands to check my work**
```bash
git switch overnight-m0-m1 && git log --oneline
uv sync --all-extras --locked
uv run ruff format --check . && uv run ruff check . && uv run mypy src && uv run pytest -q
uv run pre-commit run --all-files
# data is already in data/raw/sportvu/; to re-download:
uv run courtvision download-sportvu --game 01.01.2016.CHA.at.TOR --game 01.02.2016.DEN.at.GSW
uv run courtvision plot-possessions --config configs/m1_plots.yaml
open experiments/2026-12-10-m1-plots/
```
(If you run the plot command on another day, it writes to a new `<date>-m1-plots` folder.)

## Log
- 23:47 **M0 done:** pyproject/uv/ruff/mypy/pytest, pre-commit (local hooks) + CI workflow,
  `schema.py` with tests. All checks green.
  - I left `CLAUDE.md` untracked on purpose. Commit it yourself if you want it in history.
  - The first `data/` ignore pattern also hid `src/courtvision/data/` and was fixed in
    `fix: only ignore top-level data/`. Because of a failed `git add`, that fix commit also
    contains the `pyproject.toml` pytest tweak and the `download-sportvu` CLI wiring. Each
    commit is still green. I didn't rewrite history.
- **M1 done:**
  - Downloaded 2 games (CHA@TOR 2016-01-01 = `0021500492`, DEN@GSW 2016-01-02 = `0021500504`)
    into `data/raw/sportvu/` (gitignored).
  - `data/sportvu.py`: parser with dedupe, half-court segmentation, offense assignment,
    rotation to attack left, resampling. 14 unit tests on synthetic games.
  - `viz/court.py`: half court + possession plot. `viz/possession_plots.py`: the M1 experiment.
  - Result: 334 possessions from 2 games (156 + 178), durations 5-28 s, median about 9 s.
    2/334 have an offense direction that disagrees with the rest of their half.
  - Plots: `experiments/2026-12-10-m1-plots/possession_00..09.png`. I looked at 3 of them and
    they show plausible half-court sets.
- **M3 features done** (`src/courtvision/features/`): `kinematics.py`, `spacing.py`,
  `ball.py`, `screens.py`, and `extract_features()` (16 features). 19 unit tests on 2-10 frame
  hand-made fixtures. On 156 real possessions everything is finite, and extraction takes
  about 3 s for one game.
  Medians: offense speed 5.2 ft/s, hull area 523 sq ft, 2 handler changes, 0 close approaches
  (see the threshold sweep in decisions.md).
- Final verification: `uv sync --locked`, format, lint, mypy and pytest (66 passed, 95% coverage)
  and `pre-commit run --all-files` all pass.

## 2026-12-11: review follow-ups (branch `m2-labelling`)
- Items 6-9 answered (see the plan summary in the conversation). Plots of 492/3, 504/134 and
  504/120 on the old segmenter: `uv run courtvision plot-possessions --config configs/m1_checks.yaml`.
- `fix(data)`: shot-clock resets across NaN values are now detected (504 Q4 8:50).
- PBP download, parser and segmenter. `configs/m1_plots.yaml` now uses PBP boundaries:
  237 possessions, 0 direction inconsistencies, 1 offense-vote disagreement.
- Added SAS@DET `0021500570` and OKC@HOU `0021500049`: 108 + 129 + 111 + 91 = 439 possessions.
  All splits are grouped by game from now on.
- B4: transition metrics logged in `summary.json`. The proposed flag catches 0/439, because the 5 s
  minimum already removes transition. I recommend no extra filter.
- B5: light-to-dark paths, full court when there are backcourt frames, axes no longer clip.
- `fix(features)`: features use only the half-court part of each possession.
- B6: continuous screen features. 18 features, all finite on 439 possessions, about 10 s to extract.
- Drop report: `docs/data_report.md` (`courtvision data-report`). We keep 439/1026 candidates (42.8%).
- Labelling guide agreed (5 edge cases decided, note tags `pop`, `spain`, `fake-dho`, `closeout`).
- **M2 tool done:** `courtvision label` and `courtvision label-stats`. Simulated end to end on the
  439 real possessions: 105 labels, a recheck block after 100 (excluding the 50 most recent),
  quit and resume mid-block. **Not yet tried interactively in the macOS window**; that needs a
  human at the keyboard.
- **Rule-based auto-labeller (Baseline 0):** `courtvision rule-label`. On 439 possessions it gives
  pick-and-roll 160, other 188, off-ball screen 35, isolation 30, post-up 21, handoff 5. It
  flashes after each answer in the labelling tool and is compared in `label-stats`.
