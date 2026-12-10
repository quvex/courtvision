# Progress log

## Log (overnight 2026-12-10, branch `overnight-m0-m1`)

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
