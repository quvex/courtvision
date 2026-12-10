# Decisions log

Format: date, decision, why, alternatives. Entries marked **Decision made overnight, please review**
were taken without you during the 2026-12-10 overnight session.

## 2026-12-10: Minimal dependencies for M0/M1
- **Decision:** runtime deps are numpy, matplotlib, pyyaml only; `py7zr` is an optional `data` extra.
  OpenCV / ultralytics / supervision / torch are added at M4 when first needed.
- **Why:** faster installs and CI, smaller lock file, fewer mypy stubs to fight.
- **Alternatives:** add the whole stack now (pandas/polars too).

## 2026-12-10: Coordinate normalisation (Decision made overnight, please review)
- **Decision:** every `Possession` is mirrored so the offense attacks the left basket at
  (5.25, 25) ft. Half-court possessions therefore live in x ∈ [0, 47].
- **Why:** features (distance to basket, side of floor) and plots become direction-independent.
- **Alternatives:** keep raw coordinates and store attack direction as a flag.

## 2026-12-10: Pre-commit uses local hooks
- **Decision:** hooks call `uv run ruff/mypy` instead of pulling hook repos.
- **Why:** one source of tool versions (`uv.lock`); no network needed on commit.
