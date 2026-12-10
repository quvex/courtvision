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

## 2026-12-10: Half-court possession definition (Decision made overnight, please review)
- **Decision:** a possession is a maximal run of 25 Hz frames where (a) there is exactly one
  ball and 5 v 5 players, (b) the game clock is running, (c) the ball and all 10 players are on
  the same side of half court (x < 47 or x > 47), and (d) none of these happen: period change,
  a gap of more than 200 ms in the wall clock, a shot-clock increase of more than 1 s (reset),
  or a lineup change. Runs shorter than 5 s are dropped.
- **Why:** this uses geometry and clocks only, with no play-by-play join, so it's simple to test.
  On 2 games it gives 156 and 178 possessions of 5-28 s (median about 9 s).
- **Known effects:** the first seconds of a possession, while players are still crossing half
  court, are cut. A long offensive-rebound possession is split at the shot-clock reset. The tail
  can include a defensive rebound until the reset happens.
- **Alternatives:** join the play-by-play (`EVENTMSGTYPE`) to get exact possession boundaries
  and outcomes. That's more exact and needs another data source.

## 2026-12-10: Offense assignment (Decision made overnight, please review)
- **Decision:** offense = the team of the player nearest the ball in the majority of frames.
- **Why:** simple and it works. In 332/334 spans the offense attacks the same basket as the
  rest of that team's possessions in the same half (`direction_inconsistent` in `summary.json`).
- **Alternatives:** use the half's attack direction directly (needs a majority vote per half
  first), or use play-by-play.

## 2026-12-10: Moment deduplication on wall-clock time
- **Decision:** dedupe moments on `(period, unix_ms)`, not `(period, game_clock)`.
- **Why:** SportVU events overlap (each moment appears about 3x). `game_clock` repeats while the
  clock is stopped, so deduping on it would merge distinct dead-ball frames (80k vs 70k frames).

## 2026-12-10: Right-side possessions are rotated, not mirrored (Decision made overnight, please review)
- **Decision:** possessions attacking the x=94 basket are rotated 180 degrees (x -> 94-x,
  y -> 50-y).
- **Why:** a rotation keeps the offense's left and right wings consistent (relevant for
  handedness and strong/weak side). Mirroring only x would swap them.

## 2026-12-10: Output frame rate 25 Hz
- **Decision:** keep SportVU's native 25 Hz as the `Possession.fps` default, configurable via
  `SegmentConfig.fps`. Resampling uses linear interpolation on wall-clock time.
- **Alternatives:** downsample to 5-10 Hz for speed. Easy to change later per experiment.

## 2026-12-10: Experiment outputs
- **Decision:** `experiments/<date>-<name>/` commits `config.yaml` and `summary.json`. PNGs are
  gitignored. The M1 runner is a CLI command (`courtvision plot-possessions`) rather than a
  separate `scripts/` file, so there's a single tested entry point inside the package.

## 2026-12-10: M3 feature definitions (Decision made overnight, please review)
- **Ball handler:** the offensive player nearest the ball, if within 4 ft (2D) and the ball is
  below 9 ft. Otherwise there's no handler (pass or shot in flight). Handler changes are
  debounced: runs shorter than 0.2 s are ignored, and the same handler returning after a gap
  is merged.
- **Screen-like close approach:** an off-ball offensive player within 4 ft of the ball handler
  for at least 0.3 s. This ignores defenders, so it catches handoffs and some post entries too.
  On game 0021500492, 44% of possessions have at least one (4 ft). That rises to 58% / 69% / 84%
  at 5 / 6 / 8 ft. All thresholds are function parameters, to be tuned against your labels in M3.
- **Speed:** central-difference velocities at 25 Hz with no smoothing. "Fast" is above 10 ft/s.
- **Spacing:** mean pairwise offensive distance, convex hull area (own monotone-chain
  implementation, no scipy dependency), mean and min distance to the basket. All averaged
  over frames.
- **Alternatives:** smooth positions (Savitzky-Golay) before differentiating; define screens
  with the handler's defender (screener between handler-defender and handler).
