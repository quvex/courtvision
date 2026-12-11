# Decisions log

Format: date, decision, why, alternatives. Entries marked **Decision made overnight, please review**
were taken without you during the 2026-12-10 overnight session.

## 2026-12-10: Minimal dependencies for M0/M1
- **Decision:** runtime deps are numpy, matplotlib, pyyaml only; `py7zr` is an optional `data` extra.
  OpenCV / ultralytics / supervision / torch are added at M4 when first needed.
- **Why:** faster installs and CI, smaller lock file, fewer mypy stubs to fight.
- **Alternatives:** add the whole stack now (pandas/polars too).

## 2026-12-10: Coordinate normalisation (approved 2026-12-11)
- **Decision:** every `Possession` is normalised (rotated, see below) so the offense attacks the
  left basket at (5.25, 25) ft. Half-court frames therefore live in x ∈ [0, 47].
- **Why:** features (distance to basket, side of floor) and plots become direction-independent.
- **Alternatives:** keep raw coordinates and store attack direction as a flag.

## 2026-12-10: Pre-commit uses local hooks
- **Decision:** hooks call `uv run ruff/mypy` instead of pulling hook repos.
- **Why:** one source of tool versions (`uv.lock`); no network needed on commit.

## 2026-12-10: Half-court possession definition (superseded 2026-12-11, see play-by-play boundaries)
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

## 2026-12-10: Offense assignment (superseded 2026-12-11: offense now comes from play-by-play)
- **Decision:** offense = the team of the player nearest the ball in the majority of frames.
- **Why:** simple and it works. In 332/334 spans the offense attacks the same basket as the
  rest of that team's possessions in the same half (`direction_inconsistent` in `summary.json`).
- **Alternatives:** use the half's attack direction directly (needs a majority vote per half
  first), or use play-by-play.

## 2026-12-10: Moment deduplication on wall-clock time
- **Decision:** dedupe moments on `(period, unix_ms)`, not `(period, game_clock)`.
- **Why:** SportVU events overlap (each moment appears about 3x). `game_clock` repeats while the
  clock is stopped, so deduping on it would merge distinct dead-ball frames (80k vs 70k frames).

## 2026-12-10: Right-side possessions are rotated, not mirrored (approved 2026-12-11)
- **Decision:** possessions attacking the x=94 basket are rotated 180 degrees (x -> 94-x,
  y -> 50-y).
- **Why:** a rotation keeps the offense's left and right wings consistent (relevant for
  handedness and strong/weak side). Mirroring only x would swap them.

## 2026-12-10: Output frame rate 25 Hz
- **Decision:** keep SportVU's native 25 Hz as the `Possession.fps` default, configurable via
  `SegmentConfig.fps`. Resampling uses linear interpolation on wall-clock time.
- **Alternatives:** downsample to 5-10 Hz for speed. Easy to change later per experiment.

## 2026-12-10: Experiment outputs (updated 2026-12-11)
- **Decision:** `experiments/<date>-<name>/` holds `config.yaml`, `summary.json` and PNGs. Since
  2026-12-11 the whole `experiments/` folder is gitignored (`chore: ignore experiments output`);
  configs under `configs/` plus the seed are what make a run reproducible. The M1 runner is a CLI command (`courtvision plot-possessions`) rather than a
  separate `scripts/` file, so there's a single tested entry point inside the package.

## 2026-12-10: M3 feature definitions (reviewed 2026-12-11; screen threshold replaced, see below)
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

## 2026-12-11: Possession boundaries from play-by-play (reviewed)
- **Decision:** possession boundaries come from the play-by-play (PBP) events. Tracking is used
  only to refine the exact frame and to validate.
  - **End:** shot release (made or missed field goal), turnover, any foul, or end of period.
    Nothing after the end is kept.
  - **Start:** the previous boundary (rebound, made basket, turnover, foul, jump ball, period
    start). Backcourt frames are kept, and `meta["halfcourt_entry_frame"]` marks the first frame
    with all 5 offensive players past half court.
  - **Offensive rebound:** the missed shot ends the possession. The putback is a new candidate.
  - **Minimum length:** 5 s, measured from half-court entry to the end.
  - **Offense:** the team of the PBP actor. The old "nearest to the ball" vote is kept as a
    validation flag.
- **Why:** the geometry segmenter merged two possessions when the shot-clock reset was missed
  (2/334 cases, a frozen shot clock and a NaN shot clock). PBP also gives the outcome and a stable
  possession id. Ending at the release keeps rebounds and transition out of the labelled window.
- **Alternatives:** keep the geometry segmenter (kept as the fallback when no PBP exists, with
  the NaN bug fixed); treat an offensive rebound as the same possession (NBA box-score
  convention); end only on shooting and offensive fouls.
- **Implementation notes:** boundaries are matched on a clock window, not on SportVU `eventId`.
  The tracking clock is 0-8 s ahead of the PBP clock (median 2.4 s over 191 shots), and SportVU
  events overlap too much for `eventId` to be reliable. Shot releases are found for 189/191
  shots. A foul with no clock stop within 1.5 s (e.g. a dead-ball technical) is not a boundary.
- **Result on 2 games:** 237 possessions (108 + 129), against 334 from the geometry segmenter.
  The 5 s minimum drops 178 short candidates. It would keep 297 at 3 s, 272 at 4 s, 208 at 6 s.
  Offense disagrees with the nearest-to-ball vote in 1/237. Direction inconsistencies: 0.

## 2026-12-11: Continuous screen features (reviewed)
- **Decision:** drop the hard 4 ft screen threshold. Use the minimum teammate distance to the
  ball handler and the time spent within 4, 6 and 8 ft. The classifier learns the cutoff from labels.
- **Why:** the 4 ft count was very sensitive to the threshold (44% → 84% of possessions from
  4 ft to 8 ft).
- **Result:** on 439 possessions, the median closest approach is 3.8 ft (p90 8.6 ft). The median
  time within 4 / 6 / 8 ft is 0.16 / 0.72 / 1.36 s. All features are finite.
- **Related:** all features are now computed on the half-court part only (from
  `halfcourt_entry_frame`), so the bring-up and inbound don't count.

## 2026-12-11: M2 label set (reviewed)
- **Decision:** six labels: pick-and-roll, isolation, post-up, handoff, off-ball screen, other.
  Rule: label the main action that leads to the shot (or the turnover or foul that ends the
  possession). Details are in `docs/labelling_guide.md`.
- **Alternatives:** the README's longer list (horns, floppy). Those are sets, and their final
  action usually falls into one of the six.

## 2026-12-11: Dataset: four games, keep the 5 s minimum (reviewed)
- **Decision:** keep the 5 s half-court minimum and add two games for team variety rather than
  lowering it. Games: CHA@TOR `0021500492`, DEN@GSW `0021500504`, SAS@DET `0021500570`
  (2016-01-12), OKC@HOU `0021500049` (2015-11-02). Possessions: 108 + 129 + 111 + 91 = **439**.
  (Counts updated after treating "Poss Lost Ball" steals as live-ball turnovers. The
  full kept/dropped breakdown is in `docs/data_report.md`.)
- **Why:** shorter windows are mostly early offense or broken plays, which would blur the labels.
  Opponents were chosen to avoid teams already in the data.
- **Notes:** the mirror's `01.14.2016.CLE.at.SAS.7z` is an empty archive (4 of 636 are), so SAS@DET
  replaced it. OKC@HOU has many tracking gaps (17 gaps of more than 5 s of game clock), so 38 PBP
  boundaries fall in gaps and are skipped. That's why it gives fewer possessions.

## 2026-12-11: Train/test and cross-validation splits are grouped by game (reviewed)
- **Decision:** every train/test split and every cross-validation fold is grouped by `game_id`
  (e.g. `GroupKFold` / leave-one-game-out). Never split randomly across possessions.
- **Why:** possessions from the same game share teams, lineups, sets and tracking calibration, so
  a random split leaks information and inflates accuracy.
- **How to apply:** split helpers take `groups = [p.game_id for p in possessions]`. With 4 games,
  M3 uses leave-one-game-out (4 folds) and reports per-fold scores, not just the mean.
- **Alternatives:** random stratified K-fold (rejected: leakage); grouping by team (stricter, but
  with 4 games it leaves too little data per fold).

## 2026-12-11: Transition filter: none; metrics are logged only (decided 2026-12-11)
- **Measured on 439 possessions (4 games):**
  - 307 start with at least 3 offensive players more than 40 ft from the basket. Most
    possessions do, because the team still has to bring the ball up after a rebound or a made
    basket, so on its own this measures where possessions start, not transition.
  - 33 end within 8 s of gaining control.
  - **0** do both. The 5 s half-court minimum already removes them: to qualify, the team would
    have to cross from more than 40 ft out in under 3 s.
- **Decision:** no transition filter. The metrics (`data/transition.py`, `summary.json` →
  `transition`) are logged for information only. Revisit only if labelling shows transition plays
  getting through.
- **Shot clock is unreliable** for this. It reads 24 the whole time in some possessions, and
  in 44/439 it resets inside the possession. I checked those 44:
  - most are inbound plays, where the inbounder counts as "in control" before the clock resets;
  - the rest are rebounds, where the reset lags the rebound by a fraction of a second.
  - None is a merged possession: every nearby missed shot was resolved as its own boundary.
  So elapsed time is used, not the shot clock.

## 2026-12-11: Labelling rules for edge cases (decided)
- **Decision:**
  1. An action still counts if the shot comes **up to one pass** after it.
  2. **Pick-and-pop** is pick-and-roll (tag `pop`).
  3. **Spain pick-and-roll** is pick-and-roll (tag `spain`).
  4. **Isolation** requires the handler to hold the ball for about 3 s or more, with no screen
     and teammates spaced away. A quick catch-and-drive (under about 3 s, no screen) is
     **other** (tag `closeout`).
  5. A **fake handoff** where the handler keeps the ball and uses the screen is pick-and-roll
     (tag `fake-dho`).
- **Tags:** edge cases are tagged in the note field with the exact tags `pop`, `spain`,
  `fake-dho` and `closeout`. `label-stats` counts each tag.
- **Why:** closeout attacks look different in tracking data from true isolations, and keeping
  them out keeps the isolation class clean. The tags keep the sub-types visible, so a class can
  be split later without relabelling.
- **Alternatives:** separate labels for pick-and-pop and closeouts (rejected: smaller classes
  with about 300 possessions); quick drives counted as isolation (rejected: blurs the class).

## 2026-12-11: Labelling tool design (approved)
- **Decision:**
  - A matplotlib window (`courtvision label`).
  - An append-only `data/labels/labels.csv` with columns
    `possession_id, label, unsure, kind, timestamp, note`, flushed and fsynced after every write.
  - A seeded order mixed across games, saved in `data/labels/order.json`.
  - After every 100 labels, 10 rechecks drawn from labelled possessions, **excluding the 50 most
    recently labelled**.
  - `h` toggles the ball-handler ring, because handler detection can be wrong.
- **Why:**
  - Append-only means quitting never loses work.
  - `possession_id = <game_id>_<end EVENTNUM>` stays stable when segmentation changes.
  - Rechecks measure the labeller's own consistency, which is a ceiling for any model.
    Excluding recent ones avoids recall instead of re-judgement.

## 2026-12-11: Rule-based auto-labeller is Baseline 0
- **Decision:**
  - `labels/rules.py` labels each possession with six documented rules, applied in order:
    handoff, pick-and-roll, post-up, off-ball screen, isolation, then other. They work on the
    last two ball-handler runs (the "up to one pass" rule), and each returns a short reason.
  - Thresholds were fixed **before** any hand labels existed (`RuleConfig`, `RULES_VERSION = v1`).
  - Post-up uses a proxy: the nearest defender is within 4 ft and closer to the basket than the
    handler, and the handler moves slowly. Tracking data has no facing direction.
  - `courtvision rule-label` writes `data/labels/rule_labels.csv`. First run on 439 possessions:
    pick-and-roll 160 (36%), other 188 (43%: 146 closeouts, 42 long holds with no action),
    off-ball screen 35, isolation 30, post-up 21, handoff 5.
  - In the labelling tool the rule's answer is **never shown before** the human answers. It
    flashes for about 1 s afterwards, and its label is stored in a `rule_label` column.
  - **In M3, the rule labeller is "Baseline 0".** It is reported in every results table next to
    majority class and k-NN, on the same leave-one-game-out folds, and every trained model must
    beat it. If its thresholds are ever tuned on labels, that happens inside the training folds
    only.
- **Why:**
  - A transparent, zero-training baseline shows how much of the task simple geometry already
    solves.
  - Flashing the answer afterwards surfaces disagreements (rule bugs, or labelling slips)
    without anchoring the human's answer.
- **Risks and mitigations:** seeing the rule may still pull later labels towards it.
  `label-stats` reports agreement per block of 100 labels, so a steady rise is visible, and
  `show_rule_after_label: false` turns the flash off.
- **Alternatives:** no rule baseline (rejected: k-NN alone doesn't show what is easy); showing
  the rule label as a suggestion before answering (rejected: anchoring bias would make the
  labels measure the rule).
