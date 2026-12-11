"""Drop report: what happens to every possession-ending play-by-play event.

Each candidate (made or missed field goal, turnover, foul, period end) gets exactly one reason,
so the rows of the table add up to the number of candidates. Regenerate ``docs/data_report.md``
with ``courtvision data-report --config configs/m1_plots.yaml``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from courtvision.data.pbp import FOUL_TURNOVER_ACTION, MsgType, PbpEvent, load_pbp
from courtvision.data.segment_pbp import Candidate, PbpSegmentConfig, segment_possessions
from courtvision.data.sportvu import RawGame, load_game

# (reason, description), in table order. Every candidate gets exactly one reason.
REASONS: tuple[tuple[str, str], ...] = (
    ("kept", "**Kept**: at least 5 s of half-court play"),
    ("short_halfcourt", "Under 5 s in the half court (not a putback, no tracking gap)"),
    ("short_putback", "Putback or tip-in right after a missed shot (under 5 s)"),
    ("short_gap_cut", "Under 5 s because a tracking gap cut the possession short"),
    ("tracking_gap", "Event falls in a tracking gap (no tracking data to locate it)"),
    ("free_throw_trip", "Free-throw-only trip: foul with no live play since the previous event"),
    ("foul_no_play", "Other foul with no live play since the previous event (dead or loose ball)"),
    ("duplicate_foul_turnover", "Duplicate: 'Foul Turnover' logged with an offensive foul"),
    ("no_play_other", "Other event with no live play since the previous event"),
    ("not_located_other", "Not located for another reason (no clock stop, release not found)"),
)
REASON_KEYS = tuple(k for k, _ in REASONS)
# Coarse groups for the summary: why we drop, in three answers.
GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Kept", ("kept",)),
    (
        "Too short: under 5 s of half-court play",
        ("short_halfcourt", "short_putback", "short_gap_cut"),
    ),
    (
        "Not a half-court possession: free throws, dead-ball fouls, duplicates, no live play",
        ("free_throw_trip", "foul_no_play", "duplicate_foul_turnover", "no_play_other"),
    ),
    ("Tracking data missing or unmatched", ("tracking_gap", "not_located_other")),
)
SHOTS = ("made_fg", "missed_fg")
SKIP_AFTER_FOUL = {MsgType.SUBSTITUTION, MsgType.TIMEOUT, MsgType.FOUL, MsgType.VIOLATION}


def in_tracking_gap(
    game: RawGame, event: PbpEvent, window_s: tuple[float, float], min_jump_s: float = 1.0
) -> bool:
    """True if the tracking data skips more than ``min_jump_s`` of game clock anywhere in the
    window where ``event`` would be searched (or has no frames for its period at all)."""
    idx = np.flatnonzero(game.period == event.period)
    if len(idx) == 0:
        return True
    gc = game.game_clock[idx]
    lo, hi = event.clock_s + window_s[0], event.clock_s + window_s[1]
    with np.errstate(invalid="ignore"):
        jumps = (gc[:-1] - gc[1:]) > min_jump_s  # clock went down by more than the frame gap
        overlaps = (gc[1:] <= hi) & (gc[:-1] >= lo)
    return bool(np.any(jumps & overlaps))


def followed_by_free_throws(events: Sequence[PbpEvent], index: int) -> bool:
    """True if the first event after ``events[index]`` that isn't a substitution, timeout,
    another foul or a violation is a free throw."""
    for ev in events[index + 1 :]:
        if ev.msg_type in SKIP_AFTER_FOUL:
            continue
        return ev.msg_type == MsgType.FREE_THROW
    return False


def _follows_miss(c: Candidate, prev: Candidate | None, *, same_team: bool) -> bool:
    """True if ``prev`` (the previous located candidate) is a missed shot in the same period,
    optionally by the same team as ``c``."""
    return (
        prev is not None
        and prev.kind == "missed_fg"
        and prev.event.period == c.event.period
        and (not same_team or prev.event.player1_team_id == c.event.player1_team_id)
    )


def classify(
    game: RawGame,
    events: Sequence[PbpEvent],
    candidates: Sequence[Candidate],
    cfg: PbpSegmentConfig,
) -> list[str]:
    """One reason (a key of :data:`REASONS`) per candidate, in the same order."""
    position = {id(ev): i for i, ev in enumerate(events)}
    reasons: list[str] = []
    prev_located: Candidate | None = None
    for c in candidates:
        ev = c.event
        if c.outcome == "kept":
            reason = "kept"
        elif c.outcome == "not_located":
            if c.kind == "turnover" and ev.action_type == FOUL_TURNOVER_ACTION:
                reason = "duplicate_foul_turnover"
            elif in_tracking_gap(game, ev, cfg.clock_offset_window_s):
                reason = "tracking_gap"
            else:
                reason = "not_located_other"
        elif c.outcome in ("no_live_play", "offense_never_controls"):
            if c.kind == "foul":
                ft = followed_by_free_throws(events, position[id(ev)])
                reason = "free_throw_trip" if ft else "foul_no_play"
            elif c.kind in SHOTS and _follows_miss(c, prev_located, same_team=False):
                reason = "short_putback"  # a tip: nobody controls the ball before the shot
            else:
                reason = "no_play_other"
        elif c.outcome == "short_halfcourt":
            rs = c.run_start
            gap_cut = (
                rs is not None
                and rs > 0
                and game.period[rs] == game.period[rs - 1]
                and game.unix_ms[rs] - game.unix_ms[rs - 1] > cfg.max_gap_ms
            )
            putback = c.kind in SHOTS and _follows_miss(c, prev_located, same_team=True)
            reason = (
                "short_gap_cut" if gap_cut else "short_putback" if putback else "short_halfcourt"
            )
        else:  # pragma: no cover - Candidate.outcome is a closed set
            raise ValueError(f"unknown outcome {c.outcome!r}")
        reasons.append(reason)
        if c.outcome != "not_located":
            prev_located = c
    return reasons


def drop_table(counts: Mapping[str, Counter[str]]) -> str:
    """Markdown table: one row per reason, one column per game plus a total, as ``n (pct%)``."""
    columns = {**counts, "**Total**": sum(counts.values(), Counter())}
    totals = {name: sum(c.values()) for name, c in columns.items()}

    def cell(name: str, n: int) -> str:
        total = totals[name]
        return f"{n} ({100 * n / total:.1f}%)" if total else "0"

    header = "| Reason | " + " | ".join(columns) + " |"
    rule = "|---|" + "---:|" * len(columns)
    lines = [header, rule]
    lines.append(
        "| Candidates (possession-ending PBP events) | "
        + " | ".join(str(totals[name]) for name in columns)
        + " |"
    )
    for key, description in REASONS:
        lines.append(
            f"| {description} | "
            + " | ".join(cell(name, columns[name][key]) for name in columns)
            + " |"
        )
    return "\n".join(lines)


def group_table(total: Counter[str]) -> str:
    """Markdown table of the coarse :data:`GROUPS` over all games."""
    n = sum(total.values())
    lines = ["| Why | Candidates | Share |", "|---|---:|---:|"]
    for name, keys in GROUPS:
        k = sum(total[key] for key in keys)
        lines.append(f"| {name} | {k} | {100 * k / n:.1f}% |" if n else f"| {name} | 0 | 0% |")
    return "\n".join(lines)


def game_label(game: RawGame) -> str:
    return f"{game.game_id}<br>{' vs '.join(sorted(game.teams.values()))}"


def build_report(games: Sequence[Path], pbp_dir: Path, cfg: PbpSegmentConfig) -> str:
    """Run the PBP segmentation on each game and return the drop report as markdown."""
    counts: dict[str, Counter[str]] = {}
    for path in games:
        game = load_game(path)
        events = load_pbp(pbp_dir / f"{game.game_id}.csv")
        result = segment_possessions(game, events, cfg)
        counts[game_label(game)] = Counter(classify(game, events, result.candidates, cfg))
    total = sum(counts.values(), Counter())
    n_total, n_kept = sum(total.values()), total["kept"]
    return "\n".join(
        [
            "# Data report: what the play-by-play segmentation keeps and drops",
            "",
            "Generated by `uv run courtvision data-report --config configs/m1_plots.yaml`.",
            f"Minimum half-court time: {cfg.min_halfcourt_s:g} s.",
            "",
            f"**We keep {n_kept} of {n_total} candidates ({100 * n_kept / n_total:.1f}%).**",
            "",
            "## Summary (all games)",
            "",
            group_table(total),
            "",
            "## By game and reason",
            "",
            drop_table(counts),
            "",
            REPORT_NOTES,
        ]
    )


REPORT_NOTES = """## How to read this

- A **candidate** is every play-by-play event that can end a possession: a made or missed field
  goal, a turnover, a foul or the end of a period. That's more than the number of real
  possessions, because an offensive rebound starts a new candidate, and fouls that don't end
  the possession (an and-one, a loose-ball foul) are still candidates. Each candidate gets
  exactly one reason, so each column adds up to its candidate count.
- **Under 5 s in the half court:** less than 5 s between all five offensive players crossing half
  court and the end event. Two rows are split out of it:
  - **putbacks and tip-ins:** a shot right after a missed shot. A tip-in has no frame where
    anyone holds the ball low, so it never starts a possession at all.
  - **cut short by a tracking gap:** the tracking data stops in the middle of live play. These
    gaps are real outages of 4 s to 3 minutes, not small dropouts: of 218 gaps over 200 ms
    during live play, only 2 are 1 s or less.
- **Tracking gap:** the tracking data skips more than 1 s of game clock where the event should
  be, so it can't be located.
- **Free-throw-only trip:** a foul with no running-clock frames since the previous event,
  followed by free throws (e.g. the foul of an and-one, or an away-from-play foul in the bonus).
  It produces free throws, not a half-court possession.
- **Duplicate:** an offensive foul is logged twice, as a foul and as a "Foul Turnover". The foul
  is located; the turnover is not, by design.
- **Other event with no live play:** a shot or turnover with almost no running-clock frames
  since the previous event (e.g. a turnover on an inbound pass, a shot right after a jump ball).
- **Not located (other):** the event's time window has tracking data but no match. This happens
  for a technical foul with no clock stop, or a shot whose release isn't found (e.g. a tip-in
  that never comes within 4 ft of the shooter's hand by the tracking).
"""


def write_report(games: Sequence[Path], pbp_dir: Path, cfg: PbpSegmentConfig, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_report(games, pbp_dir, cfg))
    return out
