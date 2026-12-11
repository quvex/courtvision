"""Segment a SportVU game into possessions using play-by-play (PBP) boundaries.

The PBP says *what* ended each possession (shot, turnover, foul, end of period) and *who* had
the ball, but its clock is whole seconds and usually 0-8 s behind the tracking clock. So each
boundary is located in the tracking data:

* **shot** (made or missed): the release, i.e. the last frame the shooter is within
  ``control_radius_ft`` of the ball before the ball first rises above ``release_min_z_ft``.
* **foul**, **dead-ball turnover**: the last running frame before the game clock stops, within
  ``stop_tolerance_s`` of the PBP clock.
* **live-ball turnover** (bad pass, lost ball): the clock keeps running, so it's the frame before
  the other team first controls the ball.
* **period end**: the last running frame of the period.

Boundaries are found in order. Each one must come after the previous one, which keeps a putback
from matching the miss before it. A possession then runs from the first frame its offense controls
the ball after the previous boundary to the boundary itself. Only the last unbroken stretch of live
play is kept (running clock, 5 v 5 plus ball, no lineup change, no time gap). A missed shot followed
by an offensive rebound therefore gives two possessions.

Coordinates are rotated so the offense attacks the left basket. The attacked basket per
(half, team) is the majority side of that team's shot releases (or the ball position at the end
when a team has no shots that half). Backcourt frames are kept, so x
can go up to 94. ``meta["halfcourt_entry_frame"]`` is the first frame with all five offensive
players past half court. Possessions with less than ``min_halfcourt_s`` of half-court play are
dropped. See ``docs/decisions.md`` (2026-12-11).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from courtvision.data.pbp import (
    LIVE_BALL_TURNOVER_ACTIONS,
    OFFENSIVE_FOUL_ACTIONS,
    MsgType,
    PbpEvent,
)
from courtvision.data.sportvu import (
    LEFT,
    RIGHT,
    RawGame,
    SegmentConfig,
    Span,
    assign_offense,
    clock_running,
    forward_fill,
    half_of,
    to_possession,
)
from courtvision.schema import COURT_LENGTH_FT, HALF_COURT_FT, Possession

IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]
NO_TEAM = -1


@dataclass(frozen=True)
class PbpSegmentConfig:
    min_halfcourt_s: float = 5.0
    fps: float = 25.0
    max_gap_ms: int = 200
    # Window for (tracking clock - PBP clock), in seconds. Measured on 2 games: 0.0-8.0 s.
    clock_offset_window_s: tuple[float, float] = (-2.0, 8.0)
    stop_tolerance_s: float = 1.5
    control_radius_ft: float = 4.0
    control_max_z_ft: float = 9.0
    release_min_z_ft: float = 10.0


@dataclass(frozen=True)
class Boundary:
    """The last frame (inclusive) of a possession and what ended it."""

    event: PbpEvent
    end: int
    offense: int
    kind: str  # "made_fg" | "missed_fg" | "turnover" | "foul" | "period_end"


@dataclass(frozen=True)
class Candidate:
    """What happened to one possession-ending PBP event (for the drop report).

    ``outcome`` is one of ``kept``, ``not_located`` (no matching tracking frame),
    ``no_live_play`` (no running-clock frames before it since the previous boundary),
    ``offense_never_controls`` or ``short_halfcourt``.
    """

    event: PbpEvent
    kind: str
    outcome: str
    end: int | None = None  # boundary frame, if located
    run_start: int | None = None  # first frame of the live run that ends at ``end``
    halfcourt_s: float | None = None


@dataclass
class PbpSegmentation:
    possessions: list[Possession]
    boundaries: list[Boundary]
    stats: dict[str, int] = field(default_factory=dict)
    candidates: list[Candidate] = field(default_factory=list)  # in PBP order


# ---------------------------------------------------------------------- per-frame helpers


def controlling_team(game: RawGame, cfg: PbpSegmentConfig) -> IntArray:
    """Per frame: team of the player nearest the ball if within reach and the ball is low."""
    d = np.linalg.norm(game.xy - game.ball[:, None, :2], axis=2)  # (N, 10)
    d = np.where(np.isfinite(d), d, np.inf)
    nearest = np.argmin(d, axis=1)
    rows = np.arange(game.n_frames)
    with np.errstate(invalid="ignore"):
        ok = (
            game.valid
            & (d[rows, nearest] <= cfg.control_radius_ft)
            & (game.ball[:, 2] <= cfg.control_max_z_ft)
        )
    return np.where(ok, game.team_ids[rows, nearest], NO_TEAM).astype(np.int64)


def live_break_before(game: RawGame, cfg: PbpSegmentConfig) -> BoolArray:
    """True at frame i if live play cannot continue from i-1: period change, time gap, lineup
    change. Unlike the geometry segmenter, a shot-clock reset is *not* a break here."""
    brk = np.ones(game.n_frames, dtype=np.bool_)
    if game.n_frames > 1:
        brk[1:] = (
            (game.period[1:] != game.period[:-1])
            | (np.diff(game.unix_ms) > cfg.max_gap_ms)
            | np.any(game.player_ids[1:] != game.player_ids[:-1], axis=1)
        )
    return brk


def offense_from_event(event: PbpEvent, teams: Sequence[int]) -> int | None:
    """Team that had the ball when ``event`` ended the possession, or None if unknown."""
    team = event.player1_team_id
    if team is None:
        return None
    if event.msg_type == MsgType.FOUL and event.action_type not in OFFENSIVE_FOUL_ACTIONS:
        others = [t for t in teams if t != team]
        return others[0] if len(others) == 1 else None  # defensive foul: the other team
    return team


# ------------------------------------------------------------------------- boundary search


def _window(game: RawGame, event: PbpEvent, lo: int, w0: float, w1: float) -> IntArray:
    """Frames >= lo in the event's period with game clock in [clock + w0, clock + w1]."""
    gc = game.game_clock
    with np.errstate(invalid="ignore"):
        mask = (
            (game.period == event.period) & (gc >= event.clock_s + w0) & (gc <= event.clock_s + w1)
        )
    mask[:lo] = False
    return np.flatnonzero(mask)


def find_release(game: RawGame, event: PbpEvent, lo: int, cfg: PbpSegmentConfig) -> int | None:
    """Shot release frame for a shot event, searching frames >= lo."""
    idx = _window(game, event, lo, *cfg.clock_offset_window_s)
    idx = idx[game.valid[idx]]
    if event.player1_id is None or len(idx) == 0:
        return None
    is_shooter = game.player_ids[idx] == event.player1_id  # (k, 10)
    has = is_shooter.any(axis=1)
    idx, cols = idx[has], np.argmax(is_shooter[has], axis=1)
    if len(idx) == 0:
        return None
    d = np.linalg.norm(game.xy[idx, cols] - game.ball[idx, :2], axis=1)
    held = d <= cfg.control_radius_ft
    high = game.ball[idx, 2] >= cfg.release_min_z_ft
    seen_held = False
    for k in range(len(idx)):
        if high[k] and seen_held:
            return int(idx[np.flatnonzero(held[:k])[-1]])
        seen_held = seen_held or bool(held[k])
    return None


def find_clock_stop(
    game: RawGame, event: PbpEvent, lo: int, running: BoolArray, cfg: PbpSegmentConfig
) -> int | None:
    """Last running frame before the clock stops, within the tolerance of the PBP clock."""
    tol = cfg.stop_tolerance_s
    idx = _window(game, event, lo, -tol, tol)
    idx = idx[idx + 1 < game.n_frames]
    stops = idx[running[idx] & ~running[idx + 1]]
    return int(stops[0]) if len(stops) else None


def find_steal(
    game: RawGame, event: PbpEvent, lo: int, offense: int, control: IntArray, cfg: PbpSegmentConfig
) -> int | None:
    """Frame before the other team first controls the ball after a live-ball turnover."""
    idx = _window(game, event, lo, *cfg.clock_offset_window_s)
    other = idx[(control[idx] != NO_TEAM) & (control[idx] != offense)]
    return int(other[0]) - 1 if len(other) and other[0] > lo else None


BOUNDARY_KINDS: dict[int, str] = {
    MsgType.MADE_FG: "made_fg",
    MsgType.MISSED_FG: "missed_fg",
    MsgType.TURNOVER: "turnover",
    MsgType.FOUL: "foul",
    MsgType.PERIOD_END: "period_end",
}


def find_boundaries(
    game: RawGame, events: Sequence[PbpEvent], cfg: PbpSegmentConfig
) -> tuple[list[Boundary], list[Candidate]]:
    """Locate every possession-ending PBP event in the tracking frames, in order.

    Returns the boundaries and the events that could not be located (as ``not_located``
    candidates).
    """
    running = clock_running(game) & game.valid
    control = controlling_team(game, cfg)
    teams = sorted(game.teams)
    boundaries: list[Boundary] = []
    unresolved: list[Candidate] = []
    lo, period = 0, None
    for ev in events:
        kind = BOUNDARY_KINDS.get(ev.msg_type)
        if kind is None:
            continue
        if ev.period != period:
            in_period = np.flatnonzero(game.period == ev.period)
            if len(in_period) == 0:
                unresolved.append(Candidate(ev, kind, "not_located"))
                continue
            period, lo = ev.period, int(in_period[0])
        end: int | None
        if kind == "period_end":
            live = np.flatnonzero(running & (game.period == ev.period))
            live = live[live >= lo]
            end = int(live[-1]) if len(live) else None
            held = Counter(int(t) for t in control[lo : (end or lo) + 1] if t != NO_TEAM)
            offense = held.most_common(1)[0][0] if held else NO_TEAM
        else:
            maybe = offense_from_event(ev, teams)
            if maybe is None:
                unresolved.append(Candidate(ev, kind, "not_located"))
                continue
            offense = maybe
            if kind in ("made_fg", "missed_fg"):
                end = find_release(game, ev, lo, cfg)
            else:
                end = find_clock_stop(game, ev, lo, running, cfg)
                if (
                    end is None
                    and kind == "turnover"
                    and ev.action_type in LIVE_BALL_TURNOVER_ACTIONS
                ):
                    end = find_steal(game, ev, lo, offense, control, cfg)
        if end is None or offense == NO_TEAM:
            unresolved.append(Candidate(ev, kind, "not_located"))
            continue
        boundaries.append(Boundary(event=ev, end=end, offense=offense, kind=kind))
        lo = end + 1
    return boundaries, unresolved


# ------------------------------------------------------------------------ possession spans


def attack_sides(game: RawGame, boundaries: Sequence[Boundary]) -> dict[tuple[int, int], int]:
    """(half, team) -> LEFT or RIGHT basket, by majority of that team's shot-release ball x."""
    votes: dict[tuple[int, int], Counter[int]] = {}
    for b in boundaries:
        if b.kind in ("made_fg", "missed_fg"):
            side = LEFT if game.ball[b.end, 0] < HALF_COURT_FT else RIGHT
            votes.setdefault((half_of(b.event.period), b.offense), Counter())[side] += 1
    sides = {key: c.most_common(1)[0][0] for key, c in votes.items()}
    teams = sorted(game.teams)
    for half in {h for h, _ in sides}:  # a team with no shots attacks the other basket
        for team in teams:
            others = [sides.get((half, t)) for t in teams if t != team]
            if (half, team) not in sides and others and others[0] is not None:
                sides[(half, team)] = -others[0]
    return sides


def live_start(end: int, lo: int, good: BoolArray, brk: BoolArray) -> int | None:
    """First frame of the unbroken run of good frames that ends at ``end`` (not before lo)."""
    if not good[end]:
        return None
    i = end
    while i - 1 >= lo and good[i - 1] and not brk[i]:
        i -= 1
    return i


def halfcourt_entry(game: RawGame, start: int, stop: int, offense: int, side: int) -> int | None:
    """First frame in [start, stop) with all offensive players past half court."""
    cols = game.team_ids[start] == offense
    x = game.xy[start:stop][:, cols, 0]
    if side == RIGHT:
        x = COURT_LENGTH_FT - x
    with np.errstate(invalid="ignore"):
        inside = np.all(x < HALF_COURT_FT, axis=1)
    hits = np.flatnonzero(inside)
    return start + int(hits[0]) if len(hits) else None


def segment_possessions(
    game: RawGame, events: Sequence[PbpEvent], cfg: PbpSegmentConfig | None = None
) -> PbpSegmentation:
    """Split a game into PBP-bounded possessions. ``possession_id`` is the ending EVENTNUM."""
    cfg = cfg or PbpSegmentConfig()
    if events and events[0].game_id != game.game_id:
        raise ValueError(f"PBP is for game {events[0].game_id}, tracking is {game.game_id}")
    boundaries, unresolved = find_boundaries(game, events, cfg)
    sides = attack_sides(game, boundaries)
    good = clock_running(game) & game.valid
    brk = live_break_before(game, cfg)
    control = controlling_team(game, cfg)
    shot_clock = forward_fill(game.shot_clock)
    seg_cfg = SegmentConfig(fps=cfg.fps, max_gap_ms=cfg.max_gap_ms)

    stats: Counter[str] = Counter(f"unresolved_{c.kind}" for c in unresolved)
    candidates: list[Candidate] = list(unresolved)
    possessions: list[Possession] = []
    prev_end: dict[int, int] = {}  # period -> previous boundary frame
    for b in boundaries:
        period = b.event.period
        lo = prev_end.get(period, int(np.flatnonzero(game.period == period)[0]) - 1) + 1
        prev_end[period] = b.end
        stats[f"boundary_{b.kind}"] += 1

        side = sides.get((half_of(period), b.offense))
        if side is None:  # no shots this half: use where the ball is at the end
            side = LEFT if game.ball[b.end, 0] < HALF_COURT_FT else RIGHT
            stats["side_from_ball_position"] += 1
        start = live_start(b.end, lo, good, brk)
        if start is None:
            stats["dropped_no_live_play"] += 1
            candidates.append(Candidate(b.event, b.kind, "no_live_play", end=b.end))
            continue
        run_start = start
        has_ball = np.flatnonzero(control[start : b.end + 1] == b.offense)
        if len(has_ball) == 0:
            stats["dropped_offense_never_controls"] += 1
            candidates.append(
                Candidate(b.event, b.kind, "offense_never_controls", b.end, run_start)
            )
            continue
        start += int(has_ball[0])
        stop = b.end + 1
        entry = halfcourt_entry(game, start, stop, b.offense, side)
        halfcourt_s = (
            (game.unix_ms[b.end] - game.unix_ms[entry]) / 1000.0 if entry is not None else 0.0
        )
        if halfcourt_s < cfg.min_halfcourt_s:
            stats["dropped_short_halfcourt"] += 1
            candidates.append(
                Candidate(b.event, b.kind, "short_halfcourt", b.end, run_start, halfcourt_s)
            )
            continue
        assert entry is not None
        span = Span(start, stop, side)
        vote = assign_offense(game, span)
        entry_frame = round((game.unix_ms[entry] - game.unix_ms[start]) / 1000.0 * cfg.fps)
        possessions.append(
            to_possession(
                game,
                span,
                b.event.eventnum,
                seg_cfg,
                offense=b.offense,
                meta={
                    "end_event": b.kind,
                    "end_eventnum": str(b.event.eventnum),
                    "end_description": b.event.description,
                    "end_player_id": str(b.event.player1_id or ""),
                    "halfcourt_entry_frame": str(entry_frame),
                    "offense_vote": str(vote),
                    "offense_vote_agrees": str(vote == b.offense).lower(),
                    "shot_clock_start": f"{shot_clock[start]:.2f}",
                    "shot_clock_end": f"{shot_clock[b.end]:.2f}",
                },
            )
        )
        stats["kept"] += 1
        stats["offense_vote_disagrees"] += int(vote != b.offense)
        candidates.append(Candidate(b.event, b.kind, "kept", b.end, run_start, halfcourt_s))
    order = {id(ev): i for i, ev in enumerate(events)}
    candidates.sort(key=lambda c: order[id(c.event)])
    return PbpSegmentation(possessions, boundaries, dict(stats), candidates)
