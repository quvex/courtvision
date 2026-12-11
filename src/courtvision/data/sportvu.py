"""Load 2015-16 NBA SportVU game logs and segment them into half-court possessions.

Raw format (one JSON per game)::

    {"gameid": str, "gamedate": "YYYY-MM-DD",
     "events": [{"eventId": str,
                 "home": {"teamid", "abbreviation", "players": [{"playerid", ...}]},
                 "visitor": {...},
                 "moments": [[period, unix_ms, game_clock, shot_clock | None, None,
                              [[team_id, player_id, x, y, z], ...]]]}]}

The ball is the entry with ``team_id == -1``. Coordinates are feet with x in 0..94 and y in 0..50.
Events overlap heavily (each moment appears about 3 times), so moments are deduplicated
on ``(period, unix_ms)``, which is the true sample time. ``game_clock`` repeats while the
clock is stopped.

Pipeline: :func:`parse_game` -> :func:`segment_half_court` -> :func:`to_possession`.
:func:`load_possessions` chains them for a file on disk.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from courtvision.schema import COURT_LENGTH_FT, COURT_WIDTH_FT, HALF_COURT_FT, Possession, Track

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

N_PLAYERS = 10
BALL_TEAM_ID = -1
LEFT, RIGHT, MIXED = -1, 1, 0


@dataclass(frozen=True)
class RawGame:
    """Deduplicated, time-sorted moments of one game, as arrays of length ``N``.

    Player columns are sorted by ``(team_id, player_id)`` so a column is one player for as
    long as the lineup does not change. Frames that do not have exactly one ball and five
    players per team are kept but marked ``valid == False``, and their player arrays are filled
    with ``-1`` / NaN.
    """

    game_id: str
    game_date: str
    teams: dict[int, str]  # team_id -> abbreviation
    players: dict[int, str]  # player_id -> "First Last"
    period: IntArray  # (N,)
    unix_ms: IntArray  # (N,)
    game_clock: FloatArray  # (N,) seconds remaining in period
    shot_clock: FloatArray  # (N,) NaN when unavailable
    ball: FloatArray  # (N, 3) NaN when missing
    player_ids: IntArray  # (N, 10)
    team_ids: IntArray  # (N, 10)
    xy: FloatArray  # (N, 10, 2)
    valid: BoolArray  # (N,)

    @property
    def n_frames(self) -> int:
        return int(self.period.shape[0])


@dataclass(frozen=True)
class SegmentConfig:
    """Parameters for half-court segmentation. See ``docs/decisions.md`` for the reasoning."""

    min_duration_s: float = 5.0
    max_gap_ms: int = 200  # larger gaps in the wall clock break a span
    shot_clock_reset_s: float = 1.0  # an increase larger than this means a reset
    fps: float = 25.0  # output frame rate (SportVU's native rate is 25 Hz)


@dataclass(frozen=True)
class Span:
    """Frames ``[start, stop)`` of a ``RawGame`` that form one half-court possession."""

    start: int
    stop: int
    side: int  # LEFT (attacking x=0 end) or RIGHT (attacking x=94 end)

    def __len__(self) -> int:
        return self.stop - self.start


# --------------------------------------------------------------------------- parsing


def _parse_moment(entities: Sequence[Sequence[float]]) -> tuple[bool, FloatArray, list[Any]]:
    """Return (valid, ball_xyz, sorted player rows) for one moment's entity list."""
    ball_rows = [e for e in entities if int(e[0]) == BALL_TEAM_ID]
    player_rows = sorted(
        (e for e in entities if int(e[0]) != BALL_TEAM_ID), key=lambda e: (int(e[0]), int(e[1]))
    )
    ball = (
        np.array(ball_rows[0][2:5], dtype=np.float64) if len(ball_rows) == 1 else np.full(3, np.nan)
    )
    team_counts: dict[int, int] = {}
    for e in player_rows:
        team_counts[int(e[0])] = team_counts.get(int(e[0]), 0) + 1
    valid = (
        len(ball_rows) == 1
        and len(player_rows) == N_PLAYERS
        and sorted(team_counts.values()) == [5, 5]
    )
    return valid, ball, player_rows


def parse_game(data: Mapping[str, Any]) -> RawGame:
    """Turn a decoded SportVU JSON document into a deduplicated :class:`RawGame`."""
    teams: dict[int, str] = {}
    players: dict[int, str] = {}
    seen: dict[tuple[int, int], list[Any]] = {}
    for event in data["events"]:
        for side in ("home", "visitor"):
            team = event[side]
            teams[int(team["teamid"])] = str(team["abbreviation"])
            for p in team["players"]:
                players[int(p["playerid"])] = f"{p['firstname']} {p['lastname']}"
        for m in event["moments"]:
            key = (int(m[0]), int(m[1]))
            seen.setdefault(key, m)  # first occurrence wins; duplicates are identical

    keys = sorted(seen)
    n = len(keys)
    period = np.empty(n, dtype=np.int64)
    unix_ms = np.empty(n, dtype=np.int64)
    game_clock = np.empty(n, dtype=np.float64)
    shot_clock = np.empty(n, dtype=np.float64)
    ball = np.full((n, 3), np.nan)
    player_ids = np.full((n, N_PLAYERS), -1, dtype=np.int64)
    team_ids = np.full((n, N_PLAYERS), -1, dtype=np.int64)
    xy = np.full((n, N_PLAYERS, 2), np.nan)
    valid = np.zeros(n, dtype=np.bool_)

    for i, key in enumerate(keys):
        m = seen[key]
        period[i], unix_ms[i] = key
        game_clock[i] = float(m[2]) if m[2] is not None else np.nan
        shot_clock[i] = float(m[3]) if m[3] is not None else np.nan
        ok, ball[i], rows = _parse_moment(m[5])
        valid[i] = ok
        if ok:
            arr = np.asarray(rows, dtype=np.float64)
            team_ids[i] = arr[:, 0].astype(np.int64)
            player_ids[i] = arr[:, 1].astype(np.int64)
            xy[i] = arr[:, 2:4]

    return RawGame(
        game_id=str(data["gameid"]),
        game_date=str(data.get("gamedate", "")),
        teams=teams,
        players=players,
        period=period,
        unix_ms=unix_ms,
        game_clock=game_clock,
        shot_clock=shot_clock,
        ball=ball,
        player_ids=player_ids,
        team_ids=team_ids,
        xy=xy,
        valid=valid,
    )


def load_game(path: Path) -> RawGame:
    with Path(path).open() as fh:
        return parse_game(json.load(fh))


# ---------------------------------------------------------------------- segmentation


def half_of(period: int) -> int:
    """Teams switch baskets at halftime: periods 1-2 -> half 1, 3-4 -> 2, each OT its own."""
    return 1 if period <= 2 else 2 if period <= 4 else period - 2


def court_side(game: RawGame) -> IntArray:
    """Per frame: LEFT if ball and all 10 players have x < 47, RIGHT if all > 47, else MIXED."""
    xs = np.concatenate([game.xy[:, :, 0], game.ball[:, :1]], axis=1)  # (N, 11)
    with np.errstate(invalid="ignore"):
        left = np.all(xs < HALF_COURT_FT, axis=1)
        right = np.all(xs > HALF_COURT_FT, axis=1)
    side = np.full(game.n_frames, MIXED, dtype=np.int64)
    side[left] = LEFT
    side[right] = RIGHT
    side[~game.valid] = MIXED
    return side


def clock_running(game: RawGame) -> BoolArray:
    """True where the game clock decreased since the previous frame of the same period."""
    running = np.zeros(game.n_frames, dtype=np.bool_)
    if game.n_frames > 1:
        same_period = game.period[1:] == game.period[:-1]
        with np.errstate(invalid="ignore"):
            running[1:] = same_period & (game.game_clock[1:] < game.game_clock[:-1])
    return running


def forward_fill(values: FloatArray) -> FloatArray:
    """Replace each NaN with the last finite value before it (leading NaNs stay NaN)."""
    idx = np.where(np.isfinite(values), np.arange(len(values)), 0)
    np.maximum.accumulate(idx, out=idx)
    return values[idx]  # leading NaNs map to index 0, which is itself NaN


def break_before(game: RawGame, cfg: SegmentConfig) -> BoolArray:
    """True at frame i if a span may not continue from frame i-1 into frame i."""
    n = game.n_frames
    brk = np.ones(n, dtype=np.bool_)
    if n < 2:
        return brk
    period_change = game.period[1:] != game.period[:-1]
    gap = np.diff(game.unix_ms) > cfg.max_gap_ms
    # Forward-fill NaN shot clocks first: a reset seen as 14.5 -> NaN -> 23.6 must still count.
    with np.errstate(invalid="ignore"):
        reset = np.diff(forward_fill(game.shot_clock)) > cfg.shot_clock_reset_s
    lineup_change = np.any(game.player_ids[1:] != game.player_ids[:-1], axis=1)
    brk[1:] = period_change | gap | reset | lineup_change
    return brk


def segment_half_court(game: RawGame, cfg: SegmentConfig | None = None) -> list[Span]:
    """Split a game into half-court spans.

    A span is a maximal run of consecutive frames where
    * the frame is valid (1 ball, 5 v 5) and the game clock is running,
    * the ball and all 10 players are on the same side of half court,
    * no break happens (period change, gap in time, shot-clock reset, lineup change).

    Spans shorter than ``cfg.min_duration_s`` are dropped.
    """
    cfg = cfg or SegmentConfig()
    side = court_side(game)
    side[~clock_running(game)] = MIXED
    brk = break_before(game, cfg)

    spans: list[Span] = []
    start: int | None = None
    for i in range(game.n_frames + 1):
        ends = (
            i == game.n_frames
            or side[i] == MIXED
            or brk[i]
            or (start is not None and side[i] != side[start])
        )
        if start is not None and ends:
            dur_s = (game.unix_ms[i - 1] - game.unix_ms[start]) / 1000.0
            if dur_s >= cfg.min_duration_s:
                spans.append(Span(start, i, int(side[start])))
            start = None
        if i < game.n_frames and start is None and side[i] != MIXED:
            start = i
    return spans


def assign_offense(game: RawGame, span: Span) -> int:
    """Offense = the team of the player nearest the ball in the most frames of the span."""
    sl = slice(span.start, span.stop)
    d = np.linalg.norm(game.xy[sl] - game.ball[sl, None, :2], axis=2)  # (T, 10)
    nearest = np.argmin(d, axis=1)
    teams = game.team_ids[sl][np.arange(len(nearest)), nearest]
    values, counts = np.unique(teams, return_counts=True)
    return int(values[np.argmax(counts)])


def _resample(t_src: FloatArray, values: FloatArray, t_dst: FloatArray) -> FloatArray:
    """Linear interpolation of each column of ``values`` (shape (T, k)) onto ``t_dst``."""
    return np.column_stack([np.interp(t_dst, t_src, values[:, k]) for k in range(values.shape[1])])


def to_possession(
    game: RawGame,
    span: Span,
    possession_id: int,
    cfg: SegmentConfig | None = None,
    *,
    offense: int | None = None,
    meta: Mapping[str, str] | None = None,
) -> Possession:
    """Convert a span into a :class:`Possession` resampled to ``cfg.fps``.

    Right-side spans are rotated 180 degrees about the centre of the court (``x -> 94 - x``,
    ``y -> 50 - y``) so the offense always attacks the left basket. A rotation, unlike a
    mirror, keeps the offense's left and right sides the same.

    ``offense`` overrides the nearest-to-ball vote (:func:`assign_offense`), and ``meta`` is merged
    into the possession's metadata.
    """
    cfg = cfg or SegmentConfig()
    sl = slice(span.start, span.stop)
    t_src = (game.unix_ms[sl] - game.unix_ms[span.start]).astype(np.float64) / 1000.0
    n_out = int(np.floor(t_src[-1] * cfg.fps)) + 1
    t_dst = np.arange(n_out, dtype=np.float64) / cfg.fps

    xy = game.xy[sl].copy()
    ball = game.ball[sl].copy()
    if span.side == RIGHT:
        xy[..., 0] = COURT_LENGTH_FT - xy[..., 0]
        xy[..., 1] = COURT_WIDTH_FT - xy[..., 1]
        ball[:, 0] = COURT_LENGTH_FT - ball[:, 0]
        ball[:, 1] = COURT_WIDTH_FT - ball[:, 1]

    if offense is None:
        offense = assign_offense(game, span)
    team_ids = game.team_ids[span.start]
    defense_candidates = {int(t) for t in team_ids} - {offense}
    defense = defense_candidates.pop()
    tracks = tuple(
        Track(
            player_id=int(game.player_ids[span.start, j]),
            team_id=int(team_ids[j]),
            xy=_resample(t_src, xy[:, j], t_dst),
        )
        for j in range(N_PLAYERS)
    )
    return Possession(
        game_id=game.game_id,
        possession_id=possession_id,
        period=int(game.period[span.start]),
        fps=cfg.fps,
        offense_team_id=offense,
        defense_team_id=defense,
        tracks=tracks,
        ball=_resample(t_src, ball, t_dst),
        start_game_clock=float(game.game_clock[span.start]),
        meta={
            "source": "sportvu",
            "side": "left" if span.side == LEFT else "right",
            "start_unix_ms": str(int(game.unix_ms[span.start])),
            **(meta or {}),
        },
    )


def segmentation_summary(game: RawGame, spans: Sequence[Span]) -> dict[str, float]:
    """Frame accounting for logging: why frames were not used."""
    running = clock_running(game)
    side = court_side(game)
    in_span = sum(len(s) for s in spans)
    return {
        "frames_total": float(game.n_frames),
        "frames_invalid": float(np.sum(~game.valid)),
        "frames_clock_stopped": float(np.sum(game.valid & ~running)),
        "frames_mixed_side": float(np.sum(game.valid & running & (side == MIXED))),
        "frames_in_spans": float(in_span),
        "n_spans": float(len(spans)),
    }


def load_possessions(path: Path, cfg: SegmentConfig | None = None) -> list[Possession]:
    """Load one game file and return its half-court possessions."""
    cfg = cfg or SegmentConfig()
    game = load_game(path)
    return [to_possession(game, s, i, cfg) for i, s in enumerate(segment_half_court(game, cfg))]
