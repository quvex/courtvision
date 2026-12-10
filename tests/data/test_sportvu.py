"""SportVU parsing/segmentation tests on tiny synthetic games built in code (no real data)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from courtvision.data.sportvu import (
    LEFT,
    MIXED,
    RIGHT,
    SegmentConfig,
    Span,
    assign_offense,
    court_side,
    load_possessions,
    parse_game,
    segment_half_court,
    segmentation_summary,
    to_possession,
)

HOME, AWAY = 100, 200
HOME_PIDS = [1, 2, 3, 4, 5]
AWAY_PIDS = [6, 7, 8, 9, 10]
DT_MS = 40  # 25 Hz
T0 = 1_000_000


def _moment(
    i: int,
    *,
    period: int = 1,
    side_x: float = 20.0,
    shot_clock: float | None = None,
    game_clock: float | None = None,
    ball_carrier: int = 1,
    drop_ball: bool = False,
    home_pids: list[int] | None = None,
) -> list[Any]:
    """Frame i: all players spread around x=side_x, the ball on ``ball_carrier``."""
    gc = 700.0 - i * DT_MS / 1000 if game_clock is None else game_clock
    sc = 24.0 - i * DT_MS / 1000 if shot_clock is None else shot_clock
    rows: list[list[float]] = []
    pids = home_pids or HOME_PIDS
    for k, pid in enumerate(pids):
        rows.append([HOME, pid, side_x + k, 10.0 + 5 * k, 0.0])
    for k, pid in enumerate(AWAY_PIDS):
        rows.append([AWAY, pid, side_x + k + 1, 12.0 + 5 * k, 0.0])
    if not drop_ball:
        carrier = next(r for r in rows if r[1] == ball_carrier)
        rows.insert(0, [-1, -1, carrier[2] + 0.1, carrier[3], 4.0])
    return [period, T0 + i * DT_MS, gc, sc, None, rows]


def _game(moments: list[list[Any]], *, split_events: bool = True) -> dict[str, Any]:
    def team(tid: int, pids: list[int], abbr: str) -> dict[str, Any]:
        return {
            "teamid": tid,
            "abbreviation": abbr,
            "players": [{"playerid": p, "firstname": "P", "lastname": str(p)} for p in pids],
        }

    teams = {"home": team(HOME, HOME_PIDS, "HHH"), "visitor": team(AWAY, AWAY_PIDS, "AAA")}
    if split_events:  # overlapping events, like real SportVU: each moment appears twice
        half = len(moments) // 2
        events = [
            {"eventId": "1", **teams, "moments": moments[: half + 10]},
            {"eventId": "2", **teams, "moments": moments[half - 10 :]},
        ]
    else:
        events = [{"eventId": "1", **teams, "moments": moments}]
    return {"gameid": "0000000001", "gamedate": "2016-01-01", "events": events}


def _cfg(**kw: Any) -> SegmentConfig:
    return SegmentConfig(**{"min_duration_s": 1.0, **kw})


# ---------------------------------------------------------------------------- parsing


def test_parse_dedupes_overlapping_events_and_sorts() -> None:
    moments = [_moment(i) for i in range(100)]
    raw = parse_game(_game(moments))
    assert raw.n_frames == 100
    assert np.all(np.diff(raw.unix_ms) == DT_MS)
    assert raw.teams == {HOME: "HHH", AWAY: "AAA"}
    assert raw.players[6] == "P 6"


def test_parse_ball_and_sorted_player_columns() -> None:
    raw = parse_game(_game([_moment(0, ball_carrier=3)], split_events=False))
    assert raw.valid[0]
    assert list(raw.player_ids[0]) == HOME_PIDS + AWAY_PIDS
    assert list(raw.team_ids[0]) == [HOME] * 5 + [AWAY] * 5
    np.testing.assert_allclose(raw.ball[0], [22.1, 20.0, 4.0])


def test_missing_ball_frame_is_invalid_and_none_shot_clock_is_nan() -> None:
    m = _moment(0, drop_ball=True)
    m[3] = None
    raw = parse_game(_game([m], split_events=False))
    assert not raw.valid[0]
    assert np.isnan(raw.shot_clock[0])
    assert np.all(raw.player_ids[0] == -1)


# ----------------------------------------------------------------------- segmentation


def test_single_clean_possession() -> None:
    raw = parse_game(_game([_moment(i) for i in range(100)]))
    spans = segment_half_court(raw, _cfg())
    # frame 0 is dropped: "clock running" needs a previous frame to compare with
    assert spans == [Span(1, 100, LEFT)]


def test_split_on_shot_clock_reset() -> None:
    moments = [_moment(i) for i in range(60)]
    moments += [_moment(i, shot_clock=24.0 - (i - 60) * 0.04) for i in range(60, 120)]
    spans = segment_half_court(parse_game(_game(moments)), _cfg())
    assert [(s.start, s.stop) for s in spans] == [(1, 60), (60, 120)]


def test_crossing_half_court_ends_span() -> None:
    moments = [_moment(i, side_x=20.0) for i in range(50)]
    moments += [_moment(i, side_x=44.0) for i in range(50, 60)]  # straddles x=47
    moments += [_moment(i, side_x=60.0) for i in range(60, 120)]
    raw = parse_game(_game(moments))
    side = court_side(raw)
    assert side[0] == LEFT and side[55] == MIXED and side[100] == RIGHT
    spans = segment_half_court(raw, _cfg())
    assert [(s.start, s.stop, s.side) for s in spans] == [(1, 50, LEFT), (60, 120, RIGHT)]


def test_short_spans_dropped() -> None:
    raw = parse_game(_game([_moment(i) for i in range(20)]))  # 0.76 s
    assert segment_half_court(raw, _cfg(min_duration_s=1.0)) == []


def test_stopped_clock_breaks_span() -> None:
    moments = [_moment(i) for i in range(50)]
    moments += [_moment(i, game_clock=698.0, shot_clock=20.0) for i in range(50, 70)]
    moments += [
        _moment(i, game_clock=698.0 - (i - 70) * 0.04, shot_clock=20.0 - (i - 70) * 0.04)
        for i in range(70, 120)
    ]
    spans = segment_half_court(parse_game(_game(moments)), _cfg())
    # frame 50 (clock 698.0 < 698.04) still runs; frames 51..70 are stopped; 70 restarts the
    # comparison baseline, so the clock is seen running again from frame 71.
    assert [(s.start, s.stop) for s in spans] == [(1, 51), (71, 120)]


def test_lineup_change_and_time_gap_break_span() -> None:
    moments = [_moment(i) for i in range(50)]
    moments += [_moment(i, home_pids=[1, 2, 3, 4, 11]) for i in range(50, 100)]
    late = [_moment(i) for i in range(100, 150)]
    for m in late:
        m[1] += 5_000  # 5 s gap in wall clock
    raw = parse_game(_game(moments + late))
    spans = segment_half_court(raw, _cfg())
    assert [(s.start, s.stop) for s in spans] == [(1, 50), (50, 100), (100, 150)]


def test_period_change_breaks_span() -> None:
    moments = [_moment(i) for i in range(50)] + [_moment(i, period=2) for i in range(50, 100)]
    spans = segment_half_court(parse_game(_game(moments)), _cfg())
    assert [(s.start, s.stop) for s in spans] == [(1, 50), (51, 100)]


# ------------------------------------------------------------------ possession output


def test_assign_offense_by_nearest_player() -> None:
    raw = parse_game(_game([_moment(i, ball_carrier=7) for i in range(60)]))
    assert assign_offense(raw, Span(1, 60, LEFT)) == AWAY


def test_to_possession_left_side() -> None:
    raw = parse_game(_game([_moment(i) for i in range(51)]))
    p = to_possession(raw, Span(0, 51, LEFT), possession_id=3, cfg=_cfg(fps=5.0))
    assert p.offense_team_id == HOME and p.defense_team_id == AWAY
    assert p.n_frames == 11  # 2.0 s at 5 fps, both ends included
    assert p.fps == 5.0 and p.possession_id == 3
    assert p.meta["side"] == "left"
    np.testing.assert_allclose(p.tracks[0].xy[0], [20.0, 10.0])
    assert p.ball is not None and p.ball.shape == (11, 3)


def test_right_side_possession_rotated_to_attack_left() -> None:
    raw = parse_game(_game([_moment(i, side_x=80.0) for i in range(51)]))
    p = to_possession(raw, Span(0, 51, RIGHT), possession_id=0, cfg=_cfg())
    np.testing.assert_allclose(p.tracks[0].xy[0], [94.0 - 80.0, 50.0 - 10.0])
    assert p.ball is not None
    np.testing.assert_allclose(p.ball[0, :2], [94.0 - 80.1, 50.0 - 10.0])
    assert np.nanmax(p.positions()[..., 0]) < 47.0


def test_resample_interpolates_between_samples() -> None:
    moments = [_moment(i) for i in range(3)]
    moments[1][5][1][2] = 30.0  # move player 1 (row index 1 after the ball) at frame 1
    raw = parse_game(_game(moments, split_events=False))
    p = to_possession(raw, Span(0, 3, LEFT), 0, _cfg(fps=50.0))
    assert p.n_frames == 5
    np.testing.assert_allclose(p.tracks[0].xy[:, 0], [20.0, 25.0, 30.0, 25.0, 20.0])


def test_summary_and_load_possessions(tmp_path: Path) -> None:
    moments = [_moment(i) for i in range(60)] + [_moment(60, drop_ball=True)]
    path = tmp_path / "game.json"
    path.write_text(json.dumps(_game(moments)))
    poss = load_possessions(path, _cfg())
    assert len(poss) == 1 and poss[0].game_id == "0000000001"
    raw = parse_game(_game(moments))
    s = segmentation_summary(raw, segment_half_court(raw, _cfg()))
    assert s["frames_total"] == 61
    assert s["frames_invalid"] == 1
    assert s["frames_in_spans"] == 59
    assert s["n_spans"] == 1
