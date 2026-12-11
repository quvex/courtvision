"""PBP-bounded segmentation on tiny synthetic games (25 Hz, clock 700 s at frame 0)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from sportvu_fixtures import AWAY, HOME, make_game, make_moment

from courtvision.data.pbp import MsgType, PbpEvent
from courtvision.data.segment_pbp import (
    PbpSegmentConfig,
    find_boundaries,
    offense_from_event,
    segment_possessions,
)
from courtvision.data.sportvu import RawGame, parse_game

GAME_ID = "0000000001"


def clock_at(i: int) -> float:
    return 700.0 - i * 0.04


def event(
    eventnum: int,
    msg_type: int,
    *,
    frame: int,
    team: int,
    player: int | None = None,
    action: int = 0,
    lag_s: float = 1.0,
) -> PbpEvent:
    """A PBP event whose whole-second clock is ``lag_s`` behind the tracking clock at ``frame``."""
    return PbpEvent(
        game_id=GAME_ID,
        eventnum=eventnum,
        msg_type=msg_type,
        action_type=action,
        period=1,
        clock_s=float(math.floor(clock_at(frame) - lag_s)),
        description=f"event {eventnum}",
        player1_id=player,
        player1_team_id=team,
        player2_team_id=None,
    )


def game_from(frames: list[dict[str, Any]]) -> RawGame:
    return parse_game(make_game([make_moment(i, **kw) for i, kw in enumerate(frames)]))


def _cfg(**kw: Any) -> PbpSegmentConfig:
    return PbpSegmentConfig(**{"min_halfcourt_s": 5.0, **kw})


def test_offense_from_event() -> None:
    teams = [HOME, AWAY]
    shot = event(1, MsgType.MISSED_FG, frame=0, team=HOME, player=1)
    assert offense_from_event(shot, teams) == HOME
    defensive_foul = event(2, MsgType.FOUL, frame=0, team=AWAY, action=1)
    assert offense_from_event(defensive_foul, teams) == HOME
    offensive_foul = event(3, MsgType.FOUL, frame=0, team=HOME, action=4)
    assert offense_from_event(offensive_foul, teams) == HOME
    turnover = event(4, MsgType.TURNOVER, frame=0, team=AWAY, action=1)
    assert offense_from_event(turnover, teams) == AWAY


def test_miss_then_offensive_rebound_gives_two_possessions() -> None:
    frames: list[dict[str, Any]] = [{"ball_carrier": 1} for _ in range(200)]
    frames += [{"ball_carrier": 1, "ball_z": 12.0} for _ in range(6)]  # shot in flight
    frames += [{"ball_carrier": 2} for _ in range(144)]  # pid 2 rebounds and goes up
    frames += [{"ball_carrier": 2, "ball_z": 12.0} for _ in range(6)]
    frames += [{"ball_carrier": 2} for _ in range(20)]
    game = game_from(frames)
    events = [
        event(10, MsgType.MISSED_FG, frame=199, team=HOME, player=1),
        event(11, MsgType.REBOUND, frame=206, team=HOME, player=2),
        event(12, MsgType.MADE_FG, frame=349, team=HOME, player=2),
    ]
    result = segment_possessions(game, events, _cfg())
    assert [b.end for b in result.boundaries] == [199, 349]  # last frame in hand
    first, second = result.possessions
    assert (first.possession_id, second.possession_id) == (10, 12)
    assert first.offense_team_id == HOME and second.offense_team_id == HOME
    assert first.n_frames == 199  # frames 1..199 (frame 0 has no "clock running" evidence)
    assert second.n_frames == 349 - 206 + 1  # starts when pid 2 controls the rebound
    assert second.meta["end_event"] == "made_fg"
    assert second.meta["end_player_id"] == "2"
    assert second.meta["offense_vote_agrees"] == "true"
    assert first.meta["shot_clock_start"] == "23.96"  # frame 1; the fixture's clock runs down
    assert first.meta["shot_clock_end"] == f"{24.0 - 199 * 0.04:.2f}"
    assert result.stats["kept"] == 2
    assert [(c.event.eventnum, c.outcome) for c in result.candidates] == [
        (10, "kept"),
        (12, "kept"),
    ]


def test_defensive_rebound_then_live_ball_steal_on_right_side() -> None:
    frames: list[dict[str, Any]] = [{"ball_carrier": 1} for _ in range(150)]
    frames += [{"ball_carrier": 1, "ball_z": 12.0} for _ in range(6)]
    frames += [{"ball_carrier": 6, "side_x": 60.0} for _ in range(174)]  # AWAY attacks x=94
    frames += [{"ball_carrier": 1, "side_x": 60.0} for _ in range(20)]  # HOME steals at 330
    game = game_from(frames)
    events = [
        event(20, MsgType.MISSED_FG, frame=149, team=HOME, player=1),
        event(21, MsgType.REBOUND, frame=156, team=AWAY, player=6),
        event(22, MsgType.TURNOVER, frame=330, team=AWAY, player=6, action=1, lag_s=0.0),
    ]
    result = segment_possessions(game, events, _cfg())
    away = result.possessions[-1]
    assert away.possession_id == 22 and away.offense_team_id == AWAY
    assert result.boundaries[-1].end == 329
    assert away.meta["side"] == "right"  # no AWAY shots: it attacks the basket HOME doesn't
    offense_x = away.positions(AWAY)[..., 0]
    assert np.all(offense_x < 47)  # rotated to attack the left basket
    assert away.meta["halfcourt_entry_frame"] == "0"


@pytest.mark.parametrize(("fouler", "action"), [(AWAY, 1), (HOME, 4)])
def test_foul_ends_at_clock_stop(fouler: int, action: int) -> None:
    frames: list[dict[str, Any]] = [{} for _ in range(250)]
    frames += [{"game_clock": clock_at(249)} for _ in range(30)]  # whistle: clock stops
    game = game_from(frames)
    events = [event(30, MsgType.FOUL, frame=249, team=fouler, action=action, lag_s=0.0)]
    result = segment_possessions(game, events, _cfg())
    assert [b.end for b in result.boundaries] == [249]
    assert result.possessions[0].offense_team_id == HOME


def test_foul_without_clock_stop_is_unresolved() -> None:
    game = game_from([{} for _ in range(250)])
    events = [event(31, MsgType.FOUL, frame=200, team=AWAY, action=11, lag_s=0.0)]
    boundaries, unresolved = find_boundaries(game, events, _cfg())
    assert boundaries == []
    assert [(c.kind, c.outcome) for c in unresolved] == [("foul", "not_located")]


def test_backcourt_frames_kept_and_halfcourt_minimum() -> None:
    frames: list[dict[str, Any]] = [{"side_x": 60.0} for _ in range(100)]  # bringing it up
    frames += [{"side_x": 20.0} for _ in range(180)]
    frames += [{"side_x": 20.0, "ball_z": 12.0} for _ in range(6)]
    game = game_from(frames)
    events = [event(40, MsgType.MADE_FG, frame=279, team=HOME, player=1)]
    poss = segment_possessions(game, events, _cfg()).possessions[0]
    assert poss.meta["halfcourt_entry_frame"] == "99"  # possession starts at frame 1
    assert np.nanmax(poss.positions()[..., 0]) > 47  # backcourt kept
    result = segment_possessions(game, events, _cfg(min_halfcourt_s=8.0))  # only 7.2 s
    assert result.possessions == [] and result.stats["dropped_short_halfcourt"] == 1
    (candidate,) = result.candidates
    assert candidate.outcome == "short_halfcourt"
    assert candidate.halfcourt_s is not None and 7.0 < candidate.halfcourt_s < 7.3


def test_wrong_game_raises() -> None:
    game = game_from([{} for _ in range(10)])
    other = PbpEvent("0021500504", 1, 1, 0, 1, 700.0, "", 1, HOME, None)
    with pytest.raises(ValueError, match="PBP is for game"):
        segment_possessions(game, [other])
