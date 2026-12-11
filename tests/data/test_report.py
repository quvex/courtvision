from __future__ import annotations

from collections import Counter
from typing import Any

from sportvu_fixtures import AWAY, HOME, make_game, make_moment

from courtvision.data.pbp import MsgType, PbpEvent
from courtvision.data.report import (
    REASON_KEYS,
    classify,
    drop_table,
    followed_by_free_throws,
    group_table,
    in_tracking_gap,
)
from courtvision.data.segment_pbp import Candidate, PbpSegmentConfig
from courtvision.data.sportvu import parse_game

CFG = PbpSegmentConfig()


def ev(num: int, msg: int, clock: float = 690.0, team: int = HOME, action: int = 0) -> PbpEvent:
    return PbpEvent("0000000001", num, msg, action, 1, clock, f"e{num}", 1, team, None)


def _game(jump_at: int | None = None) -> Any:
    """100 frames of running clock from 700 s; optionally the clock jumps 10 s at a frame."""
    moments = []
    for i in range(100):
        gc = 700.0 - i * 0.04 - (10.0 if jump_at is not None and i >= jump_at else 0.0)
        moments.append(make_moment(i, game_clock=gc))
    return parse_game(make_game(moments))


def test_in_tracking_gap() -> None:
    game = _game(jump_at=50)  # clock goes 698.04 -> 688.0: no data for 698-688
    assert in_tracking_gap(game, ev(1, MsgType.MADE_FG, clock=692.0), CFG.clock_offset_window_s)
    assert not in_tracking_gap(game, ev(1, MsgType.MADE_FG, clock=699.0), (-0.5, 0.5))
    assert in_tracking_gap(
        game, PbpEvent("0000000001", 1, 1, 0, 2, 600.0, "", 1, HOME, None), (0, 1)
    )


def test_followed_by_free_throws_skips_subs_and_timeouts() -> None:
    events = [ev(1, MsgType.FOUL), ev(2, MsgType.SUBSTITUTION), ev(3, MsgType.FREE_THROW)]
    assert followed_by_free_throws(events, 0)
    assert not followed_by_free_throws([ev(1, MsgType.FOUL), ev(2, MsgType.MADE_FG)], 0)


def test_classify_each_reason() -> None:
    game = _game(jump_at=50)
    events = [
        ev(1, MsgType.MISSED_FG, clock=699.0),  # located, kept
        ev(2, MsgType.MADE_FG, clock=699.0),  # tip-in right after the miss: no live play
        ev(3, MsgType.FOUL, clock=699.0, team=AWAY),  # foul right after: free throws follow
        ev(4, MsgType.FREE_THROW, clock=699.0),
        ev(5, MsgType.TURNOVER, clock=699.0, action=5),  # "Foul Turnover" duplicate
        ev(6, MsgType.MADE_FG, clock=692.0),  # inside the tracking gap
        ev(7, MsgType.MISSED_FG, clock=679.0),  # not located; window 677-687 has data
        ev(8, MsgType.MADE_FG, clock=680.0),  # short putback after a miss by the same team
        ev(9, MsgType.MADE_FG, clock=680.0, team=AWAY),  # short, other team
    ]
    candidates = [
        Candidate(events[0], "missed_fg", "kept", end=10, run_start=1),
        Candidate(events[1], "made_fg", "offense_never_controls", end=11, run_start=11),
        Candidate(events[2], "foul", "no_live_play", end=12),
        Candidate(events[4], "turnover", "not_located"),
        Candidate(events[5], "made_fg", "not_located"),
        Candidate(events[6], "missed_fg", "not_located"),
        Candidate(events[7], "made_fg", "short_halfcourt", end=30, run_start=13, halfcourt_s=2.0),
        Candidate(events[8], "made_fg", "short_halfcourt", end=60, run_start=50, halfcourt_s=1.0),
    ]
    reasons = classify(game, events, candidates, CFG)
    assert reasons == [
        "kept",
        "short_putback",  # tip-in after the miss of candidate 1
        "free_throw_trip",
        "duplicate_foul_turnover",
        "tracking_gap",
        "not_located_other",
        "short_halfcourt",  # previous *located* candidate is the foul, not a miss
        "short_halfcourt",
    ]
    assert set(reasons) <= set(REASON_KEYS)


def test_short_possession_after_a_time_gap_is_gap_cut() -> None:
    moments = [make_moment(i) for i in range(50)]
    moments += [make_moment(i, game_clock=700.0 - i * 0.04) for i in range(150, 200)]  # 4 s gap
    game = parse_game(make_game(moments))
    c = Candidate(ev(1, MsgType.MADE_FG), "made_fg", "short_halfcourt", 99, 50, 1.9)
    assert classify(game, [c.event], [c], CFG) == ["short_gap_cut"]


def test_tables_add_up() -> None:
    counts = {"g1": Counter({"kept": 3, "short_halfcourt": 1}), "g2": Counter({"kept": 1})}
    table = drop_table(counts)
    assert "| Candidates (possession-ending PBP events) | 4 | 1 | 5 |" in table
    assert "4 (80.0%)" in table  # total kept
    summary = group_table(counts["g1"] + counts["g2"])
    assert "| Kept | 4 | 80.0% |" in summary
