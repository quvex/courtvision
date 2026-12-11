"""Each rule on a tiny scripted possession at 10 fps. Basket at (5.25, 25)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
from feature_helpers import make_possession, still

from courtvision.labels.rules import label_possession
from courtvision.schema import Possession

FPS = 10.0
FAR = [(40.0, 3.0), (40.0, 47.0), (3.0, 3.0)]  # corners/top: far from the action


def line(a: tuple[float, float], b: tuple[float, float], n: int) -> np.ndarray:
    return np.column_stack([np.linspace(a[0], b[0], n), np.linspace(a[1], b[1], n)])


def build(
    offense: Sequence[np.ndarray],
    holder: Sequence[int | None],
    defense: Sequence[np.ndarray] = (),
    end_player: int | None = None,
) -> Possession:
    """``holder[t]`` is the index of the offensive player holding the ball (None: in the air)."""
    n = len(holder)
    ball = np.zeros((n, 3))
    for t, h in enumerate(holder):
        if h is None:  # pass in the air: between the previous and next holder, high
            ball[t] = [*ball[t - 1, :2], 12.0]
        else:
            ball[t] = [offense[h][t, 0] + 0.5, offense[h][t, 1], 4.0]
    defense = list(defense) or [still(45.0, 25.0, n)]
    p = make_possession(offense, defense, ball=ball, fps=FPS)
    if end_player is not None:
        p = replace(p, meta={"end_player_id": str(end_player + 1)})  # ids are 1-based
    return p


def fillers(n: int, k: int = 3) -> list[np.ndarray]:
    return [still(*FAR[i], n) for i in range(k)]


def test_handoff() -> None:
    n = 40
    a = np.vstack([line((30, 25), (22, 25), 20), still(22, 25, 20)])
    b = np.vstack([line((14, 22), (21, 23), 20), line((21, 23), (10, 25), 20)])  # 1.4 ft at swap
    result = label_possession(build([a, b, *fillers(n)], [0] * 20 + [1] * 20, end_player=1))
    assert result.label == "handoff", result.reason
    assert "handed #1 -> #2" in result.reason


def _pnr(screen_ft: float, drive: bool = True) -> Possession:
    n = 40
    end = (12, 25) if drive else (30, 25)
    a = np.vstack([still(30, 25, 18), line((30, 25), end, 22)])
    screener = np.vstack(
        [
            line((20, 35), (30, 25 + screen_ft), 10),
            still(30, 25 + screen_ft, 8),
            line((30, 25 + screen_ft), (20, 40), 22),
        ]
    )
    return build([a, screener, *fillers(n)], [0] * n, end_player=0)


def test_pick_and_roll_with_drive() -> None:
    result = label_possession(_pnr(screen_ft=3.0))
    assert result.label == "pick_and_roll", result.reason
    assert "screen by #2" in result.reason and "drive" in result.reason


def test_screen_too_far_is_not_pick_and_roll() -> None:
    result = label_possession(_pnr(screen_ft=6.0))
    assert result.label == "other"  # held 4 s but a teammate came within 8 ft: not isolation


def _kick_out(extra_pass: bool) -> Possession:
    n = 36
    a = still(30, 25, n)
    screener = np.vstack(
        [line((20, 35), (30, 28), 10), still(30, 28, 8), line((30, 28), (20, 40), 18)]
    )
    corner = still(8, 3, n)
    wing = still(25, 45, n)
    if extra_pass:  # A -> wing -> corner: two passes after the screen
        holder = [0] * 20 + [None] * 2 + [3] * 6 + [None] * 2 + [2] * 6
    else:  # A -> corner: one pass
        holder = [0] * 20 + [None] * 4 + [2] * 12
    return build([a, screener, corner, wing], holder, end_player=2)


def test_kick_out_one_pass_after_screen_is_pick_and_roll() -> None:
    result = label_possession(_kick_out(extra_pass=False))
    assert result.label == "pick_and_roll", result.reason
    assert "kick-out to #3" in result.reason


def test_two_passes_after_screen_is_not_pick_and_roll() -> None:
    result = label_possession(_kick_out(extra_pass=True))
    assert result.label == "other" and "closeout" in result.reason


def _post(defender_behind: bool) -> Possession:
    n = 40
    passer = still(30, 40, n)
    post = np.vstack([still(15, 30, 15), line((15, 30), (11, 27), 25)])  # catch ~11 ft out
    shift = -2.5 if defender_behind else 2.5  # towards / away from the basket
    d = np.vstack([still(15 + shift, 30, 15), line((15 + shift, 30), (11 + shift, 27), 25)])
    holder = [0] * 10 + [None] * 5 + [1] * 25
    return build([passer, post, *fillers(n)], holder, defense=[d], end_player=1)


def test_post_up() -> None:
    result = label_possession(_post(defender_behind=True))
    assert result.label == "post_up", result.reason
    assert "defender behind" in result.reason


def test_defender_in_front_is_not_post_up() -> None:
    assert label_possession(_post(defender_behind=False)).label == "other"


def test_off_ball_screen() -> None:
    n = 30
    passer = still(32, 25, n)
    shooter = np.vstack([line((8, 10), (22, 38), 15), still(22, 38, 15)])  # ~19 ft/s cut
    screener = still(14, 23, n)  # the cut passes right by
    holder = [0] * 12 + [None] * 3 + [1] * 15
    result = label_possession(
        build([passer, shooter, screener, still(40, 3, n)], holder, end_player=1)
    )
    assert result.label == "off_ball_screen", result.reason
    assert "screen by #3 for #2" in result.reason


def test_isolation_and_short_hold_is_closeout() -> None:
    n = 40
    a = np.vstack([still(30, 25, 30), line((30, 25), (10, 25), 10)])
    iso = label_possession(build([a, *fillers(n)], [0] * n, end_player=0))
    assert iso.label == "isolation", iso.reason
    short = label_possession(build([a[:25], *fillers(25)], [0] * 25, end_player=0))
    assert short.label == "other" and "closeout" in short.reason


def test_no_handler_is_other() -> None:
    n = 10
    p = make_possession([still(20, 25, n)], ball=np.column_stack([still(40, 40, n), np.full(n, 4)]))
    assert label_possession(p).reason == "no ball handler detected"


def test_names_used_in_reason() -> None:
    n = 40
    a = np.vstack([still(30, 25, 30), line((30, 25), (10, 25), 10)])
    result = label_possession(
        build([a, *fillers(n)], [0] * n, end_player=0), names={1: "Kyle Lowry"}
    )
    assert result.reason.startswith("Lowry held")
