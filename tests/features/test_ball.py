import numpy as np
from feature_helpers import make_possession, still

from courtvision.features.ball import (
    NO_HANDLER,
    HandlerChange,
    ball_features,
    ball_handler,
    handler_changes,
    stable_runs,
)


def _handoff() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Player 1 at (10,10) holds the ball for frames 0-3, the ball flies (4-5), player 2 at
    (20,10) holds it for frames 6-9."""
    p1, p2 = still(10, 10, 10), still(20, 10, 10)
    ball = np.array([[10, 10, 4]] * 4 + [[13, 10, 6], [17, 10, 6]] + [[20, 10, 4]] * 4, dtype=float)
    return p1, p2, ball


def test_ball_handler_scripted_pass() -> None:
    p1, p2, ball = _handoff()
    h = ball_handler(make_possession([p1, p2], ball=ball))
    assert h.tolist() == [1, 1, 1, 1, 1, 2, 2, 2, 2, 2]  # 13 ft is within 4 of 10; 17 of 20
    h_tight = ball_handler(make_possession([p1, p2], ball=ball), radius_ft=2.0)
    assert h_tight.tolist() == [1, 1, 1, 1, -1, -1, 2, 2, 2, 2]


def test_high_ball_has_no_handler_and_no_ball_data() -> None:
    p1, p2, ball = _handoff()
    ball[0, 2] = 15.0  # shot in the air
    assert ball_handler(make_possession([p1, p2], ball=ball))[0] == NO_HANDLER
    assert (ball_handler(make_possession([p1, p2])) == NO_HANDLER).all()


def test_defender_never_counts_as_handler() -> None:
    p1, _, ball = _handoff()
    h = ball_handler(make_possession([still(40, 40, 10)], [p1], ball=ball))
    assert (h == NO_HANDLER).all()


def test_handler_changes_debounced() -> None:
    #           1 1 1 | 2 (blip) | -1 | 1 1 | 3 3 3
    h = np.array([1, 1, 1, 2, -1, 1, 1, 3, 3, 3])
    assert stable_runs(h, min_frames=2) == [(0, 7, 1), (7, 10, 3)]
    assert handler_changes(h, min_frames=2) == [HandlerChange(7, 1, 3)]
    assert len(handler_changes(h, min_frames=1)) == 3  # 1->2, 2->1, 1->3


def test_ball_features_counts() -> None:
    p1, p2, ball = _handoff()
    f = ball_features(make_possession([p1, p2], ball=ball), min_frames=2)
    assert f["n_handler_changes"] == 1.0
    assert f["n_distinct_handlers"] == 2.0
    assert f["frac_frames_with_handler"] == 1.0
