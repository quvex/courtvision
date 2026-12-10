import numpy as np
import pytest
from feature_helpers import make_possession, still

from courtvision.features import extract_features
from courtvision.features.screens import close_approaches, screen_features
from courtvision.schema import Possession


def _screen_possession() -> Possession:
    """Handler (id 1) holds the ball at (20, 25). Screener (id 2) walks from (30, 25) to
    (21, 25), stays 3 frames, then leaves. Player 3 stays far away in the corner."""
    n = 10
    handler = still(20, 25, n)
    screener_x = [30, 27, 25, 21, 21, 21, 25, 27, 30, 30]
    screener = np.column_stack([screener_x, np.full(n, 25.0)])
    corner = still(3, 3, n)
    ball = np.column_stack([handler, np.full(n, 4.0)])
    return make_possession([handler, screener, corner], ball=ball, fps=10.0)


def test_scripted_approach_triggers_exactly_one_event() -> None:
    p = _screen_possession()
    events = close_approaches(p, dist_ft=4.0, min_duration_s=0.3)
    assert len(events) == 1
    e = events[0]
    assert (e.start, e.stop, e.handler_id, e.screener_id) == (3, 6, 1, 2)
    assert e.min_dist_ft == pytest.approx(1.0)


def test_too_short_approach_ignored() -> None:
    p = _screen_possession()
    assert close_approaches(p, dist_ft=4.0, min_duration_s=0.5) == []


def test_approach_to_non_handler_ignored() -> None:
    n = 5
    a, b = still(20, 20, n), still(21, 20, n)  # a and b close together...
    ball = np.column_stack([still(40, 40, n), np.full(n, 4.0)])  # ...but nobody has the ball
    assert close_approaches(make_possession([a, b], ball=ball)) == []


def test_screen_features_and_extract_features() -> None:
    p = _screen_possession()
    assert screen_features(p) == {"n_close_approaches": 1.0, "n_distinct_screeners": 1.0}
    f = extract_features(p)
    assert f["n_close_approaches"] == 1.0
    assert f["duration_s"] == pytest.approx(1.0)
    assert all(isinstance(v, float) for v in f.values())
