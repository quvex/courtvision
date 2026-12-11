import math

import numpy as np
import pytest
from feature_helpers import make_possession, still

from courtvision.features import extract_features
from courtvision.features.screens import screen_features, teammate_distance_to_handler
from courtvision.schema import Possession

# Screener walks 10 -> 2 -> 10 ft from the handler in 2 ft steps at 1 fps.
DISTANCES = [10, 8, 6, 4, 2, 4, 6, 8, 10]


def _screen_possession() -> Possession:
    """Handler (id 1) holds the ball at (20, 25). Screener (id 2) approaches along x and leaves.
    Player 3 stays far away in the corner."""
    n = len(DISTANCES)
    handler = still(20, 25, n)
    screener = np.column_stack([20.0 + np.array(DISTANCES, float), np.full(n, 25.0)])
    corner = still(3, 3, n)
    ball = np.column_stack([handler, np.full(n, 4.0)])
    return make_possession([handler, screener, corner], ball=ball, fps=1.0)


def test_distance_profile_follows_the_screener() -> None:
    d = teammate_distance_to_handler(_screen_possession())
    np.testing.assert_allclose(d, DISTANCES)


def test_time_within_each_radius_is_exact() -> None:
    f = screen_features(_screen_possession())
    assert f["min_teammate_dist_to_handler"] == pytest.approx(2.0)
    assert f["time_within_4ft_s"] == 3.0  # 4, 2, 4
    assert f["time_within_6ft_s"] == 5.0
    assert f["time_within_8ft_s"] == 7.0


def test_no_handler_gives_nan_distance_and_zero_time() -> None:
    n = 5
    a, b = still(20, 20, n), still(21, 20, n)  # close together, but nobody has the ball
    ball = np.column_stack([still(40, 40, n), np.full(n, 4.0)])
    f = screen_features(make_possession([a, b], ball=ball))
    assert math.isnan(f["min_teammate_dist_to_handler"])
    assert f["time_within_4ft_s"] == 0.0


def test_extract_features_includes_screen_features() -> None:
    f = extract_features(_screen_possession())
    assert f["time_within_6ft_s"] == 5.0
    assert "n_close_approaches" not in f
    assert f["duration_s"] == pytest.approx(9.0)
    assert all(isinstance(v, float) for v in f.values())
