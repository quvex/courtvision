import numpy as np
import pytest
from feature_helpers import make_possession, still

from courtvision.features.kinematics import speed_features, speeds, velocities


def test_straight_line_constant_speed() -> None:
    xy = np.column_stack([np.arange(5) * 2.0, np.zeros(5)])  # 2 ft per frame
    np.testing.assert_allclose(speeds(xy, fps=25.0), 50.0)
    np.testing.assert_allclose(velocities(xy, fps=25.0)[:, 1], 0.0)


def test_diagonal_speed() -> None:
    xy = np.column_stack([np.arange(3) * 3.0, np.arange(3) * 4.0])
    np.testing.assert_allclose(speeds(xy, fps=1.0), 5.0)


def test_single_frame_and_nan() -> None:
    assert np.isnan(speeds(np.array([[1.0, 2.0]]), 1.0)).all()
    xy = np.array([[0.0, 0], [1, 0], [np.nan, np.nan], [3, 0], [4, 0]])
    s = speeds(xy, 1.0)
    assert np.isnan(s[1]) and np.isnan(s[3]) and s[0] == pytest.approx(1.0)


def test_speed_features() -> None:
    runner = np.column_stack([np.arange(4) * 12.0, np.zeros(4)])  # 12 ft/s
    p = make_possession([runner, still(5, 5, 4)], [still(1, 1, 4)])
    f = speed_features(p)
    assert f["off_speed_mean"] == pytest.approx(6.0)
    assert f["off_speed_max"] == pytest.approx(12.0)
    assert f["off_frac_fast"] == pytest.approx(0.5)
    assert f["def_speed_mean"] == pytest.approx(0.0)
