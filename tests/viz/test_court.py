import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from courtvision.schema import Possession, Track
from courtvision.viz.court import (
    draw_half_court,
    plot_possession,
    three_point_break_x,
    time_gradient_colors,
)


def test_three_point_break_is_about_14_ft() -> None:
    assert three_point_break_x() == pytest.approx(14.2, abs=0.05)


def test_draw_half_court_sets_limits() -> None:
    fig, ax = plt.subplots()
    draw_half_court(ax)
    assert ax.get_xlim() == (-1, 48)
    assert len(ax.patches) >= 7
    plt.close(fig)


def _possession(xy: np.ndarray) -> Possession:
    return Possession(
        game_id="g",
        possession_id=0,
        period=1,
        fps=5.0,
        offense_team_id=1,
        defense_team_id=2,
        tracks=(Track(1, 1, xy), Track(2, 2, xy + 1.0)),
        ball=np.column_stack([xy, np.full(len(xy), 4.0)]),
    )


def test_plot_possession_runs() -> None:
    p = _possession(np.column_stack([np.linspace(30, 10, 5), np.full(5, 25.0)]))
    fig, ax = plt.subplots()
    plot_possession(p, ax, names={1: "Kyle Lowry"})
    texts = [t.get_text() for t in ax.texts]
    assert "Lowry" in texts
    assert ax.get_title(loc="left").startswith("game g")
    plt.close(fig)


def test_time_gradient_goes_light_to_dark_and_ends_at_base() -> None:
    colors = time_gradient_colors("#257de0", 10)
    lightness = colors[:, :3].sum(axis=1)
    assert np.all(np.diff(lightness) < 0)  # strictly darker over time
    np.testing.assert_allclose(colors[-1, :3], [0x25 / 255, 0x7D / 255, 0xE0 / 255])
    assert colors.shape == (10, 4) and np.all(colors[:, 3] == 1.0)


def test_full_court_drawn_and_limits_cover_out_of_bounds() -> None:
    xy = np.column_stack([np.linspace(70, -6, 5), np.linspace(25, 52.4, 5)])
    fig, ax = plt.subplots()
    plot_possession(_possession(xy), ax)
    x0, x1 = ax.get_xlim()
    _, y1 = ax.get_ylim()
    assert x0 <= -6 and x1 >= 94 and y1 >= 52.4
    plt.close(fig)


def test_half_court_only_when_all_positions_in_half() -> None:
    fig, ax = plt.subplots()
    plot_possession(_possession(np.column_stack([np.linspace(30, 10, 5), np.full(5, 25.0)])), ax)
    assert ax.get_xlim() == (-1, 48)
    plt.close(fig)
