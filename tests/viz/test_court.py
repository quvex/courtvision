import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from courtvision.schema import Possession, Track
from courtvision.viz.court import draw_half_court, plot_possession, three_point_break_x


def test_three_point_break_is_about_14_ft() -> None:
    assert three_point_break_x() == pytest.approx(14.2, abs=0.05)


def test_draw_half_court_sets_limits() -> None:
    fig, ax = plt.subplots()
    draw_half_court(ax)
    assert ax.get_xlim() == (-1, 48)
    assert len(ax.patches) >= 7
    plt.close(fig)


def test_plot_possession_runs() -> None:
    xy = np.column_stack([np.linspace(30, 10, 5), np.full(5, 25.0)])
    p = Possession(
        game_id="g",
        possession_id=0,
        period=1,
        fps=5.0,
        offense_team_id=1,
        defense_team_id=2,
        tracks=(Track(1, 1, xy), Track(2, 2, xy + 1.0)),
        ball=np.column_stack([xy, np.full(5, 4.0)]),
    )
    fig, ax = plt.subplots()
    plot_possession(p, ax, names={1: "Kyle Lowry"})
    texts = [t.get_text() for t in ax.texts]
    assert "Lowry" in texts
    assert ax.get_title(loc="left").startswith("game g")
    plt.close(fig)
