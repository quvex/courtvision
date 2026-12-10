"""Half-court drawing and static possession plots (matplotlib).

The half court is drawn in the normalised frame used by :class:`~courtvision.schema.Possession`:
the basket is on the left at (5.25, 25) and the half-court line is at x = 47.
"""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, Rectangle

from courtvision.schema import (
    BASKET_X_FT,
    BASKET_Y_FT,
    CORNER_THREE_Y_FT,
    COURT_WIDTH_FT,
    HALF_COURT_FT,
    PAINT_LENGTH_FT,
    PAINT_WIDTH_FT,
    THREE_PT_RADIUS_FT,
    Possession,
)

LINE_COLOR = "#9c9c9c"
TEXT_COLOR = "#3d3d3d"
OFFENSE_COLOR = "#257de0"  # categorical slot 1 (blue)
DEFENSE_COLOR = "#f47230"  # categorical slot 2 (orange)
BALL_COLOR = "#6b6b6b"


def three_point_break_x() -> float:
    """x where the corner three-point line meets the arc."""
    return BASKET_X_FT + float(np.sqrt(THREE_PT_RADIUS_FT**2 - CORNER_THREE_Y_FT**2))


def draw_half_court(ax: Axes, *, color: str = LINE_COLOR, lw: float = 1.2) -> Axes:
    """Draw NBA half-court lines (basket on the left) onto ``ax`` and set equal aspect."""
    paint_y0 = BASKET_Y_FT - PAINT_WIDTH_FT / 2
    ax.add_patch(
        Rectangle((0, 0), HALF_COURT_FT, COURT_WIDTH_FT, color=color, lw=lw, fill=False)
    )  # boundary
    ax.add_patch(
        Rectangle((0, paint_y0), PAINT_LENGTH_FT, PAINT_WIDTH_FT, color=color, lw=lw, fill=False)
    )  # paint
    ax.add_patch(
        Circle((PAINT_LENGTH_FT, BASKET_Y_FT), 6.0, color=color, lw=lw, fill=False)
    )  # free-throw circle
    ax.add_patch(Circle((BASKET_X_FT, BASKET_Y_FT), 0.75, color=color, lw=lw, fill=False))  # rim
    ax.plot([4.0, 4.0], [BASKET_Y_FT - 3, BASKET_Y_FT + 3], color=color, lw=lw * 1.5)  # board
    ax.add_patch(  # restricted area
        Arc((BASKET_X_FT, BASKET_Y_FT), 8.0, 8.0, theta1=-90, theta2=90, color=color, lw=lw)
    )
    x_break = three_point_break_x()
    for y in (BASKET_Y_FT - CORNER_THREE_Y_FT, BASKET_Y_FT + CORNER_THREE_Y_FT):
        ax.plot([0, x_break], [y, y], color=color, lw=lw)  # corner threes
    theta = float(np.degrees(np.arcsin(CORNER_THREE_Y_FT / THREE_PT_RADIUS_FT)))
    ax.add_patch(
        Arc(
            (BASKET_X_FT, BASKET_Y_FT),
            2 * THREE_PT_RADIUS_FT,
            2 * THREE_PT_RADIUS_FT,
            theta1=-theta,
            theta2=theta,
            color=color,
            lw=lw,
        )
    )
    ax.add_patch(  # centre circle (half)
        Arc((HALF_COURT_FT, BASKET_Y_FT), 12.0, 12.0, theta1=90, theta2=270, color=color, lw=lw)
    )
    ax.set_xlim(-1, HALF_COURT_FT + 1)
    ax.set_ylim(-1, COURT_WIDTH_FT + 1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax


def plot_possession(
    possession: Possession,
    ax: Axes,
    *,
    title: str | None = None,
    names: dict[int, str] | None = None,
) -> Axes:
    """Plot player paths (offense blue, defense orange) and the ball path on a half court.

    Circles mark the start and the paths end in a filled triangle. Offensive players are
    direct-labelled at their end point with ``names`` (or their player id).
    """
    draw_half_court(ax)
    for track in possession.tracks:
        offense = track.team_id == possession.offense_team_id
        color = OFFENSE_COLOR if offense else DEFENSE_COLOR
        xy = track.xy
        ax.plot(xy[:, 0], xy[:, 1], color=color, lw=2 if offense else 1.2, alpha=0.9)
        ax.plot(*xy[0], "o", color=color, ms=8, mec="white", mew=1.5)
        ax.plot(*xy[-1], "^", color=color, ms=8, mec="white", mew=1.5)
        if offense and np.all(np.isfinite(xy[-1])):
            label = (names or {}).get(track.player_id, str(track.player_id))
            ax.annotate(
                label.split(" ")[-1],
                xy[-1],
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7,
                color=TEXT_COLOR,
            )
    if possession.ball is not None:
        ax.plot(possession.ball[:, 0], possession.ball[:, 1], "--", color=BALL_COLOR, lw=1)
    handles = [
        Line2D([], [], color=OFFENSE_COLOR, lw=2, label="offense"),
        Line2D([], [], color=DEFENSE_COLOR, lw=1.2, label="defense"),
        Line2D([], [], color=BALL_COLOR, lw=1, ls="--", label="ball"),
        Line2D([], [], color=TEXT_COLOR, marker="o", ls="", label="start"),
        Line2D([], [], color=TEXT_COLOR, marker="^", ls="", label="end"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=7, frameon=False, labelcolor=TEXT_COLOR)
    if title is None:
        title = (
            f"game {possession.game_id}  poss {possession.possession_id}  "
            f"Q{possession.period}  {possession.duration_s:.1f}s"
        )
    ax.set_title(title, fontsize=9, color=TEXT_COLOR, loc="left")
    return ax
