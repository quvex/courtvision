"""Court drawing and static possession plots (matplotlib).

Courts are drawn in the normalised frame used by :class:`~courtvision.schema.Possession`:
the attacked basket is on the left at (5.25, 25) and the half-court line is at x = 47. When a
possession has backcourt frames (x > 47) the full court is drawn.

Paths go from light to dark over time, so direction is readable without arrows.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, Rectangle
from matplotlib.transforms import Affine2D, Transform
from numpy.typing import NDArray

from courtvision.schema import (
    BASKET_X_FT,
    BASKET_Y_FT,
    CORNER_THREE_Y_FT,
    COURT_LENGTH_FT,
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
START_TINT = 0.2  # paths start at 20% of the full colour (mixed with white)

FloatArray = NDArray[np.float64]


def time_gradient_colors(base: str, n: int, start_tint: float = START_TINT) -> FloatArray:
    """``n`` RGBA colours from a light tint of ``base`` (mostly white) to ``base`` itself."""
    rgb = np.array(to_rgba(base))[:3]
    w = np.linspace(start_tint, 1.0, n)[:, None] if n > 1 else np.ones((n, 1))
    out = np.ones((n, 4))
    out[:, :3] = 1.0 - w * (1.0 - rgb)
    return out


def three_point_break_x() -> float:
    """x where the corner three-point line meets the arc."""
    return BASKET_X_FT + float(np.sqrt(THREE_PT_RADIUS_FT**2 - CORNER_THREE_Y_FT**2))


def _draw_half_lines(ax: Axes, transform: Transform, color: str, lw: float) -> None:
    """Lines of the half court with the basket at x=0, drawn through ``transform``."""
    kw: dict[str, Any] = {"color": color, "lw": lw, "fill": False, "transform": transform}
    paint_y0 = BASKET_Y_FT - PAINT_WIDTH_FT / 2
    ax.add_patch(Rectangle((0, 0), HALF_COURT_FT, COURT_WIDTH_FT, **kw))  # boundary
    ax.add_patch(Rectangle((0, paint_y0), PAINT_LENGTH_FT, PAINT_WIDTH_FT, **kw))  # paint
    ax.add_patch(Circle((PAINT_LENGTH_FT, BASKET_Y_FT), 6.0, **kw))  # free-throw circle
    ax.add_patch(Circle((BASKET_X_FT, BASKET_Y_FT), 0.75, **kw))  # rim
    line_kw: dict[str, Any] = {"color": color, "lw": lw, "transform": transform}
    ax.plot([4.0, 4.0], [BASKET_Y_FT - 3, BASKET_Y_FT + 3], **{**line_kw, "lw": lw * 1.5})
    arc_kw: dict[str, Any] = {"color": color, "lw": lw, "transform": transform}
    ax.add_patch(Arc((BASKET_X_FT, BASKET_Y_FT), 8.0, 8.0, theta1=-90, theta2=90, **arc_kw))
    x_break = three_point_break_x()
    for y in (BASKET_Y_FT - CORNER_THREE_Y_FT, BASKET_Y_FT + CORNER_THREE_Y_FT):
        ax.plot([0, x_break], [y, y], **line_kw)  # corner threes
    theta = float(np.degrees(np.arcsin(CORNER_THREE_Y_FT / THREE_PT_RADIUS_FT)))
    d = 2 * THREE_PT_RADIUS_FT
    ax.add_patch(Arc((BASKET_X_FT, BASKET_Y_FT), d, d, theta1=-theta, theta2=theta, **arc_kw))
    ax.add_patch(  # centre circle (half)
        Arc((HALF_COURT_FT, BASKET_Y_FT), 12.0, 12.0, theta1=90, theta2=270, **arc_kw)
    )


def draw_half_court(
    ax: Axes, *, color: str = LINE_COLOR, lw: float = 1.2, full: bool = False
) -> Axes:
    """Draw NBA court lines (attacked basket on the left) onto ``ax`` and set equal aspect.

    With ``full=True`` the other half is added, rotated 180 degrees about centre court.
    """
    _draw_half_lines(ax, ax.transData, color, lw)
    if full:
        rotate = Affine2D().rotate_deg_around(HALF_COURT_FT, BASKET_Y_FT, 180)
        _draw_half_lines(ax, rotate + ax.transData, color, lw)
    ax.set_xlim(-1, (COURT_LENGTH_FT if full else HALF_COURT_FT) + 1)
    ax.set_ylim(-1, COURT_WIDTH_FT + 1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax


def needs_full_court(possession: Possession) -> bool:
    """True if any player is past half court (backcourt frames), so the full court is needed."""
    xs = possession.positions()[..., 0]
    return bool(np.isfinite(xs).any() and np.nanmax(xs) > HALF_COURT_FT)


def figure_size(possession: Possession, width_in: float = 7.0) -> tuple[float, float]:
    """Figure size (inches) matching the court's aspect, plus room for title and legend."""
    length = COURT_LENGTH_FT if needs_full_court(possession) else HALF_COURT_FT
    return width_in, width_in * (COURT_WIDTH_FT + 2) / (length + 2) + 1.0


def plot_possession(
    possession: Possession,
    ax: Axes,
    *,
    title: str | None = None,
    names: dict[int, str] | None = None,
) -> Axes:
    """Plot player paths (offense blue, defense orange) and the ball path on the court.

    Paths go from light (start) to dark (end). Circles mark the start (in the light tint) and
    the paths end in a filled triangle. Offensive players are direct-labelled at their end point
    with ``names`` (or their player id). The full court is drawn if any position is past half
    court, and the axes grow to include out-of-bounds positions.
    """
    draw_half_court(ax, full=needs_full_court(possession))
    _fit_limits(ax, possession)
    for track in possession.tracks:
        offense = track.team_id == possession.offense_team_id
        color = OFFENSE_COLOR if offense else DEFENSE_COLOR
        xy = track.xy
        colors = time_gradient_colors(color, max(len(xy) - 1, 1))
        segments = np.stack([xy[:-1], xy[1:]], axis=1)
        ax.add_collection(LineCollection(list(segments), colors=colors, lw=2 if offense else 1.2))
        ax.plot(*xy[0], "o", color=colors[0], ms=8, mec=color, mew=1.2)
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
        Line2D([], [], color="none", label="light \u2192 dark = time"),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=len(handles),
        fontsize=7,
        frameon=False,
        labelcolor=TEXT_COLOR,
        handlelength=1.5,
        columnspacing=1.0,
    )
    if title is None:
        title = (
            f"game {possession.game_id}  poss {possession.possession_id}  "
            f"Q{possession.period}  {possession.duration_s:.1f}s"
        )
        if possession.meta.get("end_description"):
            title += f"\n{possession.meta['end_description']}"
    ax.set_title(title, fontsize=9, color=TEXT_COLOR, loc="left")
    return ax


def _fit_limits(ax: Axes, possession: Possession, pad: float = 1.0) -> None:
    """Grow the axis limits so no player or ball position is clipped."""
    pts = possession.positions().reshape(-1, 2)
    if possession.ball is not None:
        pts = np.vstack([pts, possession.ball[:, :2]])
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) == 0:
        return
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    ax.set_xlim(min(x0, pts[:, 0].min() - pad), max(x1, pts[:, 0].max() + pad))
    ax.set_ylim(min(y0, pts[:, 1].min() - pad), max(y1, pts[:, 1].max() + pad))
