"""Animated possession playback (used by the labelling tool).

:class:`Playback` is the pure clock: current frame, paused or playing, speed. It has no
matplotlib in it. :class:`PossessionAnimator` draws one frame of a possession onto an ``Axes``:
- player dots (offense blue, defense orange) with fading 2 s trails;
- the ball, sized by its height;
- an optional ring on the detected ball handler;
- a timeline with a tick at the half-court entry.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from numpy.typing import NDArray

from courtvision.features.ball import NO_HANDLER, ball_handler
from courtvision.schema import COURT_WIDTH_FT, Possession
from courtvision.viz.court import (
    BALL_COLOR,
    DEFENSE_COLOR,
    OFFENSE_COLOR,
    TEXT_COLOR,
    draw_half_court,
    fit_limits,
    needs_full_court,
    time_gradient_colors,
)

FloatArray = NDArray[np.float64]
SPEEDS: tuple[float, ...] = (0.5, 1.0, 2.0)
TRAIL_S = 2.0


@dataclass
class Playback:
    """Frame clock for one possession. ``tick(dt)`` advances by ``dt`` seconds of wall time."""

    n_frames: int
    fps: float
    frame: int = 0
    playing: bool = True
    speed_index: int = 1  # 1x
    _carry: float = 0.0  # fractional frames not yet shown

    @property
    def speed(self) -> float:
        return SPEEDS[self.speed_index]

    @property
    def at_end(self) -> bool:
        return self.frame >= self.n_frames - 1

    def tick(self, dt_s: float) -> int:
        """Advance while playing; stops (pauses) on the last frame."""
        if self.playing and not self.at_end:
            self._carry += dt_s * self.fps * self.speed
            steps = int(self._carry)
            self._carry -= steps
            self.frame = min(self.frame + steps, self.n_frames - 1)
            if self.at_end:
                self.playing = False
        return self.frame

    def toggle(self) -> None:
        if self.at_end and not self.playing:  # play again from the start
            self.frame = 0
        self.playing = not self.playing

    def step(self, delta: int) -> int:
        """Move ``delta`` frames (clamped) and pause."""
        self.playing = False
        self._carry = 0.0
        self.frame = int(np.clip(self.frame + delta, 0, self.n_frames - 1))
        return self.frame

    def faster(self) -> float:
        self.speed_index = min(self.speed_index + 1, len(SPEEDS) - 1)
        return self.speed

    def slower(self) -> float:
        self.speed_index = max(self.speed_index - 1, 0)
        return self.speed

    def restart(self) -> None:
        self.frame, self._carry, self.playing = 0, 0.0, True


def format_clock(seconds: float) -> str:
    """Game clock as ``M:SS.s`` (e.g. 39.4 -> ``0:39.4``)."""
    seconds = max(seconds, 0.0)
    minutes = int(seconds // 60)
    return f"{minutes}:{seconds - 60 * minutes:04.1f}"


def game_clock_at(possession: Possession, frame: int) -> float | None:
    """Game clock (seconds left in the period) at ``frame``, assuming the clock runs."""
    if possession.start_game_clock is None:
        return None
    return possession.start_game_clock - frame / possession.fps


class PossessionAnimator:
    """Draws ``possession`` at any frame onto ``ax``. Call :meth:`draw_frame` to update."""

    def __init__(
        self,
        ax: Axes,
        possession: Possession,
        *,
        names: Mapping[int, str] | None = None,
        show_handler: bool = True,
    ) -> None:
        self.ax = ax
        self.p = possession
        self.show_handler = show_handler
        self.handlers = ball_handler(possession)
        names = names or {}
        draw_half_court(ax, full=needs_full_court(possession))
        fit_limits(ax, possession)
        self._tracks = list(possession.offense_tracks()) + list(possession.defense_tracks())
        self._offense = np.array(
            [t.team_id == possession.offense_team_id for t in self._tracks], dtype=bool
        )
        self.xy = np.stack([t.xy for t in self._tracks], axis=1)  # (T, 10, 2)
        colors = [OFFENSE_COLOR if o else DEFENSE_COLOR for o in self._offense]
        self._trail_frames = max(2, round(TRAIL_S * possession.fps))
        self._trail_colors = [time_gradient_colors(c, self._trail_frames - 1) for c in colors]
        self.trails = [LineCollection([], lw=2.0 if o else 1.2, zorder=2) for o in self._offense]
        for lc in self.trails:
            ax.add_collection(lc)
        self.dots = ax.scatter(
            self.xy[0, :, 0],
            self.xy[0, :, 1],
            s=110,
            c=colors,
            edgecolors="white",
            linewidths=1.2,
            zorder=4,
        )
        self.ring = ax.scatter(
            [], [], s=360, facecolors="none", edgecolors=TEXT_COLOR, linewidths=1.5, zorder=3
        )
        self.ball = ax.scatter([], [], s=40, c=BALL_COLOR, edgecolors="black", zorder=5)
        self.name_texts = [
            ax.text(
                0,
                0,
                names.get(t.player_id, str(t.player_id)).split(" ")[-1],
                fontsize=7,
                color=TEXT_COLOR,
                zorder=6,
            )
            if o
            else None
            for t, o in zip(self._tracks, self._offense, strict=True)
        ]
        # Timeline under the court: progress bar plus a tick at half-court entry.
        x0, x1 = ax.get_xlim()
        y = ax.get_ylim()[0] - 1.5
        self._timeline = (x0, x1, y)
        ax.plot([x0, x1], [y, y], color="#d9d9d9", lw=4, solid_capstyle="butt", zorder=1)
        entry = int(possession.meta.get("halfcourt_entry_frame", 0))
        if entry > 0:
            ex = x0 + (x1 - x0) * entry / max(possession.n_frames - 1, 1)
            ax.plot([ex, ex], [y - 1.0, y + 1.0], color=TEXT_COLOR, lw=1.2, zorder=2)
            ax.text(ex, y - 1.4, "half court", fontsize=6, ha="center", va="top", color=TEXT_COLOR)
        (self.progress,) = ax.plot(
            [x0, x0], [y, y], color=OFFENSE_COLOR, lw=4, solid_capstyle="butt", zorder=2
        )
        ax.set_ylim(y - 3.5, max(ax.get_ylim()[1], COURT_WIDTH_FT + 1))
        self.draw_frame(0)

    def handler_xy(self, frame: int) -> FloatArray | None:
        pid = int(self.handlers[frame])
        if pid == NO_HANDLER:
            return None
        for j, t in enumerate(self._tracks):
            if t.player_id == pid:
                return np.asarray(self.xy[frame, j], dtype=np.float64)
        return None

    def draw_frame(self, frame: int) -> list[Artist]:
        """Move every artist to ``frame`` and return them (for blitting)."""
        frame = int(np.clip(frame, 0, self.p.n_frames - 1))
        self.dots.set_offsets(self.xy[frame])
        lo = max(0, frame - self._trail_frames + 1)
        for j, lc in enumerate(self.trails):
            pts = self.xy[lo : frame + 1, j]
            segs = np.stack([pts[:-1], pts[1:]], axis=1) if len(pts) > 1 else np.empty((0, 2, 2))
            lc.set_segments(list(segs))
            lc.set_color(list(self._trail_colors[j][-len(segs) :]) if len(segs) else [])
        for j, txt in enumerate(self.name_texts):
            if txt is not None:
                txt.set_position((self.xy[frame, j, 0] + 1.0, self.xy[frame, j, 1] + 1.0))
        hxy = self.handler_xy(frame) if self.show_handler else None
        self.ring.set_offsets(np.empty((0, 2)) if hxy is None else hxy[None, :])
        if self.p.ball is not None and np.isfinite(self.p.ball[frame]).all():
            bx, by, bz = self.p.ball[frame]
            self.ball.set_offsets([[bx, by]])
            self.ball.set_sizes([20 + 6 * max(bz, 0.0)])  # bigger when higher
        else:
            self.ball.set_offsets(np.empty((0, 2)))
        x0, x1, y = self._timeline
        self.progress.set_data([x0, x0 + (x1 - x0) * frame / max(self.p.n_frames - 1, 1)], [y, y])
        artists: list[Artist] = [self.dots, self.ring, self.ball, self.progress, *self.trails]
        return artists + [t for t in self.name_texts if t is not None]
