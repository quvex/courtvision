"""Shared intermediate format: per-player trajectories of one possession in court feet.

Both the SportVU loader and the broadcast CV pipeline produce :class:`Possession` objects,
so downstream features and classifiers never need to know where the data came from.

Coordinate convention
---------------------
* Units are feet. ``x`` runs along the court length (0..94), ``y`` across it (0..50).
* Every ``Possession`` is normalised so the offense attacks the basket at
  ``(BASKET_X_FT, BASKET_Y_FT)``, the left end of the court (a 180-degree rotation for
  possessions attacking the right basket). Half-court play lives in ``x`` from about 0 to 47;
  possessions that keep backcourt frames (play-by-play segmentation) reach up to 94, and
  ``meta["halfcourt_entry_frame"]`` marks where half-court play begins.
* Missing observations are ``NaN``. A track always has one row per frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray

# Court geometry (NBA regulation, feet).
COURT_LENGTH_FT = 94.0
COURT_WIDTH_FT = 50.0
HALF_COURT_FT = COURT_LENGTH_FT / 2  # 47.0
BASKET_X_FT = 5.25  # rim centre from the baseline
BASKET_Y_FT = COURT_WIDTH_FT / 2  # 25.0
THREE_PT_RADIUS_FT = 23.75
CORNER_THREE_Y_FT = 22.0  # distance of corner-three line from the centre line of the court
PAINT_LENGTH_FT = 19.0
PAINT_WIDTH_FT = 16.0

FloatArray = NDArray[np.float64]


def _check_coords(arr: FloatArray, n_cols: int, name: str) -> None:
    if arr.ndim != 2 or arr.shape[1] != n_cols:
        raise ValueError(f"{name} must have shape (T, {n_cols}), got {arr.shape}")
    if np.isinf(arr).any():
        raise ValueError(f"{name} contains inf; use NaN for missing values")


@dataclass(frozen=True)
class Track:
    """One player's trajectory: ``xy`` has shape ``(T, 2)`` in feet, NaN where unobserved."""

    player_id: int
    team_id: int
    xy: FloatArray

    def __post_init__(self) -> None:
        object.__setattr__(self, "xy", np.asarray(self.xy, dtype=np.float64))
        _check_coords(self.xy, 2, f"Track {self.player_id} xy")

    @property
    def n_frames(self) -> int:
        return int(self.xy.shape[0])


@dataclass(frozen=True)
class Frame:
    """A single time step of a possession, convenient for plotting and debugging."""

    index: int
    t: float  # seconds since possession start
    players: dict[int, tuple[float, float]]
    ball: tuple[float, float, float] | None


@dataclass(frozen=True)
class Possession:
    """A half-court possession: all players' tracks (and optionally the ball) at a fixed ``fps``.

    ``ball`` has shape ``(T, 3)`` (x, y, z in feet) or is ``None`` when the source cannot see it.
    """

    game_id: str
    possession_id: int
    period: int
    fps: float
    offense_team_id: int
    defense_team_id: int
    tracks: tuple[Track, ...]
    ball: FloatArray | None = None
    start_game_clock: float | None = None  # seconds remaining in the period at frame 0
    label: str | None = None
    meta: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "tracks", tuple(self.tracks))
        if self.fps <= 0:
            raise ValueError(f"fps must be positive, got {self.fps}")
        if not self.tracks:
            raise ValueError("a Possession needs at least one track")
        if self.offense_team_id == self.defense_team_id:
            raise ValueError("offense and defense team ids must differ")
        lengths = {t.n_frames for t in self.tracks}
        if len(lengths) != 1:
            raise ValueError(f"all tracks must have the same number of frames, got {lengths}")
        ids = [t.player_id for t in self.tracks]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate player ids in tracks")
        valid_teams = {self.offense_team_id, self.defense_team_id}
        bad = {t.team_id for t in self.tracks} - valid_teams
        if bad:
            raise ValueError(f"tracks belong to teams {bad} outside {valid_teams}")
        if self.ball is not None:
            ball = np.asarray(self.ball, dtype=np.float64)
            _check_coords(ball, 3, "ball")
            if ball.shape[0] != self.n_frames:
                raise ValueError("ball must have the same number of frames as the tracks")
            object.__setattr__(self, "ball", ball)

    @property
    def n_frames(self) -> int:
        return self.tracks[0].n_frames

    @property
    def duration_s(self) -> float:
        return self.n_frames / self.fps

    def offense_tracks(self) -> tuple[Track, ...]:
        return tuple(t for t in self.tracks if t.team_id == self.offense_team_id)

    def defense_tracks(self) -> tuple[Track, ...]:
        return tuple(t for t in self.tracks if t.team_id == self.defense_team_id)

    def positions(self, team_id: int | None = None) -> FloatArray:
        """Stack tracks into an array of shape ``(T, P, 2)``, optionally for one team only."""
        tracks = (
            self.tracks if team_id is None else [t for t in self.tracks if t.team_id == team_id]
        )
        if not tracks:
            return np.empty((self.n_frames, 0, 2), dtype=np.float64)
        return np.stack([t.xy for t in tracks], axis=1)

    def slice_frames(self, start: int, stop: int | None = None) -> Possession:
        """Frames ``[start, stop)`` as a new possession. ``start_game_clock`` moves with ``start``;
        ``meta`` is copied unchanged."""
        stop = self.n_frames if stop is None else stop
        if not 0 <= start < stop <= self.n_frames:
            raise IndexError(f"bad frame range [{start}, {stop}) for {self.n_frames} frames")
        return replace(
            self,
            tracks=tuple(replace(t, xy=t.xy[start:stop]) for t in self.tracks),
            ball=None if self.ball is None else self.ball[start:stop],
            start_game_clock=(
                None if self.start_game_clock is None else self.start_game_clock - start / self.fps
            ),
            meta=dict(self.meta),
        )

    def frame(self, i: int) -> Frame:
        if not -self.n_frames <= i < self.n_frames:
            raise IndexError(f"frame {i} out of range for {self.n_frames} frames")
        i %= self.n_frames
        players = {t.player_id: (float(t.xy[i, 0]), float(t.xy[i, 1])) for t in self.tracks}
        ball = None
        if self.ball is not None:
            bx, by, bz = (float(v) for v in self.ball[i])
            ball = (bx, by, bz)
        return Frame(index=i, t=i / self.fps, players=players, ball=ball)
