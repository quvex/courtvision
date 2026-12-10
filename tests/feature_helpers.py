"""Tiny hand-made possessions for feature tests."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from courtvision.schema import Possession, Track

OFF, DEF = 1, 2


def make_possession(
    offense: Sequence[np.ndarray],
    defense: Sequence[np.ndarray] = (),
    ball: np.ndarray | None = None,
    fps: float = 1.0,
) -> Possession:
    """Offense players get ids 1.., defense players 101.."""
    tracks = [Track(i + 1, OFF, np.asarray(xy, float)) for i, xy in enumerate(offense)]
    tracks += [Track(101 + i, DEF, np.asarray(xy, float)) for i, xy in enumerate(defense)]
    return Possession(
        game_id="t",
        possession_id=0,
        period=1,
        fps=fps,
        offense_team_id=OFF,
        defense_team_id=DEF,
        tracks=tuple(tracks),
        ball=None if ball is None else np.asarray(ball, float),
    )


def still(x: float, y: float, n: int) -> np.ndarray:
    return np.tile([x, y], (n, 1)).astype(float)
