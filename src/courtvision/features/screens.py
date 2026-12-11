"""Continuous screen / handoff proxies: how close off-ball teammates get to the ball handler.

There's no hard threshold. Instead the features describe the whole distance profile: the closest
approach, and the time any teammate spends within 4, 6 and 8 ft of the handler. The classifier
learns the useful cutoff from labels (``docs/decisions.md``, 2026-12-11). Defenders aren't used
yet: a true screen also involves the handler's defender being blocked.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from courtvision.features.ball import NO_HANDLER, ball_handler
from courtvision.schema import Possession

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

RADII_FT = (4.0, 6.0, 8.0)


def teammate_distance_to_handler(
    possession: Possession, handlers: IntArray | None = None
) -> FloatArray:
    """Per frame: distance (ft) from the ball handler to the nearest off-ball teammate.

    NaN in frames without a handler (ball in the air or loose).
    """
    if handlers is None:
        handlers = ball_handler(possession)
    tracks = possession.offense_tracks()
    ids = np.array([t.player_id for t in tracks])
    xy = np.stack([t.xy for t in tracks], axis=1)  # (T, 5, 2)
    out = np.full(possession.n_frames, np.nan)
    for i in np.flatnonzero(handlers != NO_HANDLER):
        is_handler = ids == handlers[i]
        if not is_handler.any():
            continue
        d = np.linalg.norm(xy[i, ~is_handler] - xy[i, is_handler][0], axis=1)
        if np.isfinite(d).any():
            out[i] = np.nanmin(d)
    return out


def screen_features(
    possession: Possession,
    handlers: IntArray | None = None,
    radii_ft: tuple[float, ...] = RADII_FT,
) -> dict[str, float]:
    """``min_teammate_dist_to_handler`` (NaN if there's never a handler) and
    ``time_within_<r>ft_s`` for each radius: seconds with a teammate within r ft (inclusive)."""
    d = teammate_distance_to_handler(possession, handlers)
    finite = np.isfinite(d)
    features = {
        "min_teammate_dist_to_handler": float(np.min(d[finite])) if finite.any() else np.nan
    }
    for r in radii_ft:
        features[f"time_within_{r:g}ft_s"] = float(np.sum(d[finite] <= r)) / possession.fps
    return features
