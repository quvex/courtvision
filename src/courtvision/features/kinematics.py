"""Player velocities and speeds from trajectories."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from courtvision.schema import Possession

FloatArray = NDArray[np.float64]


def velocities(xy: FloatArray, fps: float) -> FloatArray:
    """Velocity in ft/s per frame, shape ``(T, 2)``.

    Uses central differences inside and one-sided ones at the ends (``np.gradient``). NaN
    positions give NaN velocities next to them. Fewer than 2 frames gives all NaN.
    """
    xy = np.asarray(xy, dtype=np.float64)
    if xy.shape[0] < 2:
        return np.full_like(xy, np.nan)
    return np.gradient(xy, 1.0 / fps, axis=0)


def speeds(xy: FloatArray, fps: float) -> FloatArray:
    """Speed (ft/s) per frame, shape ``(T,)``."""
    return np.asarray(np.linalg.norm(velocities(xy, fps), axis=1), dtype=np.float64)


def speed_features(possession: Possession, fast_ft_s: float = 10.0) -> dict[str, float]:
    """Team-level speed summaries. 10 ft/s is roughly a jog (sprints are 20+ ft/s)."""
    out: dict[str, float] = {}
    for prefix, tracks in (
        ("off", possession.offense_tracks()),
        ("def", possession.defense_tracks()),
    ):
        if not tracks:
            continue
        s = np.stack([speeds(t.xy, possession.fps) for t in tracks])  # (P, T)
        if np.all(np.isnan(s)):
            out |= {
                f"{prefix}_speed_mean": np.nan,
                f"{prefix}_speed_max": np.nan,
                f"{prefix}_frac_fast": np.nan,
            }
            continue
        out[f"{prefix}_speed_mean"] = float(np.nanmean(s))
        out[f"{prefix}_speed_max"] = float(np.nanmax(s))
        out[f"{prefix}_frac_fast"] = float(np.nanmean(s > fast_ft_s, where=~np.isnan(s)))
    return out
