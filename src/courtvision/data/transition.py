"""Transition / early-offense metrics for play-by-play possessions. These are logged, not used to
filter (see ``docs/decisions.md``; the filter is a pending decision).

Proposed flag (not applied): a possession is *transition* when it starts with most of the offense
still far from the basket **and** it ends within 8 s of gaining control.

Elapsed time is used instead of the shot clock, which is unreliable in SportVU: it sometimes reads
24 the whole time, and it sometimes resets inside a possession. That happens when a boundary
falls in a tracking gap or after a kicked-ball violation. ``shot_clock_reset_inside`` flags the
second case as a data-quality warning.
"""

from __future__ import annotations

import math

import numpy as np

from courtvision.schema import BASKET_X_FT, BASKET_Y_FT, Possession

FAR_FT = 40.0
MIN_FAR_PLAYERS = 3  # "most" of the five
QUICK_S = 8.0  # control -> end in at most this many seconds


def n_offense_far(possession: Possession, frame: int, far_ft: float = FAR_FT) -> int:
    """Offensive players more than ``far_ft`` from the basket at ``frame``."""
    xy = possession.positions(possession.offense_team_id)[frame]
    d = np.hypot(xy[:, 0] - BASKET_X_FT, xy[:, 1] - BASKET_Y_FT)
    return int(np.sum(d > far_ft))


def _meta_float(possession: Possession, key: str) -> float:
    value = possession.meta.get(key)
    return float(value) if value not in (None, "") else math.nan


def transition_metrics(possession: Possession) -> dict[str, float]:
    """Metrics describing how a possession started. Needs PBP-segmentation ``meta``."""
    entry = int(possession.meta["halfcourt_entry_frame"])
    shot_clock_end = _meta_float(possession, "shot_clock_end")
    far_start = n_offense_far(possession, 0)
    starts_far = far_start >= MIN_FAR_PLAYERS
    quick = possession.duration_s <= QUICK_S
    shot_clock_start = _meta_float(possession, "shot_clock_start")
    return {
        "n_offense_beyond_40ft_at_start": float(far_start),
        "n_offense_beyond_40ft_at_end": float(n_offense_far(possession, -1)),
        "halfcourt_entry_s": entry / possession.fps,
        "halfcourt_s": (possession.n_frames - 1 - entry) / possession.fps,
        "shot_clock_start": shot_clock_start,
        "shot_clock_end": shot_clock_end,
        "shot_clock_reset_inside": float(shot_clock_end > shot_clock_start + 1.0),
        "starts_far": float(starts_far),
        "quick": float(quick),
        "proposed_transition": float(starts_far and quick),
    }
