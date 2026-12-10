"""Ball-handler detection and debounced handler changes (passes / handoffs)."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from courtvision.schema import Possession

IntArray = NDArray[np.int64]
NO_HANDLER = -1


@dataclass(frozen=True)
class HandlerChange:
    frame: int  # first frame of the new handler's stable run
    from_player: int
    to_player: int


def ball_handler(
    possession: Possession, radius_ft: float = 4.0, max_height_ft: float = 9.0
) -> IntArray:
    """Per frame, the id of the offensive player nearest the ball, or ``NO_HANDLER``.

    The nearest player counts only if they are within ``radius_ft`` (2D) and the ball is
    below ``max_height_ft``, which excludes shots and lobs in flight. Without ball data
    every frame is ``NO_HANDLER``.
    """
    n = possession.n_frames
    handlers = np.full(n, NO_HANDLER, dtype=np.int64)
    off = possession.offense_tracks()
    if possession.ball is None or not off:
        return handlers
    pos = np.stack([t.xy for t in off], axis=1)  # (T, P, 2)
    ids = np.array([t.player_id for t in off], dtype=np.int64)
    d = np.linalg.norm(pos - possession.ball[:, None, :2], axis=2)  # (T, P)
    d = np.where(np.isnan(d), np.inf, d)
    nearest = np.argmin(d, axis=1)
    dmin = d[np.arange(n), nearest]
    with np.errstate(invalid="ignore"):
        low = ~(possession.ball[:, 2] > max_height_ft)  # NaN height counts as low
    ok = (dmin <= radius_ft) & low
    handlers[ok] = ids[nearest[ok]]
    return handlers


def stable_runs(handlers: IntArray, min_frames: int) -> list[tuple[int, int, int]]:
    """``(start, stop, player)`` runs of one handler at least ``min_frames`` long.

    ``NO_HANDLER`` frames are skipped, so a gap (ball in flight) does not break a run.
    """
    runs: list[tuple[int, int, int]] = []
    start = 0
    for i in range(1, len(handlers) + 1):
        if i == len(handlers) or handlers[i] != handlers[start]:
            h = int(handlers[start])
            if h != NO_HANDLER and i - start >= min_frames:
                if runs and runs[-1][2] == h:  # same handler again after a gap: merge
                    runs[-1] = (runs[-1][0], i, h)
                else:
                    runs.append((start, i, h))
            start = i
    return runs


def handler_changes(handlers: IntArray, min_frames: int = 5) -> list[HandlerChange]:
    """Changes between consecutive stable ball handlers (passes, handoffs).

    Runs shorter than ``min_frames`` (a pass flying past a teammate, tracking jitter) are
    ignored, so they don't count as a change.
    """
    runs = stable_runs(handlers, min_frames)
    return [HandlerChange(frame=b[0], from_player=a[2], to_player=b[2]) for a, b in pairwise(runs)]


def ball_features(possession: Possession, min_frames: int | None = None) -> dict[str, float]:
    """Number of distinct handlers and of handler changes. The debounce defaults to 0.2 s."""
    k = min_frames if min_frames is not None else max(1, round(0.2 * possession.fps))
    h = ball_handler(possession)
    runs = stable_runs(h, k)
    return {
        "n_handler_changes": float(max(len(runs) - 1, 0)),
        "n_distinct_handlers": float(len({r[2] for r in runs})),
        "frac_frames_with_handler": float(np.mean(h != NO_HANDLER)) if len(h) else 0.0,
    }
