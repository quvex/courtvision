"""Screen-like close approaches between the ball handler and an off-ball teammate.

This is a first proxy for on-ball screens and handoffs: an off-ball offensive player stays
within ``dist_ft`` of the ball handler for at least ``min_duration_s``. It doesn't yet look
at the defenders (a true screen involves the handler's defender being blocked).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from courtvision.features.ball import NO_HANDLER, ball_handler
from courtvision.schema import Possession

IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class CloseApproach:
    start: int
    stop: int  # exclusive
    handler_id: int
    screener_id: int
    min_dist_ft: float


def close_approaches(
    possession: Possession,
    handlers: IntArray | None = None,
    dist_ft: float = 4.0,
    min_duration_s: float = 0.3,
) -> list[CloseApproach]:
    """Find runs of frames where a teammate is within ``dist_ft`` of the ball handler."""
    if handlers is None:
        handlers = ball_handler(possession)
    tracks = {t.player_id: t.xy for t in possession.offense_tracks()}
    min_frames = max(1, round(min_duration_s * possession.fps))
    events: list[CloseApproach] = []
    open_runs: dict[tuple[int, int], tuple[int, float]] = {}  # (handler, mate) -> (start, dmin)

    def close(key: tuple[int, int], stop: int) -> None:
        start, dmin = open_runs.pop(key)
        if stop - start >= min_frames:
            events.append(CloseApproach(start, stop, key[0], key[1], dmin))

    for i in range(possession.n_frames + 1):
        current: dict[tuple[int, int], float] = {}
        if i < possession.n_frames and handlers[i] != NO_HANDLER:
            h = int(handlers[i])
            for pid, xy in tracks.items():
                if pid == h:
                    continue
                d = float(np.hypot(*(xy[i] - tracks[h][i])))
                if d <= dist_ft:
                    current[(h, pid)] = d
        for key in [k for k in open_runs if k not in current]:
            close(key, i)
        for key, d in current.items():
            start, dmin = open_runs.get(key, (i, d))
            open_runs[key] = (start, min(dmin, d))
    return sorted(events, key=lambda e: (e.start, e.screener_id))


def screen_features(possession: Possession) -> dict[str, float]:
    events = close_approaches(possession)
    return {
        "n_close_approaches": float(len(events)),
        "n_distinct_screeners": float(len({e.screener_id for e in events})),
    }
