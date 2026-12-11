from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from feature_helpers import make_possession

from courtvision.data.transition import n_offense_far, transition_metrics
from courtvision.schema import Possession


def _possession(
    start_x: float, shot_clock_end: str, n_frames: int = 7, shot_clock_start: str = "23.50"
) -> Possession:
    """Five offensive players walk from x=start_x to x=20 at 1 fps (default 7 s: quick)."""
    xs = np.linspace(start_x, 20.0, n_frames)
    offense = [np.column_stack([xs, np.full(n_frames, 25.0 + k)]) for k in range(5)]
    p = make_possession(offense)
    entry = int(np.argmax(xs < 47))
    meta = {
        "halfcourt_entry_frame": str(entry),
        "shot_clock_start": shot_clock_start,
        "shot_clock_end": shot_clock_end,
    }
    return replace(p, meta=meta)


def test_n_offense_far() -> None:
    p = _possession(70.0, "10.00")
    assert n_offense_far(p, 0) == 5  # x=70: ~65 ft from the rim
    assert n_offense_far(p, -1) == 0  # x=20: ~15 ft


def test_transition_flag_needs_far_start_and_quick_end() -> None:
    m = transition_metrics(_possession(70.0, "17.00"))
    assert m["starts_far"] == 1.0 and m["quick"] == 1.0
    assert m["proposed_transition"] == 1.0

    slow = transition_metrics(_possession(70.0, "6.00", n_frames=11))  # 11 s
    assert slow["starts_far"] == 1.0 and slow["proposed_transition"] == 0.0
    assert slow["halfcourt_entry_s"] == 5.0 and slow["halfcourt_s"] == 5.0  # 70 -> 20 in 10 s

    set_play = transition_metrics(_possession(30.0, "17.00"))  # starts in the half court
    assert set_play["starts_far"] == 0.0 and set_play["proposed_transition"] == 0.0


def test_shot_clock_reset_inside_flag_and_missing_values() -> None:
    reset = _possession(30.0, "23.90", shot_clock_start="12.00")
    assert transition_metrics(reset)["shot_clock_reset_inside"] == 1.0
    assert transition_metrics(_possession(30.0, "17.00"))["shot_clock_reset_inside"] == 0.0
    m = transition_metrics(_possession(30.0, ""))
    assert math.isnan(m["shot_clock_end"]) and m["shot_clock_reset_inside"] == 0.0
