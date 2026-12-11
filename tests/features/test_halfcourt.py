from dataclasses import replace

import numpy as np
import pytest
from feature_helpers import make_possession

from courtvision.features import extract_features, halfcourt_part


def _bring_up() -> tuple[np.ndarray, np.ndarray]:
    """One player walks from x=80 to x=20 at 10 ft/frame (1 fps), then stands still."""
    x = np.array([80, 70, 60, 50, 40, 30, 20, 20, 20, 20], dtype=float)
    xy = np.column_stack([x, np.full(10, 25.0)])
    return xy, np.column_stack([xy, np.full(10, 4.0)])


def test_halfcourt_part_starts_at_entry_frame() -> None:
    xy, ball = _bring_up()
    p = replace(make_possession([xy], ball=ball), meta={"halfcourt_entry_frame": "4"})
    part = halfcourt_part(p)
    assert part.n_frames == 6
    assert part.tracks[0].xy[0, 0] == 40.0
    assert part.meta["halfcourt_entry_frame"] == "0"


def test_without_entry_frame_possession_is_unchanged() -> None:
    xy, ball = _bring_up()
    p = make_possession([xy], ball=ball)
    assert halfcourt_part(p) is p


def test_features_ignore_the_bring_up() -> None:
    xy, ball = _bring_up()
    p = replace(make_possession([xy], ball=ball), meta={"halfcourt_entry_frame": "6"})
    assert extract_features(p)["duration_s"] == pytest.approx(4.0)  # frames 6..9 only
