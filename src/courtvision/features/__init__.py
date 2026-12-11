"""Hand-crafted trajectory features for play classification."""

from __future__ import annotations

from courtvision.features.ball import ball_features
from courtvision.features.kinematics import speed_features
from courtvision.features.screens import screen_features
from courtvision.features.spacing import spacing_features
from courtvision.schema import Possession


def halfcourt_part(possession: Possession) -> Possession:
    """The half-court part of a possession: from ``meta["halfcourt_entry_frame"]`` (set by the
    play-by-play segmenter) to the end. Possessions without that key are returned unchanged."""
    entry = int(possession.meta.get("halfcourt_entry_frame", 0))
    if entry == 0:
        return possession
    part = possession.slice_frames(entry)
    part.meta["halfcourt_entry_frame"] = "0"
    return part


def extract_features(possession: Possession) -> dict[str, float]:
    """All hand-crafted features of the half-court part of a possession (see
    :func:`halfcourt_part`), as a flat name -> value dict."""
    possession = halfcourt_part(possession)
    return {
        "duration_s": possession.duration_s,
        **speed_features(possession),
        **spacing_features(possession),
        **ball_features(possession),
        **screen_features(possession),
    }


__all__ = ["extract_features", "halfcourt_part"]
