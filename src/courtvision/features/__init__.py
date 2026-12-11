"""Hand-crafted trajectory features for play classification."""

from __future__ import annotations

from courtvision.features.ball import ball_features
from courtvision.features.kinematics import speed_features
from courtvision.features.screens import screen_features
from courtvision.features.spacing import spacing_features
from courtvision.schema import Possession


def extract_features(possession: Possession) -> dict[str, float]:
    """All hand-crafted features of one possession, as a flat name -> value dict."""
    return {
        "duration_s": possession.duration_s,
        **speed_features(possession),
        **spacing_features(possession),
        **ball_features(possession),
        **screen_features(possession),
    }


__all__ = ["extract_features"]
