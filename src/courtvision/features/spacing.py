"""Offensive spacing: pairwise distances, convex hull area, distance to the basket."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from courtvision.schema import BASKET_X_FT, BASKET_Y_FT, Possession

FloatArray = NDArray[np.float64]


def _finite_rows(points: FloatArray) -> FloatArray:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return points[np.all(np.isfinite(points), axis=1)]


def mean_pairwise_distance(points: FloatArray) -> float:
    """Mean distance over all pairs of the (non-NaN) points. NaN if fewer than 2 points."""
    p = _finite_rows(points)
    if len(p) < 2:
        return float("nan")
    d = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=2)
    iu = np.triu_indices(len(p), k=1)
    return float(d[iu].mean())


def convex_hull(points: FloatArray) -> FloatArray:
    """Counter-clockwise convex hull vertices (Andrew's monotone chain), NaN rows ignored."""
    p = np.unique(_finite_rows(points), axis=0)  # sorted by x, then y
    if len(p) < 3:
        return p

    def cross(o: FloatArray, a: FloatArray, b: FloatArray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: list[FloatArray] = []
    for pt in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], pt) <= 0:
            lower.pop()
        lower.append(pt)
    upper: list[FloatArray] = []
    for pt in p[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], pt) <= 0:
            upper.pop()
        upper.append(pt)
    return np.array(lower[:-1] + upper[:-1], dtype=np.float64)


def convex_hull_area(points: FloatArray) -> float:
    """Area (sq ft) of the convex hull of the points. 0 for fewer than 3 non-collinear points."""
    h = convex_hull(points)
    if len(h) < 3:
        return 0.0
    x, y = h[:, 0], h[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def distance_to_basket(points: FloatArray) -> FloatArray:
    """Distance (ft) of each point to the normalised basket at (5.25, 25)."""
    p = np.asarray(points, dtype=np.float64)
    return np.asarray(np.hypot(p[..., 0] - BASKET_X_FT, p[..., 1] - BASKET_Y_FT), dtype=np.float64)


def spacing_features(possession: Possession) -> dict[str, float]:
    """Mean over frames of offensive spacing measures."""
    off = possession.positions(possession.offense_team_id)  # (T, P, 2)
    pair = np.array([mean_pairwise_distance(f) for f in off])
    hull = np.array([convex_hull_area(f) for f in off])
    dist = distance_to_basket(off)

    def safe_mean(a: FloatArray) -> float:
        return float(np.nanmean(a)) if np.any(np.isfinite(a)) else float("nan")

    return {
        "off_pairwise_dist_mean": safe_mean(pair),
        "off_hull_area_mean": safe_mean(hull),
        "off_dist_to_basket_mean": safe_mean(dist),
        "off_min_dist_to_basket_mean": safe_mean(
            np.array([np.nanmin(r) if np.any(np.isfinite(r)) else np.nan for r in dist])
        ),
    }
