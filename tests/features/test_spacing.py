import numpy as np
import pytest
from feature_helpers import make_possession, still

from courtvision.features.spacing import (
    convex_hull,
    convex_hull_area,
    distance_to_basket,
    mean_pairwise_distance,
    spacing_features,
)


def test_equilateral_triangle_pairwise_distance() -> None:
    tri = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, np.sqrt(3)]])
    assert mean_pairwise_distance(tri) == pytest.approx(2.0)


def test_pairwise_ignores_nan_and_needs_two_points() -> None:
    pts = np.array([[0.0, 0.0], [3.0, 4.0], [np.nan, np.nan]])
    assert mean_pairwise_distance(pts) == pytest.approx(5.0)
    assert np.isnan(mean_pairwise_distance(pts[:1]))


def test_unit_square_hull_area_with_interior_point() -> None:
    sq = np.array([[0.0, 0.0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]])
    assert convex_hull_area(sq) == pytest.approx(1.0)
    assert len(convex_hull(sq)) == 4


def test_degenerate_hulls_have_zero_area() -> None:
    assert convex_hull_area(np.array([[0.0, 0.0], [1.0, 1.0]])) == 0.0
    assert convex_hull_area(np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])) == 0.0


def test_distance_to_basket() -> None:
    d = distance_to_basket(np.array([[5.25, 25.0], [5.25 + 3, 25.0 + 4]]))
    np.testing.assert_allclose(d, [0.0, 5.0])


def test_spacing_features_on_static_square() -> None:
    corners = [(10, 10), (20, 10), (20, 20), (10, 20)]
    p = make_possession([still(x, y, 3) for x, y in corners])
    f = spacing_features(p)
    assert f["off_hull_area_mean"] == pytest.approx(100.0)
    side, diag = 10.0, 10.0 * np.sqrt(2)
    assert f["off_pairwise_dist_mean"] == pytest.approx((4 * side + 2 * diag) / 6)
