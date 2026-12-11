import numpy as np
import pytest

from courtvision.schema import HALF_COURT_FT, Possession, Track


def _track(pid: int, team: int, n: int = 4, x0: float = 10.0) -> Track:
    xy = np.column_stack([np.linspace(x0, x0 + 3, n), np.full(n, 25.0)])
    return Track(player_id=pid, team_id=team, xy=xy)


def _possession(**overrides: object) -> Possession:
    kwargs: dict[str, object] = {
        "game_id": "g1",
        "possession_id": 0,
        "period": 1,
        "fps": 2.0,
        "offense_team_id": 1,
        "defense_team_id": 2,
        "tracks": (_track(10, 1), _track(11, 1), _track(20, 2)),
        "ball": np.zeros((4, 3)),
    }
    kwargs.update(overrides)
    return Possession(**kwargs)  # type: ignore[arg-type]


def test_half_court_is_half_length() -> None:
    assert HALF_COURT_FT == 47.0


def test_valid_possession_properties() -> None:
    p = _possession()
    assert p.n_frames == 4
    assert p.duration_s == pytest.approx(2.0)
    assert [t.player_id for t in p.offense_tracks()] == [10, 11]
    assert [t.player_id for t in p.defense_tracks()] == [20]
    assert p.positions().shape == (4, 3, 2)
    assert p.positions(team_id=2).shape == (4, 1, 2)
    assert p.positions(team_id=99).shape == (4, 0, 2)


def test_frame_access() -> None:
    p = _possession()
    f = p.frame(2)
    assert f.t == pytest.approx(1.0)
    assert f.players[10] == pytest.approx((12.0, 25.0))
    assert f.ball == (0.0, 0.0, 0.0)
    assert p.frame(-1).index == 3
    with pytest.raises(IndexError):
        p.frame(4)


def test_mismatched_track_lengths_raise() -> None:
    with pytest.raises(ValueError, match="same number of frames"):
        _possession(tracks=(_track(10, 1, n=4), _track(20, 2, n=5)))


def test_ball_length_must_match() -> None:
    with pytest.raises(ValueError, match="ball"):
        _possession(ball=np.zeros((3, 3)))


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"fps": 0.0}, "fps"),
        ({"tracks": ()}, "at least one"),
        ({"defense_team_id": 1}, "differ"),
        ({"tracks": (_track(10, 1), _track(10, 2))}, "duplicate"),
        ({"tracks": (_track(10, 3),)}, "outside"),
    ],
)
def test_invalid_possessions_raise(overrides: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _possession(**overrides)


def test_track_rejects_bad_shape_and_inf() -> None:
    with pytest.raises(ValueError, match="shape"):
        Track(1, 1, np.zeros((3, 3)))
    with pytest.raises(ValueError, match="inf"):
        Track(1, 1, np.array([[np.inf, 0.0]]))


def test_nan_allowed_for_missing() -> None:
    t = Track(1, 1, np.array([[np.nan, np.nan], [1.0, 2.0]]))
    assert t.n_frames == 2


def test_slice_frames() -> None:
    p = _possession(start_game_clock=100.0, meta={"k": "v"})
    part = p.slice_frames(1, 3)
    assert part.n_frames == 2
    np.testing.assert_array_equal(part.tracks[0].xy, p.tracks[0].xy[1:3])
    assert part.ball is not None and part.ball.shape == (2, 3)
    assert part.start_game_clock == pytest.approx(99.5)  # 1 frame at 2 fps
    part.meta["k"] = "changed"
    assert p.meta["k"] == "v"  # meta is copied


@pytest.mark.parametrize(("start", "stop"), [(-1, 2), (2, 2), (0, 5)])
def test_slice_frames_rejects_bad_ranges(start: int, stop: int) -> None:
    with pytest.raises(IndexError):
        _possession().slice_frames(start, stop)
