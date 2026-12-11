from __future__ import annotations

import json
from pathlib import Path

import pytest
from sportvu_fixtures import make_game, make_moment

from courtvision.data.segment_pbp import PbpSegmentConfig
from courtvision.labels.dataset import load_game_possessions

PBP = (
    "GAME_ID,EVENTNUM,EVENTMSGTYPE,EVENTMSGACTIONTYPE,PERIOD,PCTIMESTRING,HOMEDESCRIPTION,"
    "PERSON1TYPE,PLAYER1_ID,PLAYER1_TEAM_ID,PLAYER2_TEAM_ID\n"
    "0000000001,7,1,1,1,11:31,Made jumper,4,1,100,\n"
)


def _files(tmp_path: Path) -> tuple[Path, Path]:
    frames = [make_moment(i) for i in range(200)]
    frames += [make_moment(i, ball_z=12.0) for i in range(200, 206)]
    game = tmp_path / "0000000001.json"
    game.write_text(json.dumps(make_game(frames)))
    pbp_dir = tmp_path / "pbp"
    pbp_dir.mkdir()
    (pbp_dir / "0000000001.csv").write_text(PBP)
    return game, pbp_dir


def test_possessions_are_cached_and_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    game, pbp_dir = _files(tmp_path)
    cache = tmp_path / "cache"
    cfg = PbpSegmentConfig()
    first = load_game_possessions(game, pbp_dir, cfg, cache)
    assert [i.key for i in first] == ["0000000001_7"]
    assert first[0].teams == {100: "HHH", 200: "AAA"}
    assert len(list(cache.glob("0000000001-*.pkl"))) == 1

    def fail(path: Path) -> None:
        raise AssertionError("should have used the cache")

    monkeypatch.setattr("courtvision.labels.dataset.load_game", fail)
    again = load_game_possessions(game, pbp_dir, cfg, cache)
    assert [i.key for i in again] == ["0000000001_7"]


def test_cache_key_changes_with_config(tmp_path: Path) -> None:
    game, pbp_dir = _files(tmp_path)
    cache = tmp_path / "cache"
    load_game_possessions(game, pbp_dir, PbpSegmentConfig(), cache)
    load_game_possessions(game, pbp_dir, PbpSegmentConfig(min_halfcourt_s=4.0), cache)
    assert len(list(cache.glob("*.pkl"))) == 2
