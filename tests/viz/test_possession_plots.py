from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pytest
from sportvu_fixtures import make_game, make_moment

from courtvision.schema import Possession, Track
from courtvision.viz.possession_plots import PlotConfig, direction_inconsistent, half_of, run


def _poss(period: int, team: int, side: str) -> Possession:
    xy = np.zeros((2, 2))
    return Possession(
        game_id="g",
        possession_id=0,
        period=period,
        fps=1.0,
        offense_team_id=team,
        defense_team_id=99 - team,
        tracks=(Track(1, team, xy), Track(2, 99 - team, xy)),
        meta={"side": side},
    )


def test_half_of() -> None:
    assert [half_of(p) for p in (1, 2, 3, 4, 5, 6)] == [1, 1, 2, 2, 3, 4]


def test_direction_inconsistent_counts_minority() -> None:
    ps = [_poss(1, 1, "left"), _poss(2, 1, "left"), _poss(1, 1, "right"), _poss(3, 1, "right")]
    assert direction_inconsistent(ps) == 1


def test_run_end_to_end_on_syntheticmake_game(tmp_path: Path) -> None:
    moments = [make_moment(i) for i in range(60)]
    moments += [make_moment(i, shot_clock=24.0 - (i - 60) * 0.04) for i in range(60, 120)]
    game_path = tmp_path / "game.json"
    game_path.write_text(json.dumps(make_game(moments)))
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        f"games: [{game_path}]\nn_plots: 5\nout_root: {tmp_path / 'exp'}\n"
        "segment: {min_duration_s: 1.0, fps: 5.0}\n"
    )
    assert PlotConfig.from_yaml(cfg_path).segment.fps == 5.0
    out = run(cfg_path, today=dt.date(2026, 1, 2))
    assert out.name == "2026-01-02-m1-plots"
    summary = json.loads((out / "summary.json").read_text())
    assert summary["n_possessions_total"] == 2
    assert len(list(out.glob("possession_*.png"))) == 2
    assert (out / "config.yaml").exists()


def _write_game(tmp_path: Path) -> Path:
    moments = [make_moment(i) for i in range(60)]
    moments += [make_moment(i, shot_clock=24.0 - (i - 60) * 0.04) for i in range(60, 120)]
    game_path = tmp_path / "game.json"
    game_path.write_text(json.dumps(make_game(moments)))
    return game_path


def test_run_plots_explicit_possessions_in_config_order(tmp_path: Path) -> None:
    game_path = _write_game(tmp_path)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        f"games: [{game_path}]\nout_root: {tmp_path / 'exp'}\nname: checks\n"
        "segment: {min_duration_s: 1.0, fps: 5.0}\n"
        "explicit:\n  - {game: '0000000001', possession_id: 1}\n"
        "  - {game: '0000000001', possession_id: 0}\n"
    )
    out = run(cfg_path, today=dt.date(2026, 1, 2))
    plotted = json.loads((out / "summary.json").read_text())["plotted"]
    assert [p["possession_id"] for p in plotted] == [1, 0]


def test_run_explicit_missing_possession_raises(tmp_path: Path) -> None:
    game_path = _write_game(tmp_path)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        f"games: [{game_path}]\nout_root: {tmp_path / 'exp'}\n"
        "segment: {min_duration_s: 1.0, fps: 5.0}\n"
        "explicit: [{game: '0000000001', possession_id: 7}]\n"
    )
    with pytest.raises(KeyError, match="not found"):
        run(cfg_path, today=dt.date(2026, 1, 2))


def test_run_with_pbp_segmentation(tmp_path: Path) -> None:
    frames = [make_moment(i) for i in range(200)]
    frames += [make_moment(i, ball_z=12.0) for i in range(200, 206)]
    game_path = tmp_path / "game.json"
    game_path.write_text(json.dumps(make_game(frames)))
    pbp_dir = tmp_path / "pbp"
    pbp_dir.mkdir()
    (pbp_dir / "0000000001.csv").write_text(
        "GAME_ID,EVENTNUM,EVENTMSGTYPE,EVENTMSGACTIONTYPE,PERIOD,PCTIMESTRING,HOMEDESCRIPTION,"
        "PERSON1TYPE,PLAYER1_ID,PLAYER1_TEAM_ID,PLAYER2_TEAM_ID\n"
        "0000000001,7,1,1,1,11:31,Made jumper,4,1,100,\n"  # tracking clock at release: 692.04
    )
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        f"games: [{game_path}]\nout_root: {tmp_path / 'exp'}\n"
        f"pbp: {{dir: {pbp_dir}, min_halfcourt_s: 5.0}}\n"
    )
    cfg = PlotConfig.from_yaml(cfg_path)
    assert cfg.pbp_dir == pbp_dir and cfg.pbp.min_halfcourt_s == 5.0
    summary = json.loads((run(cfg_path, today=dt.date(2026, 1, 2)) / "summary.json").read_text())
    assert summary["segmenter"] == "pbp"
    assert summary["games"][0]["segmentation"]["kept"] == 1.0
    assert summary["plotted"][0]["possession_id"] == 7
    assert summary["plotted"][0]["end_description"] == "Made jumper"
    transition = summary["games"][0]["transition"]
    assert transition["n_starts_far"] == 0  # the fixture starts in the half court
    assert transition["n_offense_beyond_40ft_at_start_counts"]["0"] == 1
