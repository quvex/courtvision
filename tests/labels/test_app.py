from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from feature_helpers import make_possession, still

from courtvision.labels.app import Controller
from courtvision.labels.dataset import LabelConfig, PossessionInfo
from courtvision.labels.rules import RuleResult
from courtvision.labels.session import Session, SessionConfig
from courtvision.labels.store import LabelStore


def _infos(n: int = 3) -> dict[str, PossessionInfo]:
    out = {}
    for k in range(n):
        p = make_possession([still(20, 25, 30)], [still(22, 25, 30)], fps=25.0)
        p = replace(
            p,
            game_id="0021500504",
            possession_id=100 + k,
            start_game_clock=40.0,
            meta={"end_description": f"shot {k}"},
        )
        info = PossessionInfo(p, {1: "Will Barton"}, {1: "DEN", 2: "GSW"})
        out[info.key] = info
    return out


def _controller(tmp_path: Path, cfg: SessionConfig | None = None) -> Controller:
    infos = _infos()
    order = sorted(infos)
    session = Session(order, LabelStore(tmp_path / "l.csv"), cfg or SessionConfig())
    return Controller(session, infos)


def test_label_keys_save_with_unsure_and_note(tmp_path: Path) -> None:
    c = _controller(tmp_path)
    first = c.item
    assert first is not None
    c.on_key("u")
    c.on_key("t")
    assert c.typing and not c.on_key("1")  # shortcuts are off while typing
    c.submit_note("pop")
    assert c.on_key("1") is True  # saved, moved on
    row = c.session.store.rows[0]
    assert (row.possession_id, row.label, row.unsure, row.note) == (
        first.possession_id,
        "pick_and_roll",
        True,
        "pop",
    )
    assert not c.unsure and c.note == ""  # reset for the next possession
    assert "saved label: pick-and-roll (unsure)" in c.status()


def test_playback_keys(tmp_path: Path) -> None:
    c = _controller(tmp_path)
    pb = c.playback
    assert pb is not None and pb.playing
    c.on_key(" ")
    assert not pb.playing
    c.on_key("right")
    c.on_key("shift+right")
    assert pb.frame == 11
    c.on_key("left")
    assert pb.frame == 10
    c.on_key("]")
    assert pb.speed == 2.0
    c.on_key("[")
    c.on_key("[")
    assert pb.speed == 0.5
    c.on_key("r")
    assert pb.frame == 0 and pb.playing


def test_skip_back_handler_quit(tmp_path: Path) -> None:
    c = _controller(tmp_path)
    first = c.item
    c.on_key("h")
    assert not c.show_handler and "handler ring off" in c.status()
    assert c.on_key("n") is True and c.item != first
    assert c.on_key("b") is True and c.item == first
    c.on_key("q")
    assert c.quit


def test_back_shows_existing_label_and_unsure(tmp_path: Path) -> None:
    c = _controller(tmp_path)
    c.on_key("u")
    c.on_key("3")
    c.on_key("b")
    assert c.unsure  # restored from the saved row
    assert "current label: post-up" in c.status()


def test_header_shows_teams_quarter_clock_and_pbp_text(tmp_path: Path) -> None:
    c = _controller(tmp_path)
    assert c.playback is not None
    c.playback.step(25)  # 1 s in
    header = c.header()
    assert "DEN (offense) vs GSW" in header and "Q1" in header and "0:39.0" in header
    assert "Ends with: shot 0" in header


def test_recheck_is_announced_and_hides_label(tmp_path: Path) -> None:
    cfg = SessionConfig(recheck_every=2, recheck_n=1, recheck_exclude_recent=1)
    c = _controller(tmp_path, cfg)
    c.on_key("2")
    c.on_key("4")
    assert c.item is not None and c.item.is_recheck
    assert "CONSISTENCY CHECK" in c.status() and "current label" not in c.status()
    c.on_key("b")
    assert "back is off" in c.status()
    c.on_key("6")
    assert c.session.store.rechecks()[0].label == "other"


def test_all_labelled_header(tmp_path: Path) -> None:
    c = _controller(tmp_path, SessionConfig(recheck_every=1000))
    for _ in range(3):
        c.on_key("6")
    assert c.item is None and "All possessions labelled" in c.header()


def test_label_config_from_yaml(tmp_path: Path) -> None:
    path = tmp_path / "cfg.yaml"
    path.write_text(
        "games: [a.json]\npbp: {dir: pbp, min_halfcourt_s: 4.0}\n"
        "session: {seed: 3, recheck_every: 50}\nlabels_path: x.csv\n"
    )
    cfg = LabelConfig.from_yaml(path)
    assert cfg.pbp_dir == Path("pbp") and cfg.pbp.min_halfcourt_s == 4.0
    assert cfg.session.seed == 3 and cfg.session.recheck_every == 50
    assert cfg.session.recheck_exclude_recent == 50 and cfg.labels_path == Path("x.csv")
    assert np.isclose(cfg.pbp.fps, 25.0)


class FakeClock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def _ruled(tmp_path: Path, show: bool = True) -> tuple[Controller, FakeClock]:
    infos = _infos()
    clock = FakeClock()
    rules = {k: RuleResult("pick_and_roll", "screen by X") for k in infos}
    session = Session(sorted(infos), LabelStore(tmp_path / "l.csv"), SessionConfig())
    return Controller(session, infos, rule_labels=rules, show_rule=show, clock=clock), clock


def test_rule_is_hidden_before_and_flashed_after_answer(tmp_path: Path) -> None:
    c, clock = _ruled(tmp_path)
    assert c.active_flash() is None
    assert "pick" not in c.header() + c.status()  # never shown before answering
    c.on_key("2")
    flash = c.active_flash()
    assert flash is not None and not flash.agree
    assert flash.text.startswith("last possession: you isolation, rule pick-and-roll (DIFFERENT)")
    assert "screen by X" in flash.text
    assert c.session.store.rows[0].rule_label == "pick_and_roll"  # stored with my label
    clock.t += 1.0
    assert c.active_flash() is not None
    clock.t += 0.5
    assert c.active_flash() is None
    c.on_key("1")
    flash = c.active_flash()
    assert flash is not None and flash.agree


def test_rule_flash_can_be_switched_off_but_is_still_stored(tmp_path: Path) -> None:
    c, _ = _ruled(tmp_path, show=False)
    c.on_key("4")
    assert c.active_flash() is None
    assert c.session.store.rows[0].rule_label == "pick_and_roll"
