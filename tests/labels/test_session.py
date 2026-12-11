from __future__ import annotations

from pathlib import Path

from courtvision.labels.session import (
    Item,
    Session,
    SessionConfig,
    build_order,
    load_order,
    recheck_blocks,
)
from courtvision.labels.store import LabelStore

IDS = [f"g{g}_{i}" for g in (1, 2) for i in range(6)]  # 12 possessions from 2 games
SMALL = SessionConfig(seed=0, recheck_every=4, recheck_n=2, recheck_exclude_recent=1)


def test_order_is_seeded_mixed_and_stable_when_games_are_added(tmp_path: Path) -> None:
    order = build_order(IDS, [], seed=0)
    assert sorted(order) == sorted(IDS) and order != sorted(IDS)
    assert order == build_order(IDS, [], seed=0)
    assert {pid[:2] for pid in order[:4]} == {"g1", "g2"}  # mixed across games early on
    more = [*IDS, "g3_0", "g3_1"]
    extended = build_order(more, order, seed=0)
    assert extended[: len(order)] == order and sorted(extended[len(order) :]) == ["g3_0", "g3_1"]

    path = tmp_path / "order.json"
    assert load_order(path, IDS, 0) == order
    assert load_order(path, IDS, 99) == order  # the saved order wins over a new seed


def test_resume_starts_at_first_unlabelled(tmp_path: Path) -> None:
    store = LabelStore(tmp_path / "l.csv")
    order = build_order(IDS, [], 0)
    s = Session(order, store, SMALL)
    s.label("other")
    s.label("handoff")
    resumed = Session(order, LabelStore(tmp_path / "l.csv"), SMALL)
    assert resumed.current == Item(order[2], is_recheck=False)
    assert resumed.n_labelled == 2


def test_skip_comes_back_next_session(tmp_path: Path) -> None:
    order = build_order(IDS, [], 0)
    s = Session(order, LabelStore(tmp_path / "l.csv"), SMALL)
    s.skip()
    assert s.current is not None and s.current.possession_id == order[1]
    assert Session(order, LabelStore(tmp_path / "l.csv"), SMALL).current == Item(order[0], False)


def test_back_shows_previous_label_and_relabel_appends(tmp_path: Path) -> None:
    order = build_order(IDS, [], 0)
    store = LabelStore(tmp_path / "l.csv")
    s = Session(order, store, SMALL)
    s.label("isolation")
    s.back()
    assert s.current == Item(order[0], False)
    current = s.current_label()
    assert current is not None and current.label == "isolation"
    s.label("post_up", unsure=True)
    assert store.current_labels()[order[0]].label == "post_up"
    assert len(store.rows) == 2  # the earlier answer is kept
    assert s.current == Item(order[1], False)  # continues at the first unlabelled


def test_recheck_block_excludes_recent_and_is_deterministic() -> None:
    labelled = [f"p{i}" for i in range(8)]
    blocks = recheck_blocks(labelled, SMALL)
    assert len(blocks) == 2  # due after the 4th and 8th label
    assert set(blocks[0]) <= {"p0", "p1", "p2"}  # p3 is the most recent: excluded
    assert set(blocks[1]) <= set(labelled[:7]) - set(blocks[0])
    assert blocks == recheck_blocks(labelled, SMALL)
    assert recheck_blocks(labelled[:3], SMALL) == []


def test_rechecks_hide_label_record_separately_and_resume_mid_block(tmp_path: Path) -> None:
    order = build_order(IDS, [], 0)
    store = LabelStore(tmp_path / "l.csv")
    s = Session(order, store, SMALL)
    for _ in range(4):
        s.label("other")
    assert s.current is not None and s.current.is_recheck
    assert s.current_label() is None  # earlier answer not shown
    first = s.current.possession_id
    assert s.back() == s.current  # no going back during a recheck
    s.label("handoff")
    assert store.rechecks()[0].possession_id == first
    assert store.current_labels()[first].label == "other"  # recheck doesn't override

    resumed = Session(order, LabelStore(tmp_path / "l.csv"), SMALL)  # quit mid-block
    assert resumed.current is not None and resumed.current.is_recheck
    assert resumed.current.possession_id != first
    resumed.label("other")
    assert resumed.current is not None and not resumed.current.is_recheck
    assert resumed.current.possession_id == order[4]


def test_back_twice_and_skipped_item_can_be_revisited(tmp_path: Path) -> None:
    order = build_order(IDS, [], 0)
    s = Session(order, LabelStore(tmp_path / "l.csv"), SMALL)
    s.label("other")  # order[0]
    s.skip()  # order[1]
    assert s.current == Item(order[2], False)
    assert s.back() == Item(order[1], False)  # skipped one is reachable again
    assert s.back() == Item(order[0], False)
    assert s.back() == Item(order[0], False)  # nothing earlier
