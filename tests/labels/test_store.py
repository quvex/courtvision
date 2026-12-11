from __future__ import annotations

from pathlib import Path

import pytest

from courtvision.labels.store import FIELDS, LabelRow, LabelStore, possession_key
from courtvision.labels.taxonomy import LABEL_KEYS, LABELS, note_tags


def row(pid: str, label: str = "other", kind: str = "label", **kw: object) -> LabelRow:
    return LabelRow(
        pid,
        label,
        bool(kw.get("unsure", False)),
        kind,
        "2026-12-11T00:00:00+00:00",
        str(kw.get("note", "")),
    )


def test_label_keys_cover_six_labels() -> None:
    assert len(LABELS) == 6 and list(LABEL_KEYS) == ["1", "2", "3", "4", "5", "6"]
    assert LABEL_KEYS["1"] == "pick_and_roll" and LABEL_KEYS["6"] == "other"


def test_note_tags_exact_words_only() -> None:
    assert note_tags("pop, closeout late") == ["pop", "closeout"]
    assert note_tags("popped out; spainish") == []
    assert note_tags("FAKE-DHO") == ["fake-dho"]


def test_possession_key() -> None:
    assert possession_key("0021500504", 392) == "0021500504_392"


def test_append_creates_header_and_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "labels" / "labels.csv"
    store = LabelStore(path)
    store.append(row("g_1", "post_up", unsure=True, note="pop, odd"))
    assert path.read_text().splitlines()[0] == ",".join(FIELDS)
    reloaded = LabelStore(path)
    assert reloaded.rows == store.rows
    assert reloaded.rows[0].unsure and reloaded.rows[0].note == "pop, odd"


def test_latest_label_wins_and_rechecks_do_not_override(tmp_path: Path) -> None:
    store = LabelStore(tmp_path / "l.csv")
    store.append(row("a", "isolation"))
    store.append(row("b", "handoff"))
    store.append(row("a", "pick_and_roll"))  # went back and relabelled
    store.append(row("a", "other", kind="recheck"))
    current = LabelStore(tmp_path / "l.csv").current_labels()
    assert current["a"].label == "pick_and_roll" and current["b"].label == "handoff"
    assert store.labelled_in_order() == ["a", "b"]
    assert [r.label for r in store.rechecks()] == ["other"]


def test_rejects_unknown_label_or_kind() -> None:
    with pytest.raises(ValueError):
        row("a", "horns")
    with pytest.raises(ValueError):
        row("a", "other", kind="guess")
