from __future__ import annotations

import math

import pytest

from courtvision.labels.stats import cohen_kappa, confusion, recheck_pairs, summarize
from courtvision.labels.store import LabelRow


def r(pid: str, label: str, kind: str = "label", unsure: bool = False, note: str = "") -> LabelRow:
    return LabelRow(pid, label, unsure, kind, "2026-12-11T00:00:00+00:00", note)


def test_cohen_kappa_known_values() -> None:
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    # observed 0.5, chance 0.5 -> 0
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == pytest.approx(0.0)
    # textbook example: observed 0.7, chance 0.5 -> 0.4
    a = ["y"] * 5 + ["n"] * 5
    b = ["y"] * 4 + ["n"] + ["y"] * 2 + ["n"] * 3
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    assert math.isnan(cohen_kappa([], []))


def test_recheck_compares_with_label_at_the_time() -> None:
    rows = [
        r("a", "isolation"),
        r("a", "post_up"),  # relabelled before the recheck
        r("a", "post_up", kind="recheck"),
        r("a", "other"),  # relabelled after: must not change the pair
        r("b", "handoff", kind="recheck"),  # no earlier label: ignored
    ]
    pairs = recheck_pairs(rows)
    assert [(p.possession_id, p.first, p.recheck) for p in pairs] == [("a", "post_up", "post_up")]


def test_summarize_counts_labels_tags_unsure_and_consistency() -> None:
    rows = [
        r("g1_1", "pick_and_roll", note="pop"),
        r("g1_2", "pick_and_roll", unsure=True, note="spain, pop"),
        r("g2_3", "other", note="closeout"),
        r("g2_4", "pick_and_roll", note="fake-dho"),
        r("g1_1", "pick_and_roll", kind="recheck"),
        r("g2_3", "isolation", kind="recheck"),
    ]
    text = summarize(rows)
    assert "Labelled possessions: 4" in text
    assert "pick-and-roll           3   75.0%       1" in text
    assert "pop          2   (pick-and-roll 2)" in text
    assert "closeout     1   (other 1)" in text
    assert "g1_1" not in text.split("Per game:")[1].split("Note")[0]  # games, not ids
    assert "agreement 1/2 = 50.0%" in text
    assert "disagree g2_3: other -> isolation" in text


def test_summarize_empty() -> None:
    assert "No labels yet." in summarize([])


def test_confusion_rows_are_truth() -> None:
    m = confusion(["a", "a", "b"], ["a", "b", "b"], labels=["a", "b"])
    assert m == [[1, 1], [0, 1]]


def test_rule_comparison_in_summary() -> None:
    rows = [
        r("g_1", "pick_and_roll"),
        r("g_2", "pick_and_roll"),
        r("g_3", "handoff"),
        r("g_4", "other"),
        r("g_3", "isolation"),  # relabelled: the current label is compared
    ]
    rules = {"g_1": "pick_and_roll", "g_2": "other", "g_3": "isolation", "g_4": "other"}
    text = summarize(rows, rules)
    assert "You vs rule labeller (Baseline 0): 4 possessions" in text
    assert "agreement 3/4 = 75.0%" in text
    table = text.split("confusion (rows: you, columns: rule)")[1].splitlines()
    pnr_row = next(ln for ln in table if ln.strip().startswith("pick-and-roll"))
    assert pnr_row.split()[1:7] == ["1", "0", "0", "0", "0", "1"] and pnr_row.endswith("50%")
    assert "per block" not in text  # only with more than 100 labels
    assert "You vs rule" not in summarize(rows)


def test_agreement_per_block_drift_check() -> None:
    rows = [r(f"g_{i}", "other") for i in range(150)]
    rules = {f"g_{i}": "other" if i >= 100 else "handoff" for i in range(150)}
    text = summarize(rows, rules)
    assert "   1-100    0.0%" in text and " 101-150  100.0%" in text
