from __future__ import annotations

from pathlib import Path

import pytest

from courtvision.labels.rule_labels import read_rule_labels, write_rule_labels
from courtvision.labels.rules import RuleResult


def test_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "rule_labels.csv"
    results = {
        "g_1": RuleResult("handoff", "handed A -> B at 1.2 ft, 3.0 s"),
        "g_2": RuleResult("other", "closeout: B held 1.0 s, no screen"),
    }
    write_rule_labels(path, results)
    assert path.read_text().splitlines()[0] == "possession_id,rule_label,reason,rules_version"
    assert read_rule_labels(path) == results
    assert read_rule_labels(tmp_path / "missing.csv") == {}


def test_unknown_label_rejected(tmp_path: Path) -> None:
    path = tmp_path / "r.csv"
    path.write_text("possession_id,rule_label,reason,rules_version\ng_1,zone,x,v1\n")
    with pytest.raises(ValueError, match="zone"):
        read_rule_labels(path)
