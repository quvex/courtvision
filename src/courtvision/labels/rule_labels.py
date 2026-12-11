"""Run the rule labeller over possessions and read/write ``rule_labels.csv``.

Columns: ``possession_id, rule_label, reason, rules_version``.
"""

from __future__ import annotations

import csv
import os
from collections.abc import Mapping
from pathlib import Path

from courtvision.labels.dataset import PossessionInfo
from courtvision.labels.rules import RULES_VERSION, RuleConfig, RuleResult, label_possession
from courtvision.labels.taxonomy import LABELS

RULE_FIELDS = ("possession_id", "rule_label", "reason", "rules_version")


def compute_rule_labels(
    infos: Mapping[str, PossessionInfo], cfg: RuleConfig | None = None
) -> dict[str, RuleResult]:
    return {
        key: label_possession(info.possession, names=info.names, cfg=cfg)
        for key, info in sorted(infos.items())
    }


def write_rule_labels(path: Path, results: Mapping[str, RuleResult]) -> None:
    """Write atomically (temp file + rename) so a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(RULE_FIELDS)
        for key, r in results.items():
            w.writerow([key, r.label, r.reason, RULES_VERSION])
    os.replace(tmp, path)


def read_rule_labels(path: Path) -> dict[str, RuleResult]:
    if not path.exists():
        return {}
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    out: dict[str, RuleResult] = {}
    for row in rows:
        if row["rule_label"] not in LABELS:
            raise ValueError(f"unknown rule label {row['rule_label']!r} in {path}")
        out[row["possession_id"]] = RuleResult(row["rule_label"], row["reason"])
    return out
