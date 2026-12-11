"""Append-only CSV of labels: ``possession_id, label, unsure, kind, timestamp, note``.

Every answer is a new row, so nothing is ever overwritten and a crash loses at most the row
being written. Each write is flushed and fsynced.

* ``kind == "label"``: a normal label. The **latest** label row per possession is its current
  label, so relabelling after going back just appends.
* ``kind == "recheck"``: a blind consistency re-label. It never changes the current label.
"""

from __future__ import annotations

import csv
import datetime as dt
import os
import shutil
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from courtvision.labels.taxonomy import LABELS

FIELDS = ("possession_id", "label", "unsure", "kind", "timestamp", "note", "rule_label")
KINDS = ("label", "recheck")


@dataclass(frozen=True)
class LabelRow:
    possession_id: str
    label: str
    unsure: bool
    kind: str
    timestamp: str  # ISO 8601, UTC
    note: str = ""
    rule_label: str = ""  # what the rule labeller said (shown only after answering); "" if none

    def __post_init__(self) -> None:
        if self.label not in LABELS:
            raise ValueError(f"unknown label {self.label!r}")
        if self.rule_label and self.rule_label not in LABELS:
            raise ValueError(f"unknown rule label {self.rule_label!r}")
        if self.kind not in KINDS:
            raise ValueError(f"unknown kind {self.kind!r}")


def possession_key(game_id: str, possession_id: int) -> str:
    """Stable id used in the CSV, e.g. ``0021500504_392`` (game id + ending EVENTNUM)."""
    return f"{game_id}_{possession_id}"


def now_iso() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


class LabelStore:
    """Reads and appends rows of one labels CSV (created with a header on first write)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.rows: list[LabelRow] = list(read_rows(self.path)) if self.path.exists() else []
        if self.path.exists():
            self._upgrade_header()

    def _upgrade_header(self) -> None:
        """Rewrite a file written before a column was added (keeps a ``.bak`` copy)."""
        with self.path.open(newline="") as fh:
            header = next(csv.reader(fh), [])
        if tuple(header) == FIELDS:
            return
        backup = self.path.with_suffix(self.path.suffix + ".bak")
        shutil.copy2(self.path, backup)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with tmp.open("w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(FIELDS)
            writer.writerows(_as_csv(r) for r in self.rows)
        os.replace(tmp, self.path)

    def append(self, row: LabelRow) -> None:
        new_file = not self.path.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", newline="") as fh:
            writer = csv.writer(fh)
            if new_file:
                writer.writerow(FIELDS)
            writer.writerow(_as_csv(row))
            fh.flush()
            os.fsync(fh.fileno())
        self.rows.append(row)

    def current_labels(self) -> dict[str, LabelRow]:
        """Latest ``label`` row per possession (rechecks ignored)."""
        out: dict[str, LabelRow] = {}
        for row in self.rows:
            if row.kind == "label":
                out[row.possession_id] = row
        return out

    def labelled_in_order(self) -> list[str]:
        """Distinct labelled possession ids in the order they were *first* labelled."""
        seen: dict[str, None] = {}
        for row in self.rows:
            if row.kind == "label":
                seen.setdefault(row.possession_id, None)
        return list(seen)

    def rechecks(self) -> list[LabelRow]:
        return [r for r in self.rows if r.kind == "recheck"]


def _as_csv(row: LabelRow) -> list[str]:
    return [
        row.possession_id,
        row.label,
        str(int(row.unsure)),
        row.kind,
        row.timestamp,
        row.note,
        row.rule_label,
    ]


def read_rows(path: Path) -> Iterable[LabelRow]:
    with Path(path).open(newline="") as fh:
        for raw in csv.DictReader(fh):
            yield LabelRow(
                possession_id=raw["possession_id"],
                label=raw["label"],
                unsure=raw["unsure"].strip() in ("1", "true", "True"),
                kind=raw["kind"],
                timestamp=raw["timestamp"],
                note=raw.get("note") or "",
                rule_label=raw.get("rule_label") or "",
            )
