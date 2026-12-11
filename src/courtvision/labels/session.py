"""Labelling session logic, without any GUI: order, resume, skip, back and recheck blocks.

Everything except the in-session history is derived from the labels CSV and the saved order, so
quitting at any point (even in the middle of a recheck block) resumes exactly.

Recheck blocks: after the ``k * recheck_every``-th distinct possession is labelled, ``recheck_n``
possessions are shown again without their label. They're drawn with a seed from the possessions
labelled before that point, excluding the ``recheck_exclude_recent`` most recent ones and any
possession rechecked in an earlier block.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from courtvision.labels.store import LabelRow, LabelStore, now_iso


@dataclass(frozen=True)
class SessionConfig:
    seed: int = 0
    recheck_every: int = 100
    recheck_n: int = 10
    recheck_exclude_recent: int = 50


@dataclass(frozen=True)
class Item:
    possession_id: str
    is_recheck: bool


def build_order(ids: Sequence[str], saved: Sequence[str], seed: int) -> list[str]:
    """Keep the saved order (dropping ids that no longer exist) and append new ids in a seeded
    shuffle, so possessions from all games are mixed and earlier positions never move."""
    present = set(ids)
    order = [i for i in saved if i in present]
    new = sorted(present - set(order))
    rng = np.random.default_rng([seed, len(order)])
    return order + [new[k] for k in rng.permutation(len(new))]


def load_order(path: Path, ids: Sequence[str], seed: int) -> list[str]:
    """Read ``path`` (if it exists), extend it with new ids and write it back."""
    saved: list[str] = json.loads(path.read_text()) if path.exists() else []
    order = build_order(ids, saved, seed)
    if order != saved:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(order, indent=0) + "\n")
    return order


def recheck_blocks(labelled: Sequence[str], cfg: SessionConfig) -> list[list[str]]:
    """The possessions chosen for each recheck block that is due, in block order."""
    blocks: list[list[str]] = []
    used: set[str] = set()
    for k in range(1, len(labelled) // cfg.recheck_every + 1):
        cutoff = k * cfg.recheck_every - cfg.recheck_exclude_recent
        pool = [pid for pid in labelled[: max(cutoff, 0)] if pid not in used]
        rng = np.random.default_rng([cfg.seed, k])
        n = min(cfg.recheck_n, len(pool))
        chosen = [pool[i] for i in sorted(rng.choice(len(pool), size=n, replace=False))]
        rng.shuffle(chosen)
        blocks.append(chosen)
        used.update(chosen)
    return blocks


class Session:
    """Which possession to show next, and what each action records."""

    def __init__(self, order: Sequence[str], store: LabelStore, cfg: SessionConfig) -> None:
        self.order = list(order)
        self.store = store
        self.cfg = cfg
        self.skipped: set[str] = set()  # this session only; they come back next session
        self.history: list[str] = []  # normal items shown, for "back"
        self.current: Item | None = None
        self.advance()

    # -- queries -------------------------------------------------------------------------

    def pending_rechecks(self) -> list[str]:
        done = {r.possession_id for r in self.store.rechecks()}
        blocks = recheck_blocks(self.store.labelled_in_order(), self.cfg)
        return [pid for block in blocks for pid in block if pid not in done]

    def next_item(self) -> Item | None:
        for pid in self.pending_rechecks():
            if pid not in self.skipped:
                return Item(pid, is_recheck=True)
        labelled = self.store.current_labels()
        for pid in self.order:
            if pid not in labelled and pid not in self.skipped:
                return Item(pid, is_recheck=False)
        return None

    def current_label(self) -> LabelRow | None:
        """The existing label of the current item, or None. Always None for a recheck."""
        if self.current is None or self.current.is_recheck:
            return None
        return self.store.current_labels().get(self.current.possession_id)

    @property
    def n_labelled(self) -> int:
        return len(self.store.current_labels())

    @property
    def n_total(self) -> int:
        return len(self.order)

    # -- actions -------------------------------------------------------------------------

    def advance(self) -> Item | None:
        cur = self.current
        if cur is not None and not cur.is_recheck and self.history[-1:] != [cur.possession_id]:
            self.history.append(cur.possession_id)
        self.current = self.next_item()
        return self.current

    def label(
        self, label: str, *, unsure: bool = False, note: str = "", rule_label: str = ""
    ) -> Item | None:
        """Save a label (or a recheck answer) for the current item and move on."""
        if self.current is None:
            return None
        kind = "recheck" if self.current.is_recheck else "label"
        self.store.append(
            LabelRow(
                self.current.possession_id,
                label,
                unsure,
                kind,
                now_iso(),
                note.strip(),
                rule_label,
            )
        )
        return self.advance()

    def skip(self) -> Item | None:
        if self.current is not None:
            self.skipped.add(self.current.possession_id)
        return self.advance()

    def back(self) -> Item | None:
        """Go to the previous normal possession. Not available during a recheck."""
        if self.current is None or self.current.is_recheck:
            return self.current
        while self.history and self.history[-1] == self.current.possession_id:
            self.history.pop()
        if not self.history:
            return self.current
        target = self.history.pop()
        self.skipped.discard(target)
        self.current = Item(target, is_recheck=False)
        return self.current
