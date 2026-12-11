"""Summaries of the labels CSV: class balance, unsure rate, note tags and self-consistency.

Consistency compares each recheck with the label that possession had **at the time of the
recheck** (the latest earlier ``label`` row). Cohen's kappa corrects the agreement for what
two random labellings with the same class frequencies would reach by chance:
``kappa = (p_observed - p_chance) / (1 - p_chance)``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from courtvision.labels.store import LabelRow
from courtvision.labels.taxonomy import DISPLAY, LABELS, NOTE_TAGS, note_tags


@dataclass(frozen=True)
class RecheckPair:
    possession_id: str
    first: str  # label in effect when the recheck was made
    recheck: str


def recheck_pairs(rows: Sequence[LabelRow]) -> list[RecheckPair]:
    """Pair every recheck with the label the possession had just before it."""
    current: dict[str, str] = {}
    pairs: list[RecheckPair] = []
    for row in rows:  # file order is time order
        if row.kind == "label":
            current[row.possession_id] = row.label
        elif row.possession_id in current:
            pairs.append(RecheckPair(row.possession_id, current[row.possession_id], row.label))
    return pairs


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    """Cohen's kappa of two equal-length label sequences (NaN if empty, 1.0 if chance is 1)."""
    if len(a) != len(b):
        raise ValueError("sequences must have the same length")
    n = len(a)
    if n == 0:
        return float("nan")
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    chance = sum(ca[k] * cb[k] for k in ca) / n**2
    return 1.0 if chance == 1.0 else (observed - chance) / (1.0 - chance)


def confusion(
    truth: Sequence[str], pred: Sequence[str], labels: Sequence[str] = LABELS
) -> list[list[int]]:
    """``m[i][j]`` = number with ``truth == labels[i]`` and ``pred == labels[j]``."""
    index = {lb: i for i, lb in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for t, p in zip(truth, pred, strict=True):
        m[index[t]][index[p]] += 1
    return m


def _short(label: str) -> str:
    return {
        "pick_and_roll": "PnR",
        "off_ball_screen": "offball",
        "post_up": "post",
        "isolation": "iso",
    }.get(label, label[:7])


def rule_comparison(
    labels: Mapping[str, LabelRow], order: Sequence[str], rules: Mapping[str, str], block: int = 100
) -> list[str]:
    """Your current labels vs the rule labeller (``rules``: possession id -> rule label)."""
    ids = [pid for pid in order if pid in labels and pid in rules]
    lines = ["", f"You vs rule labeller (Baseline 0): {len(ids)} possessions"]
    if not ids:
        return lines
    mine = [labels[pid].label for pid in ids]
    rule = [rules[pid] for pid in ids]
    agree = sum(a == b for a, b in zip(mine, rule, strict=True))
    lines.append(f"  agreement {agree}/{len(ids)} = {100 * agree / len(ids):.1f}%")
    lines.append(f"  Cohen's kappa {cohen_kappa(mine, rule):.2f}")
    m = confusion(mine, rule)
    lines.append("  confusion (rows: you, columns: rule)")
    lines.append("    " + " " * 16 + "".join(f"{_short(lb):>8s}" for lb in LABELS) + "   recall")
    for i, lb in enumerate(LABELS):
        total = sum(m[i])
        recall = f"{100 * m[i][i] / total:5.0f}%" if total else "    -"
        lines.append(f"    {DISPLAY[lb]:16s}" + "".join(f"{v:8d}" for v in m[i]) + f"   {recall}")
    prec = []
    for j, _ in enumerate(LABELS):
        col = sum(m[i][j] for i in range(len(LABELS)))
        prec.append(f"{100 * m[j][j] / col:7.0f}%" if col else "       -")
    lines.append(f"    {'precision':16s}" + "".join(prec))
    if len(ids) > block:  # drift check: does agreement creep up as you see the rule's answers?
        lines.append(f"  agreement per block of {block} labels (in labelling order):")
        for k in range(0, len(ids), block):
            chunk = list(zip(mine[k : k + block], rule[k : k + block], strict=True))
            a = sum(x == y for x, y in chunk)
            lines.append(f"    {k + 1:4d}-{k + len(chunk):<4d} {100 * a / len(chunk):5.1f}%")
    return lines


def summarize(rows: Sequence[LabelRow], rules: Mapping[str, str] | None = None) -> str:
    """Human-readable report (printed by ``courtvision label-stats``)."""
    current: dict[str, LabelRow] = {}
    for row in rows:
        if row.kind == "label":
            current[row.possession_id] = row
    labels = list(current.values())
    n = len(labels)
    lines = [f"Labelled possessions: {n}  (rows in file: {len(rows)})", ""]
    if n == 0:
        return "\n".join([*lines, "No labels yet."])

    by_label = Counter(r.label for r in labels)
    lines.append("Per label:            count   share   unsure")
    for label in LABELS:
        k = by_label[label]
        unsure = sum(r.unsure for r in labels if r.label == label)
        lines.append(f"  {DISPLAY[label]:18s} {k:6d}  {100 * k / n:5.1f}%  {unsure:6d}")
    n_unsure = sum(r.unsure for r in labels)
    lines.append(f"  {'unsure (all)':18s} {n_unsure:6d}  {100 * n_unsure / n:5.1f}%")

    lines += ["", "Per game:"]
    games = Counter(r.possession_id.rsplit("_", 1)[0] for r in labels)
    for game, k in sorted(games.items()):
        lines.append(f"  {game}  {k:4d}")

    tags = Counter(tag for r in labels for tag in note_tags(r.note))
    lines += ["", "Note tags (current labels):"]
    for tag in NOTE_TAGS:
        with_label = Counter(r.label for r in labels if tag in note_tags(r.note))
        detail = ", ".join(f"{DISPLAY[lb]} {c}" for lb, c in with_label.most_common())
        lines.append(f"  {tag:9s} {tags[tag]:4d}" + (f"   ({detail})" if detail else ""))

    pairs = recheck_pairs(rows)
    lines += ["", f"Consistency rechecks: {len(pairs)}"]
    if pairs:
        agree = sum(p.first == p.recheck for p in pairs)
        kappa = cohen_kappa([p.first for p in pairs], [p.recheck for p in pairs])
        lines.append(f"  agreement {agree}/{len(pairs)} = {100 * agree / len(pairs):.1f}%")
        lines.append(f"  Cohen's kappa {kappa:.2f}")
        for p in pairs:
            if p.first != p.recheck:
                lines.append(
                    f"  disagree {p.possession_id}: {DISPLAY[p.first]} -> {DISPLAY[p.recheck]}"
                )
    if rules is not None:
        order = list(dict.fromkeys(r.possession_id for r in rows if r.kind == "label"))
        lines += rule_comparison(current, order, rules)
    return "\n".join(lines)
