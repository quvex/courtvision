"""The six M2 play-type labels and the edge-case note tags (see ``docs/labelling_guide.md``)."""

from __future__ import annotations

LABELS: tuple[str, ...] = (
    "pick_and_roll",
    "isolation",
    "post_up",
    "handoff",
    "off_ball_screen",
    "other",
)
# Key "1" -> LABELS[0], ..., "6" -> LABELS[5].
LABEL_KEYS: dict[str, str] = {str(i + 1): label for i, label in enumerate(LABELS)}
DISPLAY: dict[str, str] = {
    "pick_and_roll": "pick-and-roll",
    "isolation": "isolation",
    "post_up": "post-up",
    "handoff": "handoff",
    "off_ball_screen": "off-ball screen",
    "other": "other",
}
# Exact tags counted by ``label-stats`` when they appear as words in a note.
NOTE_TAGS: tuple[str, ...] = ("pop", "spain", "fake-dho", "closeout")


def note_tags(note: str) -> list[str]:
    """The known tags in a note (whitespace- or comma-separated words), in tag order."""
    words = set(note.replace(",", " ").lower().split())
    return [tag for tag in NOTE_TAGS if tag in words]
