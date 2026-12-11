"""Parse NBA play-by-play (PBP) CSVs for the 2015-16 SportVU games.

Source: the ``data/events/<game_id>.csv`` files of
https://github.com/sealneaward/nba-movement-data (stats.nba.com ``playbyplayv2`` format).

Rows are already in game order in the file. ``EVENTNUM`` is *not* always increasing
(e.g. a rebound can be numbered after the tip-in that follows it), so we keep file order.
``PCTIMESTRING`` is whole seconds and often a few seconds behind the tracking clock, so exact
frames must be refined against the tracking data (see :mod:`courtvision.data.segment_pbp`).
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path


class MsgType(IntEnum):
    """``EVENTMSGTYPE`` values."""

    MADE_FG = 1
    MISSED_FG = 2
    FREE_THROW = 3
    REBOUND = 4
    TURNOVER = 5
    FOUL = 6
    VIOLATION = 7
    SUBSTITUTION = 8
    TIMEOUT = 9
    JUMP_BALL = 10
    EJECTION = 11
    PERIOD_START = 12
    PERIOD_END = 13


# ``EVENTMSGACTIONTYPE`` of fouls committed by the offense (offensive foul, offensive charge).
OFFENSIVE_FOUL_ACTIONS = frozenset({4, 26})
# ``EVENTMSGACTIONTYPE`` of live-ball turnovers (bad pass, lost ball, "Poss Lost Ball" steal):
# the clock keeps running.
LIVE_BALL_TURNOVER_ACTIONS = frozenset({1, 2, 41})
# ``EVENTMSGACTIONTYPE`` of "Foul Turnover": the turnover logged alongside an offensive foul.
FOUL_TURNOVER_ACTION = 5
# ``PERSON1TYPE`` values meaning PLAYER1_ID holds a team id (team rebound, team turnover, ...).
TEAM_PERSON_TYPES = frozenset({2, 3})


@dataclass(frozen=True)
class PbpEvent:
    game_id: str
    eventnum: int
    msg_type: int
    action_type: int
    period: int
    clock_s: float  # seconds remaining in the period, whole-second resolution
    description: str
    player1_id: int | None  # None for team events
    player1_team_id: int | None
    player2_team_id: int | None

    @property
    def is_shot(self) -> bool:
        return self.msg_type in (MsgType.MADE_FG, MsgType.MISSED_FG)


def parse_clock(s: str) -> float:
    """``"11:47"`` -> 707.0 seconds remaining."""
    minutes, seconds = s.strip().split(":")
    return 60.0 * int(minutes) + float(seconds)


def _int_or_none(s: str | None) -> int | None:
    if s is None or not s.strip():
        return None
    value = int(float(s))  # the CSV writes ids as "1610612744.0"
    return value if value != 0 else None


def parse_row(row: Mapping[str, str]) -> PbpEvent:
    person1_type = _int_or_none(row.get("PERSON1TYPE"))
    p1 = _int_or_none(row.get("PLAYER1_ID"))
    p1_team = _int_or_none(row.get("PLAYER1_TEAM_ID"))
    if person1_type in TEAM_PERSON_TYPES:  # PLAYER1_ID is the team itself
        p1_team, p1 = p1_team or p1, None
    parts = (
        row.get(k, "") for k in ("HOMEDESCRIPTION", "NEUTRALDESCRIPTION", "VISITORDESCRIPTION")
    )
    return PbpEvent(
        game_id=row["GAME_ID"].strip().zfill(10),
        eventnum=int(row["EVENTNUM"]),
        msg_type=int(row["EVENTMSGTYPE"]),
        action_type=int(row["EVENTMSGACTIONTYPE"]),
        period=int(row["PERIOD"]),
        clock_s=parse_clock(row["PCTIMESTRING"]),
        description=" | ".join(p.strip() for p in parts if p and p.strip()),
        player1_id=p1,
        player1_team_id=p1_team,
        player2_team_id=_int_or_none(row.get("PLAYER2_TEAM_ID")),
    )


def parse_rows(rows: Iterable[Mapping[str, str]]) -> list[PbpEvent]:
    """Parse rows, keeping file order (which is game order)."""
    return [parse_row(r) for r in rows]


def load_pbp(path: Path) -> list[PbpEvent]:
    with Path(path).open(newline="") as fh:
        return parse_rows(csv.DictReader(fh))
