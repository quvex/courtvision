"""Builders for tiny synthetic SportVU games (same JSON shape as the real logs)."""

from __future__ import annotations

from typing import Any

HOME, AWAY = 100, 200
HOME_PIDS = [1, 2, 3, 4, 5]
AWAY_PIDS = [6, 7, 8, 9, 10]
DT_MS = 40  # 25 Hz
T0 = 1_000_000


def make_moment(
    i: int,
    *,
    period: int = 1,
    side_x: float = 20.0,
    shot_clock: float | None = None,
    game_clock: float | None = None,
    ball_carrier: int = 1,
    drop_ball: bool = False,
    home_pids: list[int] | None = None,
    ball_z: float = 4.0,
) -> list[Any]:
    """Frame i: all players spread around x=side_x, the ball on ``ball_carrier``."""
    gc = 700.0 - i * DT_MS / 1000 if game_clock is None else game_clock
    sc = 24.0 - i * DT_MS / 1000 if shot_clock is None else shot_clock
    rows: list[list[float]] = []
    pids = home_pids or HOME_PIDS
    for k, pid in enumerate(pids):
        rows.append([HOME, pid, side_x + k, 10.0 + 5 * k, 0.0])
    for k, pid in enumerate(AWAY_PIDS):
        rows.append([AWAY, pid, side_x + k + 1, 12.0 + 5 * k, 0.0])
    if not drop_ball:
        carrier = next(r for r in rows if r[1] == ball_carrier)
        rows.insert(0, [-1, -1, carrier[2] + 0.1, carrier[3], ball_z])
    return [period, T0 + i * DT_MS, gc, sc, None, rows]


def make_game(moments: list[list[Any]], *, split_events: bool = True) -> dict[str, Any]:
    def team(tid: int, pids: list[int], abbr: str) -> dict[str, Any]:
        return {
            "teamid": tid,
            "abbreviation": abbr,
            "players": [{"playerid": p, "firstname": "P", "lastname": str(p)} for p in pids],
        }

    teams = {"home": team(HOME, HOME_PIDS, "HHH"), "visitor": team(AWAY, AWAY_PIDS, "AAA")}
    if split_events:  # overlapping events, like real SportVU: each moment appears twice
        half = len(moments) // 2
        events = [
            {"eventId": "1", **teams, "moments": moments[: half + 10]},
            {"eventId": "2", **teams, "moments": moments[half - 10 :]},
        ]
    else:
        events = [{"eventId": "1", **teams, "moments": moments}]
    return {"gameid": "0000000001", "gamedate": "2016-01-01", "events": events}
