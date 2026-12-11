from __future__ import annotations

from pathlib import Path

import pytest

from courtvision.data.pbp import load_pbp, parse_clock

HEADER = (
    "GAME_ID,EVENTNUM,EVENTMSGTYPE,EVENTMSGACTIONTYPE,PERIOD,WCTIMESTRING,PCTIMESTRING,"
    "HOMEDESCRIPTION,NEUTRALDESCRIPTION,VISITORDESCRIPTION,SCORE,SCOREMARGIN,PERSON1TYPE,"
    "PLAYER1_ID,PLAYER1_NAME,PLAYER1_TEAM_ID,PERSON2TYPE,PLAYER2_ID,PLAYER2_NAME,PLAYER2_TEAM_ID"
)
# Real rows from 0021500504 (trimmed columns): EVENTNUM 394 comes before 393 in the file.
ROWS = [
    "0021500504,392,2,1,3,9:00 PM,0:31,,,MISS Barton 26' 3PT Jump Shot,,,5.0,203115,"
    "Will Barton,1610612743.0,0,0,,",
    "0021500504,394,4,0,3,9:00 PM,0:31,,,Gallinari REBOUND (Off:2 Def:1),,,5.0,201568,"
    "Danilo Gallinari,1610612743.0,0,0,,",
    "0021500504,393,1,97,3,9:00 PM,0:31,,,Gallinari 1' Tip Layup Shot (22 PTS),,,5.0,201568,"
    "Danilo Gallinari,1610612743.0,0,0,,",
    "0021500504,20,4,0,1,8:00 PM,10:17,,,Nuggets Rebound,,,3.0,1610612743,,,0,0,,",
    "0021500504,30,6,1,1,8:00 PM,8:30,Curry P.FOUL (P1.T1),,,,,4.0,201939,Stephen Curry,"
    "1610612744.0,5.0,203999,Nikola Jokic,1610612743.0",
]


@pytest.fixture
def pbp_file(tmp_path: Path) -> Path:
    path = tmp_path / "0021500504.csv"
    path.write_text("\n".join([HEADER, *ROWS]) + "\n")
    return path


def test_parse_clock() -> None:
    assert parse_clock("11:47") == 707.0
    assert parse_clock("0:31") == 31.0


def test_load_keeps_file_order_not_eventnum_order(pbp_file: Path) -> None:
    events = load_pbp(pbp_file)
    assert [e.eventnum for e in events] == [392, 394, 393, 20, 30]


def test_shot_fields(pbp_file: Path) -> None:
    shot = load_pbp(pbp_file)[0]
    assert shot.is_shot and shot.msg_type == 2
    assert shot.period == 3 and shot.clock_s == 31.0
    assert shot.player1_id == 203115 and shot.player1_team_id == 1610612743
    assert shot.description == "MISS Barton 26' 3PT Jump Shot"
    assert shot.player2_team_id is None


def test_team_event_moves_team_id_out_of_player_id(pbp_file: Path) -> None:
    team_rebound = load_pbp(pbp_file)[3]
    assert team_rebound.player1_id is None
    assert team_rebound.player1_team_id == 1610612743


def test_foul_has_both_teams(pbp_file: Path) -> None:
    foul = load_pbp(pbp_file)[4]
    assert foul.player1_team_id == 1610612744 and foul.player2_team_id == 1610612743
