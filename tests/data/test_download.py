from pathlib import Path

import pytest

from courtvision.data.download import download_game, game_url, is_safe_member, pbp_url


def test_game_url() -> None:
    url = game_url("01.01.2016.CHA.at.TOR")
    assert url.endswith("/data/2016.NBA.Raw.SportVU.Game.Logs/01.01.2016.CHA.at.TOR.7z")
    assert game_url("01.01.2016.CHA.at.TOR.7z") == url


@pytest.mark.parametrize("bad", ["", "../etc", "CHA.at.TOR", "01.01.2016.cha.at.tor"])
def test_game_url_rejects_bad_names(bad: str) -> None:
    with pytest.raises(ValueError):
        game_url(bad)


@pytest.mark.parametrize(
    ("name", "ok"),
    [
        ("0021500492.json", True),
        ("sub/0021500492.json", True),
        ("/etc/passwd", False),
        ("../x.json", False),
        ("a/../../x.json", False),
        ("..\\x.json", False),
        ("C:/x.json", False),
        ("", False),
    ],
)
def test_is_safe_member(name: str, ok: bool) -> None:
    assert is_safe_member(name) is ok


def test_pbp_url() -> None:
    assert pbp_url("0021500504").endswith("/data/events/0021500504.csv")


@pytest.mark.parametrize("bad", ["", "21500504", "../0021500504", "002150050a"])
def test_pbp_url_rejects_bad_ids(bad: str) -> None:
    with pytest.raises(ValueError):
        pbp_url(bad)


def test_empty_archive_is_removed_with_clear_error(tmp_path: Path) -> None:
    py7zr = pytest.importorskip("py7zr")
    archive = tmp_path / "01.14.2016.CLE.at.SAS.7z"
    with py7zr.SevenZipFile(archive, mode="w"):
        pass  # the mirror has a few 32-byte archives like this
    with pytest.raises(ValueError, match="empty in the mirror"):
        download_game("01.14.2016.CLE.at.SAS", tmp_path)  # archive exists, so no download
    assert not archive.exists()
