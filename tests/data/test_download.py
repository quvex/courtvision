import pytest

from courtvision.data.download import game_url, is_safe_member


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
