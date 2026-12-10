import pytest

from courtvision import __version__
from courtvision.cli import main


def test_version_prints(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["version"]) == 0
    assert capsys.readouterr().out.strip() == __version__
