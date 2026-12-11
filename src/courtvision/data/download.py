"""Download and extract single SportVU game logs from the public GitHub mirror.

The 2015-16 SportVU logs are mirrored at
https://github.com/linouk23/NBA-Player-Movements under ``data/2016.NBA.Raw.SportVU.Game.Logs/``.
Each game is a ``.7z`` archive holding one JSON file of about 100 MB.

Play-by-play CSVs for the same games come from
https://github.com/sealneaward/nba-movement-data under ``data/events/<game_id>.csv``.
"""

from __future__ import annotations

import re
import shutil
import urllib.request
from pathlib import Path, PurePosixPath

BASE_URL = (
    "https://github.com/linouk23/NBA-Player-Movements/raw/master/"
    "data/2016.NBA.Raw.SportVU.Game.Logs/"
)
PBP_BASE_URL = "https://raw.githubusercontent.com/sealneaward/nba-movement-data/master/data/events/"
GAME_ID_RE = re.compile(r"^\d{10}$")  # e.g. "0021500504"
# e.g. "01.01.2016.CHA.at.TOR"
GAME_NAME_RE = re.compile(r"^\d{2}\.\d{2}\.\d{4}\.[A-Z]{3}\.at\.[A-Z]{3}$")


def game_url(game: str) -> str:
    """Return the download URL for a game name like ``01.01.2016.CHA.at.TOR``."""
    game = game.removesuffix(".7z")
    if not GAME_NAME_RE.match(game):
        raise ValueError(f"game must look like 'MM.DD.YYYY.AAA.at.BBB', got {game!r}")
    return f"{BASE_URL}{game}.7z"


def is_safe_member(name: str) -> bool:
    """Reject archive member names that would escape the extraction directory."""
    p = PurePosixPath(name.replace("\\", "/"))
    return bool(name) and not p.is_absolute() and ".." not in p.parts and ":" not in name


def download_game(game: str, out_dir: Path, *, overwrite: bool = False) -> Path:
    """Download one game archive to ``out_dir`` and extract its JSON. Returns the JSON path."""
    import py7zr  # optional dependency: `uv sync --extra data`

    out_dir.mkdir(parents=True, exist_ok=True)
    url = game_url(game)
    archive = out_dir / url.rsplit("/", 1)[-1]
    if overwrite or not archive.exists():
        tmp = archive.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as fh:
            shutil.copyfileobj(resp, fh)
        tmp.replace(archive)

    with py7zr.SevenZipFile(archive, mode="r") as z:
        names: list[str] = z.getnames()
        unsafe = [n for n in names if not is_safe_member(n)]
        if unsafe:
            raise ValueError(f"refusing to extract unsafe archive members: {unsafe}")
        json_names = [n for n in names if n.endswith(".json")]
        if not names:
            archive.unlink()  # so a retry downloads again instead of reusing the empty file
            raise ValueError(f"{archive.name} is empty in the mirror; pick another game")
        if len(json_names) != 1:
            raise ValueError(f"expected exactly one JSON in {archive.name}, found {json_names}")
        z.extract(path=out_dir, targets=json_names)
    return out_dir / json_names[0]


def pbp_url(game_id: str) -> str:
    """Return the play-by-play CSV URL for a 10-digit NBA game id like ``0021500504``."""
    if not GAME_ID_RE.match(game_id):
        raise ValueError(f"game id must be 10 digits like '0021500504', got {game_id!r}")
    return f"{PBP_BASE_URL}{game_id}.csv"


def download_pbp(game_id: str, out_dir: Path, *, overwrite: bool = False) -> Path:
    """Download one game's play-by-play CSV to ``out_dir/<game_id>.csv``."""
    url = pbp_url(game_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{game_id}.csv"
    if overwrite or not out.exists():
        tmp = out.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as fh:
            shutil.copyfileobj(resp, fh)
        tmp.replace(out)
    return out
