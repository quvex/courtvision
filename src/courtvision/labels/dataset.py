"""Load the possessions to label (PBP segmentation of the configured games), with a disk cache.

Segmenting 4 games takes about 20 s, mostly JSON parsing, so the result is pickled under
``cache_dir``. The cache key covers the segmentation config and the size and mtime of every
input file, so changing any of them rebuilds it.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from courtvision.data.pbp import load_pbp
from courtvision.data.segment_pbp import PbpSegmentConfig, segment_possessions
from courtvision.data.sportvu import load_game
from courtvision.labels.session import SessionConfig
from courtvision.labels.store import possession_key
from courtvision.schema import Possession

CACHE_VERSION = 2  # bump when the cached format or the segmentation code changes


@dataclass(frozen=True)
class PossessionInfo:
    possession: Possession
    names: dict[int, str]  # player id -> "First Last"
    teams: dict[int, str]  # team id -> abbreviation

    @property
    def key(self) -> str:
        return possession_key(self.possession.game_id, self.possession.possession_id)


@dataclass(frozen=True)
class LabelConfig:
    games: list[Path]
    pbp_dir: Path
    pbp: PbpSegmentConfig = field(default_factory=PbpSegmentConfig)
    session: SessionConfig = field(default_factory=SessionConfig)
    labels_path: Path = Path("data/labels/labels.csv")
    order_path: Path = Path("data/labels/order.json")
    rule_labels_path: Path = Path("data/labels/rule_labels.csv")
    show_rule_after_label: bool = True
    cache_dir: Path = Path("data/interim/possessions")

    @classmethod
    def from_yaml(cls, path: Path) -> LabelConfig:
        raw: dict[str, Any] = yaml.safe_load(Path(path).read_text())
        pbp_raw = dict(raw.get("pbp") or {})
        return cls(
            games=[Path(g) for g in raw["games"]],
            pbp_dir=Path(pbp_raw.pop("dir", "data/raw/pbp")),
            pbp=PbpSegmentConfig(**pbp_raw),
            session=SessionConfig(**(raw.get("session") or {})),
            labels_path=Path(raw.get("labels_path", "data/labels/labels.csv")),
            order_path=Path(raw.get("order_path", "data/labels/order.json")),
            cache_dir=Path(raw.get("cache_dir", "data/interim/possessions")),
            rule_labels_path=Path(raw.get("rule_labels_path", "data/labels/rule_labels.csv")),
            show_rule_after_label=bool(raw.get("show_rule_after_label", True)),
        )


def _file_stamp(path: Path) -> list[Any]:
    st = path.stat()
    return [str(path), st.st_size, st.st_mtime_ns]


def cache_key(game_path: Path, pbp_path: Path, cfg: PbpSegmentConfig) -> str:
    payload = {
        "version": CACHE_VERSION,
        "cfg": asdict(cfg),
        "files": [_file_stamp(game_path), _file_stamp(pbp_path)],
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def load_game_possessions(
    game_path: Path, pbp_dir: Path, cfg: PbpSegmentConfig, cache_dir: Path | None
) -> list[PossessionInfo]:
    game_id = game_path.stem
    pbp_path = pbp_dir / f"{game_id}.csv"
    cached = (
        cache_dir / f"{game_id}-{cache_key(game_path, pbp_path, cfg)}.pkl" if cache_dir else None
    )
    if cached is not None and cached.exists():
        with cached.open("rb") as fh:
            infos: list[PossessionInfo] = pickle.load(fh)  # our own cache file, not untrusted
        return infos
    game = load_game(game_path)
    result = segment_possessions(game, load_pbp(pbp_path), cfg)
    infos = [PossessionInfo(p, dict(game.players), dict(game.teams)) for p in result.possessions]
    if cached is not None:
        cached.parent.mkdir(parents=True, exist_ok=True)
        tmp = cached.with_suffix(".tmp")
        with tmp.open("wb") as fh:
            pickle.dump(infos, fh)
        tmp.replace(cached)
    return infos


def load_possessions(cfg: LabelConfig) -> dict[str, PossessionInfo]:
    """All possessions of the configured games, keyed by ``<game_id>_<eventnum>``."""
    out: dict[str, PossessionInfo] = {}
    for path in cfg.games:
        for info in load_game_possessions(path, cfg.pbp_dir, cfg.pbp, cfg.cache_dir):
            out[info.key] = info
    return out
