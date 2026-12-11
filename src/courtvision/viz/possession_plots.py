"""M1 experiment: segment SportVU games and save plots of randomly sampled possessions.

Output: ``<out_root>/<YYYY-MM-DD>-<name>/`` with ``config.yaml`` (a copy of the input),
``summary.json`` (segmentation stats) and ``possession_XX.png`` files (gitignored).
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from courtvision.data.pbp import load_pbp
from courtvision.data.segment_pbp import PbpSegmentConfig, segment_possessions
from courtvision.data.sportvu import (
    RawGame,
    SegmentConfig,
    half_of,
    load_game,
    segment_half_court,
    segmentation_summary,
    to_possession,
)
from courtvision.data.transition import transition_metrics
from courtvision.schema import Possession


@dataclass(frozen=True)
class PlotConfig:
    games: list[Path]
    name: str = "m1-plots"
    seed: int = 0
    n_plots: int = 10
    out_root: Path = Path("experiments")
    segment: SegmentConfig = field(default_factory=SegmentConfig)
    # If non-empty, plot exactly these (game_id, possession_id) pairs instead of a random sample.
    explicit: list[tuple[str, int]] = field(default_factory=list)
    # If set, possessions come from play-by-play boundaries (``<pbp_dir>/<game_id>.csv``);
    # otherwise from the geometry segmenter configured by ``segment``.
    pbp_dir: Path | None = None
    pbp: PbpSegmentConfig = field(default_factory=PbpSegmentConfig)

    @classmethod
    def from_yaml(cls, path: Path) -> PlotConfig:
        raw: dict[str, Any] = yaml.safe_load(Path(path).read_text())
        pbp_raw: dict[str, Any] = dict(raw.get("pbp") or {})
        pbp_dir = pbp_raw.pop("dir", None)
        return cls(
            games=[Path(g) for g in raw["games"]],
            name=str(raw.get("name", "m1-plots")),
            seed=int(raw.get("seed", 0)),
            n_plots=int(raw.get("n_plots", 10)),
            out_root=Path(raw.get("out_root", "experiments")),
            segment=SegmentConfig(**raw.get("segment", {})),
            explicit=[(str(e["game"]), int(e["possession_id"])) for e in raw.get("explicit", [])],
            pbp_dir=Path(pbp_dir) if pbp_dir is not None else None,
            pbp=PbpSegmentConfig(**pbp_raw),
        )


def direction_inconsistent(possessions: Sequence[Possession]) -> int:
    """Count possessions whose offense attacks a different basket than the majority of
    that team's possessions in the same half. This is a sanity check of the offense heuristic."""
    votes: dict[tuple[int, int], Counter[str]] = {}
    for p in possessions:
        votes.setdefault((half_of(p.period), p.offense_team_id), Counter())[p.meta["side"]] += 1
    bad = 0
    for p in possessions:
        majority, _ = votes[(half_of(p.period), p.offense_team_id)].most_common(1)[0]
        bad += p.meta["side"] != majority
    return bad


def _game_summary(
    game: RawGame, possessions: Sequence[Possession], stats: dict[str, float]
) -> dict[str, Any]:
    durations = np.array([p.duration_s for p in possessions])
    return {
        "game_id": game.game_id,
        "game_date": game.game_date,
        "teams": {str(k): v for k, v in game.teams.items()},
        "segmentation": stats,
        "n_possessions": len(possessions),
        "duration_s_percentiles_0_25_50_75_100": (
            np.percentile(durations, [0, 25, 50, 75, 100]).round(2).tolist()
            if len(durations)
            else []
        ),
        "offense_by_team": {
            game.teams.get(k, str(k)): v
            for k, v in Counter(p.offense_team_id for p in possessions).items()
        },
        "direction_inconsistent": direction_inconsistent(possessions),
        **({"transition": transition_summary(possessions)} if _has_pbp_meta(possessions) else {}),
    }


def _has_pbp_meta(possessions: Sequence[Possession]) -> bool:
    return bool(possessions) and all("halfcourt_entry_frame" in p.meta for p in possessions)


def transition_summary(possessions: Sequence[Possession]) -> dict[str, Any]:
    """Counts and distributions of the transition metrics (logged only, nothing is filtered)."""
    rows = [transition_metrics(p) for p in possessions]

    def pct(key: str) -> list[float]:
        values = np.array([r[key] for r in rows])
        return [round(float(v), 2) for v in np.nanpercentile(values, [0, 25, 50, 75, 100])]

    return {
        "n_starts_far": int(sum(r["starts_far"] for r in rows)),
        "n_quick": int(sum(r["quick"] for r in rows)),
        "n_shot_clock_reset_inside": int(sum(r["shot_clock_reset_inside"] for r in rows)),
        "n_proposed_transition": int(sum(r["proposed_transition"] for r in rows)),
        "proposed_transition_ids": [
            p.possession_id
            for p, r in zip(possessions, rows, strict=True)
            if r["proposed_transition"]
        ],
        "n_offense_beyond_40ft_at_start_counts": {
            str(k): sum(r["n_offense_beyond_40ft_at_start"] == k for r in rows) for k in range(6)
        },
        "halfcourt_entry_s_percentiles_0_25_50_75_100": pct("halfcourt_entry_s"),
        "halfcourt_s_percentiles_0_25_50_75_100": pct("halfcourt_s"),
        "shot_clock_end_percentiles_0_25_50_75_100": pct("shot_clock_end"),
    }


def _choose(cfg: PlotConfig, possessions: Sequence[Possession]) -> list[int]:
    """Indices to plot: the ``explicit`` list in config order, else a seeded random sample."""
    if cfg.explicit:
        index = {(p.game_id, p.possession_id): i for i, p in enumerate(possessions)}
        missing = [key for key in cfg.explicit if key not in index]
        if missing:
            raise KeyError(f"possessions not found: {missing}")
        return [index[key] for key in cfg.explicit]
    rng = np.random.default_rng(cfg.seed)
    k = min(cfg.n_plots, len(possessions))
    return sorted(rng.choice(len(possessions), size=k, replace=False).tolist())


def run(config_path: Path, *, today: dt.date | None = None) -> Path:
    """Run the M1 plotting experiment and return the output directory.

    The summary records how possessions were segmented (``segmenter``: ``pbp`` or ``geometry``).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from courtvision.viz.court import figure_size, needs_full_court, plot_possession

    cfg = PlotConfig.from_yaml(config_path)
    out = cfg.out_root / f"{(today or dt.date.today()).isoformat()}-{cfg.name}"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, out / "config.yaml")

    all_poss: list[tuple[Possession, dict[int, str]]] = []
    summaries = []
    for path in cfg.games:
        game = load_game(path)
        stats: dict[str, float]
        if cfg.pbp_dir is not None:
            events = load_pbp(cfg.pbp_dir / f"{game.game_id}.csv")
            result = segment_possessions(game, events, cfg.pbp)
            poss, stats = result.possessions, {k: float(v) for k, v in sorted(result.stats.items())}
        else:
            spans = segment_half_court(game, cfg.segment)
            poss = [to_possession(game, s, i, cfg.segment) for i, s in enumerate(spans)]
            stats = segmentation_summary(game, spans)
        summaries.append(_game_summary(game, poss, stats))
        all_poss.extend((p, game.players) for p in poss)

    chosen = _choose(cfg, [p for p, _ in all_poss])
    plotted = []
    for j, idx in enumerate(chosen):
        p, names = all_poss[idx]
        fig, ax = plt.subplots(
            figsize=figure_size(p, width_in=7.0 if not needs_full_court(p) else 10.0)
        )
        plot_possession(p, ax, names=names)
        fig.tight_layout()
        fig.savefig(out / f"possession_{j:02d}.png", dpi=120)
        plt.close(fig)
        plotted.append(
            {
                "file": f"possession_{j:02d}.png",
                "game_id": p.game_id,
                "possession_id": p.possession_id,
                "period": p.period,
                "start_game_clock": p.start_game_clock,
                "end_description": p.meta.get("end_description", ""),
            }
        )

    summary = {
        "config": str(config_path),
        "seed": cfg.seed,
        "segmenter": "pbp" if cfg.pbp_dir is not None else "geometry",
        "n_possessions_total": len(all_poss),
        "games": summaries,
        "plotted": plotted,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return out
