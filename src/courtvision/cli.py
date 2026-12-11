"""Command-line entry points: ``courtvision <command>``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from courtvision import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="courtvision", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("version", help="print the package version")

    dl = sub.add_parser("download-sportvu", help="download + extract one SportVU game log")
    dl.add_argument("--game", required=True, action="append", help="e.g. 01.01.2016.CHA.at.TOR")
    dl.add_argument("--out", type=Path, default=Path("data/raw/sportvu"))

    dp = sub.add_parser("download-pbp", help="download one game's play-by-play CSV")
    dp.add_argument("--game-id", required=True, action="append", help="e.g. 0021500504")
    dp.add_argument("--out", type=Path, default=Path("data/raw/pbp"))

    lb = sub.add_parser("label", help="M2: open the labelling window")
    lb.add_argument("--config", type=Path, default=Path("configs/m2_labels.yaml"))

    rl = sub.add_parser("rule-label", help="M2: run the rule-based labeller (Baseline 0)")
    rl.add_argument("--config", type=Path, default=Path("configs/m2_labels.yaml"))

    ls = sub.add_parser("label-stats", help="M2: label counts, note tags and self-consistency")
    ls.add_argument("--config", type=Path, default=Path("configs/m2_labels.yaml"))

    dr = sub.add_parser("data-report", help="table of kept / dropped play-by-play candidates")
    dr.add_argument("--config", type=Path, default=Path("configs/m1_plots.yaml"))
    dr.add_argument("--out", type=Path, default=Path("docs/data_report.md"))

    pp = sub.add_parser("plot-possessions", help="M1: segment games and plot random possessions")
    pp.add_argument("--config", type=Path, default=Path("configs/m1_plots.yaml"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "version":
        print(__version__)
        return 0
    if args.command == "download-sportvu":
        from courtvision.data.download import download_game

        for game in args.game:
            print(download_game(game, args.out))
        return 0
    if args.command == "download-pbp":
        from courtvision.data.download import download_pbp

        for game_id in args.game_id:
            print(download_pbp(game_id, args.out))
        return 0
    if args.command == "label":
        from courtvision.labels.app import launch

        return launch(args.config)
    if args.command == "rule-label":
        from collections import Counter

        from courtvision.labels.dataset import LabelConfig, load_possessions
        from courtvision.labels.rule_labels import compute_rule_labels, write_rule_labels
        from courtvision.labels.taxonomy import DISPLAY, LABELS

        lcfg = LabelConfig.from_yaml(args.config)
        results = compute_rule_labels(load_possessions(lcfg))
        write_rule_labels(lcfg.rule_labels_path, results)
        counts = Counter(r.label for r in results.values())
        for label in LABELS:
            k = counts[label]
            print(f"  {DISPLAY[label]:16s} {k:4d}  {100 * k / max(len(results), 1):5.1f}%")
        print(f"{len(results)} possessions -> {lcfg.rule_labels_path}")
        return 0
    if args.command == "label-stats":
        from courtvision.labels.dataset import LabelConfig
        from courtvision.labels.rule_labels import read_rule_labels
        from courtvision.labels.stats import summarize
        from courtvision.labels.store import LabelStore

        lcfg = LabelConfig.from_yaml(args.config)
        rules = {k: r.label for k, r in read_rule_labels(lcfg.rule_labels_path).items()}
        print(summarize(LabelStore(lcfg.labels_path).rows, rules or None))
        return 0
    if args.command == "data-report":
        from courtvision.data.report import write_report
        from courtvision.viz.possession_plots import PlotConfig

        cfg = PlotConfig.from_yaml(args.config)
        if cfg.pbp_dir is None:
            parser_error = f"{args.config} has no `pbp:` block; the report needs play-by-play"
            raise SystemExit(parser_error)
        print(write_report(cfg.games, cfg.pbp_dir, cfg.pbp, args.out))
        return 0
    if args.command == "plot-possessions":
        from courtvision.viz.possession_plots import run

        print(run(args.config))
        return 0
    return 1  # pragma: no cover - argparse enforces a known command


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
