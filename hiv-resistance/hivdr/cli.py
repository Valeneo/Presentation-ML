"""Command line entry point: python -m hivdr [--config config.yaml]"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import yaml


def _quiet_third_party():
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    for name in ("httpx", "urllib3", "filelock", "huggingface_hub", "transformers"):
        logging.getLogger(name).setLevel(logging.ERROR)
    try:
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
    except Exception:
        pass


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="hivdr", description=__doc__)
    parser.add_argument("--config", default="config.yaml", type=Path)
    parser.add_argument("--check", action="store_true",
                        help="report the environment and the data, then stop")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    _quiet_third_party()

    cfg = yaml.safe_load(args.config.read_text())
    out_dir = Path(cfg["paths"]["results"])
    out_dir.mkdir(parents=True, exist_ok=True)

    from . import data, features, report
    from .pipeline import run

    env = features.device_report()
    logging.info("environment: %s", json.dumps(env))
    (out_dir / "environment.json").write_text(json.dumps(env, indent=2))

    if args.check:
        bundle = data.build(cfg["data"]["gene"], Path(cfg["paths"]["raw"]),
                            cfg["data"]["fold_cutoff"])
        logging.info("isolates=%d  features=%d  drugs=%d",
                     len(bundle["sequences"]), bundle["profile"].shape[1],
                     bundle["labels"].shape[1])
        logging.info("check passed")
        return 0

    results = run(cfg)
    results_path = out_dir / "results.csv"
    results.to_csv(results_path, index=False)

    summary = report.headline(results)
    summary.to_csv(out_dir / "summary.csv", index=False)
    print("\n=== mean over drugs ===")
    print(summary.to_string(index=False))

    model = cfg["report"]["model"]
    if {"random", "grouped"} <= set(results["split"].unique()):
        report.plot_split_gap(results, out_dir / "split_gap.png", model,
                              cfg["report"]["features"])
    if len(results["features"].unique()) > 1:
        report.plot_feature_gap(results, out_dir / "feature_gap.png",
                                cfg["report"]["split"], model)
    print(f"\nwrote {results_path} and figures to {out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
