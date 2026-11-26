"""End-to-end orchestrator: what runs, in which order, for which groups.

    python -m pipelines.run_pipeline                                  # train + score every group
    python -m pipelines.run_pipeline --steps build train score        # rebuild the training table first
    python -m pipelines.run_pipeline --groups group_b --steps train --n-trials 50
"""
from __future__ import annotations

import argparse

from pipelines import build_training_data, score_pipeline, train_pipeline
from pipelines.common import pipeline_logger
from src.utils.config import load_config, modelling_groups

STEPS = ("build", "train", "score")


def run(cfg: dict, groups=None, steps=("train", "score"), model=None, n_trials=None) -> dict:
    log = pipeline_logger(cfg)
    groups = list(groups or modelling_groups(cfg))
    results = {}
    if "build" in steps:
        build_training_data.run(cfg)
    for group in groups:
        results[group] = {}
        if "train" in steps:
            b = train_pipeline.run(cfg, group, model, n_trials)
            results[group]["train"] = {"path": b.get("path"), "test_metrics": b["test_metrics"]}
        if "score" in steps:
            if cfg["groups"][group].get("scoring_input"):
                results[group]["score"] = score_pipeline.run(cfg, group)
            else:
                log.info("No scoring_input for %s; skipping scoring", group)
    log.info("Pipeline finished: %s", {g: list(r) for g, r in results.items()})
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--groups", nargs="+", default=None, help="default: every group with a filter_value")
    p.add_argument("--steps", nargs="+", default=["train", "score"], choices=STEPS)
    p.add_argument("--model", default=None)
    p.add_argument("--n-trials", type=int, default=None)
    p.add_argument("--config", default=None)
    args = p.parse_args(argv)
    run(load_config(args.config), args.groups, args.steps, args.model, args.n_trials)


if __name__ == "__main__":
    main()
