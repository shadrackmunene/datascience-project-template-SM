"""Pipeline 5: data-driven feature selection for one group (does not trust any prior list).

Candidate pool = ``data.input_vars`` (minus ``features.candidate_exclude``, the group column,
id and target) + every registered engineered feature whose source columns are available.

Steps: univariate screen (descriptive) -> nested repeated-CV selection curve (pruning + ranking
inside each outer fold) -> k by the one-SE rule -> final ranking on all rows -> stability set ->
paired repeated-CV comparison of [current config | all candidates | selected | stable] through
the production ``TabularModel``.

Outputs in reports/feature_selection/: <group>_screen_<ts>.csv, <group>_curve_<ts>.csv,
<group>_selection_<ts>.json (selected list, frequencies, comparison, config snippet to paste
into the group's block).

    python -m pipelines.feature_selection_pipeline --group group_a
    python -m pipelines.feature_selection_pipeline --group group_b --method impurity --repeats 2
"""
from __future__ import annotations

import argparse
import copy

import numpy as np
import pandas as pd

from etl.load.load_data import timestamp, write_json, write_table
from etl.transform.transform_data import model_input_columns
from pipelines.common import load_group_frame, make_preprocessor, pipeline_logger
from src.data.feature_engineering import REGISTRY, add_engineered_features, engineering_sources, is_engineered
from src.models.assessment import format_summary, repeated_cv, summarise_cv
from src.models.feature_selection import (
    choose_k,
    default_estimator,
    final_ranking,
    nested_selection,
    selection_frequency,
    summarise_curve,
    univariate_screen,
)
from src.models.tabular_model import TabularModel
from src.utils.config import get_group_config, load_config, resolve_path


def candidate_pool(cfg: dict, frame: pd.DataFrame) -> list[str]:
    d = cfg["data"]
    excl = set(cfg["features"].get("candidate_exclude", [])) | {d["target"], d["id_col"], d.get("group_col")}
    raw = [c for c in d["input_vars"] if c not in excl and c in frame.columns]
    engineered = [n for n, (src, _) in REGISTRY.items() if set(src) <= set(frame.columns)]
    return list(dict.fromkeys(raw + engineered))


def build_matrix(cfg: dict, frame: pd.DataFrame, pool: list[str]) -> pd.DataFrame:
    eng = [c for c in pool if is_engineered(c)]
    raw = [c for c in pool if not is_engineered(c)]
    cols = list(dict.fromkeys(raw + engineering_sources(eng)))
    X = add_engineered_features(frame[cols], eng, cfg["features"].get("engineering_params"))[pool]
    X = X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return X.fillna(X.median())  # residual NaN only (e.g. ratio with a zero denominator)


def variant_config(cfg: dict, group: str, features: list[str] | None) -> dict:
    """Config copy whose group block uses ``features`` (None = keep the configured set)."""
    cfg = copy.deepcopy(cfg)
    if features is not None:
        block = cfg["groups"][group]
        block["base_features"] = [f for f in features if not is_engineered(f)]
        block["engineered"] = [f for f in features if is_engineered(f)]
        block["quantile_columns"] = []
    return cfg


def compare_sets(cfg, group, frame, sets: dict, n_splits, n_repeats, log) -> dict:
    y = frame[cfg["data"]["target"]].astype(int).reset_index(drop=True)
    seed = cfg["project"]["random_state"]
    out, ref = {}, None
    for name, feats in sets.items():
        vcfg = variant_config(cfg, group, feats)
        gcfg = get_group_config(vcfg, group)
        inputs = model_input_columns(vcfg, gcfg)
        model = TabularModel(make_preprocessor(vcfg, gcfg, inputs), default_estimator(seed), random_state=seed)
        folds = repeated_cv(model, frame[inputs].reset_index(drop=True), y, n_splits, n_repeats,
                            cfg["training"]["threshold_metric"], random_state=seed)
        s = summarise_cv(folds)
        entry = {"n_features": len(gcfg["features"]), "features": gcfg["features"], "summary": s}
        if ref is None:
            ref = folds
        else:
            d = folds["roc_auc"].to_numpy() - ref["roc_auc"].to_numpy()
            entry["roc_auc_delta_vs_current"] = float(d.mean())
            entry["roc_auc_win_rate_vs_current"] = float((d > 0).mean())
        out[name] = entry
        log.info("  %-15s (%2d features) %s", name, entry["n_features"], format_summary(s))
    return out


def run(cfg: dict, group: str, k_grid=(3, 5, 8, 10, 12, 15, 20, None), method="permutation", corr_threshold=0.9,
        n_splits=5, n_repeats=3, compare_repeats=5, stability_threshold=0.5) -> dict:
    log = pipeline_logger(cfg)
    gcfg = get_group_config(cfg, group)
    seed = cfg["project"]["random_state"]
    frame = load_group_frame(cfg, gcfg)
    pool = candidate_pool(cfg, frame)
    X, y = build_matrix(cfg, frame, pool), frame[cfg["data"]["target"]].astype(int)
    out_dir = resolve_path(cfg, cfg["paths"]["reports"]) / "feature_selection"
    ts = timestamp()
    log.info("=== Feature selection %s | %d rows | %d candidates | method=%s ===", group, len(X), len(pool), method)

    screen = univariate_screen(X, y, corr_threshold, seed)
    write_table(screen.reset_index(names="feature"), out_dir / f"{group}_screen_{ts}.csv")
    log.info("Top univariate AUC: %s", screen["auc"].head(8).round(3).to_dict())

    log.info("Nested selection (%dx%d outer folds)...", n_repeats, n_splits)
    curve, picks = nested_selection(X, y, k_grid, None, method, corr_threshold, n_splits, n_repeats, seed, log)
    write_table(curve, out_dir / f"{group}_curve_{ts}.csv")
    summary = summarise_curve(curve)
    log.info("Honest AUC by k:\n%s", summary[["n_features", "roc_auc", "roc_auc_se", "pr_auc", "brier"]].round(4))
    k_star = choose_k(curve)
    freq = selection_frequency(picks, k_star)

    ranking = final_ranking(X, y, None, method, corr_threshold, seed)
    n_sel = len(ranking) if k_star == "all" else min(int(k_star), len(ranking))
    selected = list(ranking.index[:n_sel])
    log.info("k* = %s (one-SE rule) -> full-data top-k: %s", k_star, selected)
    # Stability selection: features chosen in >= stability_threshold of outer folds at k*.
    # More robust than one full-data ranking, which can flip near-tied or correlated features.
    stable = [f for f, fr in freq.items() if fr >= stability_threshold]
    recommended, rec_name = (stable, "stable") if len(stable) >= 3 else (selected, "selected")
    log.info("Stable set (>= %.0f%% of folds): %s", 100 * stability_threshold, stable)

    comparison = compare_sets(cfg, group, frame,
                              {"current": None, "all_candidates": pool, "selected": selected,
                               "stable": stable or selected},
                              n_splits, compare_repeats, log)
    result = {
        "group": group, "method": method, "corr_threshold": corr_threshold, "n_rows": int(len(X)),
        "candidates": pool, "k_star": k_star,
        "honest_estimate_at_k_star": summary.loc[k_star].round(4).to_dict(),
        "curve_summary": summary.round(4).reset_index().to_dict(orient="records"),
        "selected": selected,
        "stable": stable,
        "stability_threshold": stability_threshold,
        "recommended": rec_name,
        "final_ranking": ranking.round(5).to_dict(),
        "selection_frequency_at_k_star": freq.round(3).to_dict(),
        "comparison": comparison,
        "note": "comparison['selected'/'stable'] are optimistic (chosen on the same rows); "
                "quote honest_estimate_at_k_star as the expected performance of the procedure.",
        "config_snippet": {"base_features": [f for f in recommended if not is_engineered(f)],
                           "engineered": [f for f in recommended if is_engineered(f)], "quantile_columns": []},
    }
    path = write_json(result, out_dir / f"{group}_selection_{ts}.json")
    log.info("Selection report -> %s", path)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", required=True)
    p.add_argument("--method", default="permutation", choices=["permutation", "impurity"])
    p.add_argument("--corr-threshold", type=float, default=0.9)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=3, help="Outer repeats for the selection curve")
    p.add_argument("--compare-repeats", type=int, default=5)
    p.add_argument("--stability-threshold", type=float, default=0.5,
                   help="Min share of outer folds selecting a feature")
    p.add_argument("--config", default=None)
    a = p.parse_args(argv)
    run(load_config(a.config), a.group, method=a.method, corr_threshold=a.corr_threshold, n_splits=a.folds,
        n_repeats=a.repeats, compare_repeats=a.compare_repeats, stability_threshold=a.stability_threshold)


if __name__ == "__main__":
    main()
