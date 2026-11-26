"""Pipeline 3: score a (possibly very large) CSV with a saved model.

Streams the input in chunks, derives training columns with the same code as training, applies
the *saved* model (no refitting), thresholds, then ranks all rows globally in a second pass.

    python -m pipelines.score_pipeline --group group_a
    python -m pipelines.score_pipeline --group group_b --input data/external/other.csv
    python -m pipelines.score_pipeline --group group_b --pooled-model
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from etl.extract.extract_data import iter_scoring_input, load_model_bundle
from etl.load.load_data import timestamp, write_json, write_ranked_predictions
from etl.transform.transform_data import prepare_scoring_frame
from pipelines.common import pipeline_logger
from src.utils.config import get_group_config, load_config, resolve_path
from src.validation.data_validation import validate_scoring_frame

POOLED_SCOPE = "pooled"


def run(cfg: dict, group: str, bundle_path=None, input_path=None, output_path=None, use_pooled=False) -> dict:
    """``use_pooled``: score ``group``'s input with the pooled model in ``models/pooled`` (or
    ``bundle_path``), using that model's threshold for ``group``."""
    log = pipeline_logger(cfg)
    gcfg = get_group_config(cfg, group)
    s = cfg["scoring"]
    prob_col, label_col = s.get("probability_col", "probability"), s.get("label_col", "predicted_label")
    bundle = load_model_bundle(cfg, POOLED_SCOPE if use_pooled else group, bundle_path)
    model = bundle["model"]
    by_group = bundle.get("thresholds_by_group") or {}
    if by_group and group not in by_group:
        raise ValueError(f"Model was trained on {list(by_group)}; it has no threshold for '{group}'")
    thr = by_group.get(group, bundle["threshold"])

    src = resolve_path(cfg, input_path or gcfg.get("scoring_input"))
    if src is None:
        raise ValueError(f"No scoring_input configured for '{group}'; pass --input")
    tag = "pooled_" if use_pooled else ""
    final = Path(output_path) if output_path else (
        resolve_path(cfg, cfg["paths"]["predictions"]) / f"predictions_{gcfg['code']}_{tag}{timestamp()}.csv")
    tmp = final.with_name(final.stem + ".partial.csv")
    final.parent.mkdir(parents=True, exist_ok=True)
    log.info("=== Scoring %s | model=%s%s trained %s | threshold=%.3f ===", group, bundle["model_name"],
             f" (pooled: {bundle.get('variant')})" if use_pooled else "", bundle["trained_at"], thr)
    log.info("Input: %s", src)

    # absent dummy inputs just mean "level not present" (-> 0), so only continuous inputs count
    binary = set(getattr(model.preprocessor_, "binary_inputs_", []))
    required = [c for c in bundle["input_columns"] if c not in binary]

    probs, n_rows, validation = [], 0, None
    for i, chunk in enumerate(iter_scoring_input(src, s["chunksize"])):
        frame = prepare_scoring_frame(chunk, cfg)
        if i == 0:
            validation = validate_scoring_frame(frame, required)
        p = model.predict_proba(frame)[:, 1]
        out = chunk[s["keep_columns"]].copy() if s.get("keep_columns") else chunk.copy()
        out[prob_col] = p
        out[label_col] = (p >= thr).astype(int)
        out.to_csv(tmp, mode="w" if i == 0 else "a", header=i == 0, index=False)
        probs.append(p)
        n_rows += len(chunk)
        log.info("  chunk %d: %d rows", i + 1, len(chunk))

    probs = np.concatenate(probs) if probs else np.array([])
    write_ranked_predictions(tmp, final, probs, s.get("rank_ascending", True), s["chunksize"])
    summary = {
        "group": group, "input": str(src), "output": str(final), "n_rows": int(n_rows), "threshold": thr,
        "predicted_positive_share": float((probs >= thr).mean()) if n_rows else None,
        "probability_quantiles": dict(zip(["p10", "p50", "p90"], np.quantile(probs, [0.1, 0.5, 0.9]).round(4).tolist(),
                                          strict=True)) if n_rows else {},
        "absent_inputs": (validation or {}).get("absent_inputs", []),
        "model_bundle": bundle.get("path") or str(bundle_path or "latest"),
        "model_scope": f"pooled ({bundle.get('variant')})" if use_pooled else "group",
        "model_trained_at": bundle["trained_at"],
    }
    write_json(summary, final.with_suffix(".summary.json"))
    log.info("Wrote %s | %d rows | predicted positive share %.1f%%", final, n_rows,
             100 * (summary["predicted_positive_share"] or 0))
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", required=True)
    p.add_argument("--bundle", default=None, help="Model bundle path (default: models/<group>/latest.json)")
    p.add_argument("--input", default=None, help="CSV to score (default: the group's scoring_input)")
    p.add_argument("--output", default=None)
    p.add_argument("--pooled-model", action="store_true",
                   help="Score with the pooled model in models/pooled (per-group threshold)")
    p.add_argument("--config", default=None)
    args = p.parse_args(argv)
    run(load_config(args.config), args.group, args.bundle, args.input, args.output, args.pooled_model)


if __name__ == "__main__":
    main()
