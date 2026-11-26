"""Pipeline 1: cleaned table -> imputed modelling table (impute ONCE, reuse everywhere).

    extract cleaned table -> build target -> keep id + group + input_vars + target
    -> MICE per group (fixed seed) -> write ``data.training_table``

Also writes an un-imputed audit copy (``<name>_unimputed.csv``) and a data-quality report.
Training then runs with ``training.impute: none``, so every model sees identical data, and each
bundle records the training table's SHA-256.

    python -m pipelines.build_training_data
    python -m pipelines.build_training_data --no-impute
"""
from __future__ import annotations

import argparse

from etl.extract.extract_data import read_cleaned_table
from etl.load.load_data import timestamp, write_json, write_table
from etl.transform.transform_data import build_target, impute_by_group
from pipelines.common import pipeline_logger
from src.utils.config import load_config, resolve_path
from src.validation.data_validation import validate_required_columns, validate_target


def run(cfg: dict, impute: bool = True) -> dict:
    log = pipeline_logger(cfg)
    d = cfg["data"]
    gcol = d.get("group_col")
    log.info("Reading cleaned table: %s", d["cleaned_table"])
    df = read_cleaned_table(cfg)

    if d.get("target_source_col"):
        validate_required_columns(df, [d["target_source_col"]], "Cleaned table")
        df = build_target(df, d["target_source_col"], d["target"], d.get("target_positive_values", [1]))
    keep = list(dict.fromkeys([d["id_col"]] + ([gcol] if gcol else []) + list(d["input_vars"]) + [d["target"]]))
    validate_required_columns(df, keep, "Cleaned table")

    n0 = len(df)
    df = df[keep].dropna(subset=[d["target"]] + ([gcol] if gcol else []))
    if len(df) < n0:
        log.warning("Dropped %d rows with missing target/group", n0 - len(df))
    df[d["target"]] = df[d["target"]].astype(int)
    df = df.loc[:, ~df.columns.duplicated()].reset_index(drop=True)

    out = resolve_path(cfg, d["training_table"])
    unimputed = write_table(df, out.with_name(f"{out.stem}_unimputed{out.suffix}"))
    log.info("Wrote un-imputed table %s (%d rows)", unimputed, len(df))
    report = {"target": validate_target(df, d["target"]), "n_rows": int(len(df))}
    if not impute:
        return {"path": unimputed, "unimputed_path": unimputed, "report": report}

    imputed, report["imputation"] = impute_by_group(df, cfg)
    write_table(imputed, out)
    stamp = timestamp("%Y%m%d_%H%M")
    write_json(report, resolve_path(cfg, cfg["paths"]["reports"]) / "data_quality" / f"imputation_report_{stamp}.json")
    log.info("Wrote imputed training table %s. Training reads it with training.impute: none.", out)
    return {"path": out, "unimputed_path": unimputed, "report": report}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="Path to config.yaml (default: config/config.yaml)")
    p.add_argument("--no-impute", action="store_true", help="Only write the un-imputed table")
    args = p.parse_args(argv)
    run(load_config(args.config), impute=not args.no_impute)


if __name__ == "__main__":
    main()
