"""End-to-end pipeline tests on a synthetic temp project."""
import json

import numpy as np
import pandas as pd
import pytest

from etl.extract.extract_data import load_model_bundle
from pipelines import score_pipeline, train_pipeline


@pytest.mark.parametrize("group", ["group_a", "group_b"])
def test_train_then_score(project, tmp_path, group):
    bundle = train_pipeline.run(project, group)
    assert 0 < bundle["threshold"] < 1 and bundle["test_metrics"]["roc_auc"] > 0.5
    assert json.loads((tmp_path / "models" / group / "latest.json").read_text())["bundle"].endswith(".joblib")

    summary = score_pipeline.run(project, group)
    out = pd.read_csv(summary["output"])
    assert len(out) == summary["n_rows"] == 230
    assert {"probability", "predicted_label", "rank", "record_id"} <= set(out.columns)
    assert sorted(out["rank"]) == list(range(1, 231))
    assert (out.sort_values("rank")["probability"].diff().dropna() >= 0).all()
    assert ((out["probability"] >= bundle["threshold"]).astype(int) == out["predicted_label"]).all()


def test_catboost_train_save_reload_score(project, tmp_path):
    """Default production-style settings: CatBoost defaults, no tuning, data imputed upstream."""
    pytest.importorskip("catboost")
    from catboost import CatBoostClassifier

    project["training"].update(model="catboost", n_trials=0, impute="none")
    bundle = train_pipeline.run(project, "group_a")
    assert bundle["model_name"] == "catboost" and bundle["params"] == {}
    assert isinstance(bundle["model"].estimator_, CatBoostClassifier)

    reloaded = load_model_bundle(project, "group_a")
    X = pd.read_csv(tmp_path / "data/processed/training_table.csv")[bundle["input_columns"]]
    np.testing.assert_allclose(reloaded["model"].predict_proba(X), bundle["model"].predict_proba(X))
    assert len(pd.read_csv(score_pipeline.run(project, "group_a")["output"])) == 230


def test_tuning_applies_prefixed_params(project):
    """Optuna's prefixed names (cb_*, rf_*) must reach the estimator."""
    pytest.importorskip("optuna")
    project["training"].update(model="rf", n_trials=2, cv_repeats=0)
    bundle = train_pipeline.run(project, "group_b", save=False)
    assert bundle["params"] and not any(k.startswith("rf_") for k in bundle["params"])
    fitted = bundle["model"].estimator_.get_params()
    assert all(fitted[k] == v for k, v in bundle["params"].items())


def test_bundle_records_cv_calibration_and_data_hash(project):
    project["training"]["calibration"] = "sigmoid"
    b = train_pipeline.run(project, "group_a", save=False)
    assert b["repeated_cv"]["n_folds"] == 3 and 0 <= b["repeated_cv"]["roc_auc"]["mean"] <= 1
    assert b["calibration"] == "sigmoid" and 0 < b["threshold"] < 1
    assert len(b["training_table_sha256"]) == 64


def test_scores_do_not_depend_on_chunk_size(project, tmp_path):
    train_pipeline.run(project, "group_a")
    a = pd.read_csv(score_pipeline.run(project, "group_a", output_path=tmp_path / "a.csv")["output"])
    project["scoring"]["chunksize"] = 17
    b = pd.read_csv(score_pipeline.run(project, "group_a", output_path=tmp_path / "b.csv")["output"])
    np.testing.assert_allclose(a["probability"], b["probability"])


def test_build_training_data_imputes_once(project, tmp_path):
    from pipelines import build_training_data

    out = build_training_data.run(project)
    imputed = pd.read_csv(out["path"])
    assert not imputed[project["data"]["input_vars"]].isna().any().any()
    assert pd.read_csv(out["unimputed_path"])[["num_2", "num_4"]].isna().any().any()
    assert list((tmp_path / "reports/data_quality").glob("imputation_report_*.json"))


def test_build_training_data_derives_target(project, tmp_path):
    from pipelines import build_training_data

    cleaned = pd.read_csv(tmp_path / "data/processed/cleaned_table.csv")
    cleaned["status"] = np.where(cleaned.pop("target") == 1, "bad", "good")
    cleaned.to_csv(tmp_path / "data/processed/cleaned_table.csv", index=False)
    project["data"].update(target_source_col="status", target_positive_values=["bad"])
    out = build_training_data.run(project, impute=False)
    assert set(pd.read_csv(out["path"])["target"]) == {0, 1}


def test_example_data_then_full_run(cfg, tmp_path):
    from pipelines import make_example_data, run_pipeline

    make_example_data.run(cfg, n_rows=300, n_scoring=120)
    with pytest.raises(FileExistsError):
        make_example_data.run(cfg, n_rows=300, n_scoring=120)
    res = run_pipeline.run(cfg, steps=("build", "train", "score"))
    assert set(res) == {"group_a", "group_b"}
    assert all(r["score"]["n_rows"] == 120 for r in res.values())


def test_evaluate_pipeline_paired_comparison(project, tmp_path):
    from pipelines import evaluate_pipeline

    out = evaluate_pipeline.run(project, "group_b", models=["rf"], imputes=["median", "iterative"],
                                n_splits=3, n_repeats=1)
    assert len(out) == 2 and pd.notna(out.loc[1, "roc_auc_delta_vs_ref"])
    assert list((tmp_path / "reports/tables").glob("cv_comparison_group_b_*.csv"))


def test_feature_selection_pipeline_end_to_end(project, tmp_path):
    from pipelines import feature_selection_pipeline as fsp

    res = fsp.run(project, "group_a", k_grid=(3, 6, None), method="impurity", n_splits=3, n_repeats=1,
                  compare_repeats=1)
    assert res["selected"] and set(res["selected"]) <= set(res["candidates"])
    assert {"t_ratio", "t_interaction", "t_flag"} <= set(res["candidates"])
    assert set(res["comparison"]) == {"current", "all_candidates", "selected", "stable"}
    assert list((tmp_path / "reports/feature_selection").glob("group_a_selection_*.json"))
    # the snippet must produce a trainable config
    cfg = fsp.variant_config(project, "group_a", res["selected"])
    assert train_pipeline.run(cfg, "group_a", save=False)["features"]


def test_model_selection_pipeline_untuned(project, tmp_path):
    from pipelines import model_selection_pipeline as msp

    out = msp.run(project, "group_a", models=["rf", "nb"], n_trials=0, n_splits=3, n_repeats=1)
    t = out["table"]
    assert list(t["variant"]) == ["rf|default", "nb|default"]
    assert pd.notna(t.loc[1, "roc_auc_delta_vs_ref"])
    assert out["recommended"]["variant"] in set(t["variant"])
    assert list((tmp_path / "reports/model_selection").glob("group_a_model_selection_*.json"))


def test_pooling_pipeline_paired_within_group(project, tmp_path):
    from pipelines import pooling_pipeline as pp

    out = pp.run(project, model_name="rf", n_splits=3, n_repeats=1)
    s, folds = out["summary"], out["folds"]
    assert set(s["variant"]) == {"separate|own", "separate|union", "pooled|union+group", "pooled|union"}
    assert set(s["group"]) == {"group_a", "group_b"}
    assert folds.groupby(["group", "variant"], observed=True).size().eq(3).all()
    assert s.loc[s["variant"] != "separate|own", "roc_auc_delta_vs_separate"].notna().all()
    lo, hi = out["transfer"]["pooled|union"]["group_a"]["roc_auc_ci95"]
    assert 0 <= lo <= hi <= 1
    assert list((tmp_path / "reports/pooling").glob("pooling_summary_*.csv"))


def test_pooled_model_save_and_score(project):
    from pipelines import pooling_pipeline as pp

    pp.run(project, model_name="rf", n_splits=3, n_repeats=1, save_pooled="pooled|union+group")
    bundle = load_model_bundle(project, "pooled")
    assert bundle["variant"] == "pooled|union+group"
    assert set(bundle["thresholds_by_group"]) == {"group_a", "group_b"}

    summary = score_pipeline.run(project, "group_b", use_pooled=True)
    pred = pd.read_csv(summary["output"])
    assert "_pooled_" in summary["output"] and len(pred) == 230
    assert summary["threshold"] == bundle["thresholds_by_group"]["group_b"]
    assert ((pred["probability"] >= summary["threshold"]).astype(int) == pred["predicted_label"]).all()
