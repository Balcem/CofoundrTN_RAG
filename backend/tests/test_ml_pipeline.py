"""Unit tests of the ML components of the MLOps pipeline: data validation, features, split, model, registry."""
import json

import joblib
import numpy as np
import pandas as pd

from cofoundr.pipeline import featurize, split, validate
from cofoundr.pipeline.common import WORKDIR, model_dir, params
from cofoundr.pipeline.ingest import RAW_COLUMNS


def _raw():
    return pd.read_csv(WORKDIR / params()["data"]["raw_path"])


def test_ingest_schema(pipeline_artifacts):
    raw = _raw()
    assert set(RAW_COLUMNS) <= set(raw.columns)
    assert len(raw) >= params()["validation"]["min_rows"]


def test_validation_passes_on_clean_data(pipeline_artifacts):
    assert json.loads((WORKDIR / "reports/data_validation.json").read_text())["passed"]


def test_validation_blocks_bad_data(pipeline_artifacts):
    bad = _raw().copy()
    bad.loc[:20, "discount_ratio"] = 5.0           # out of range
    bad.loc[:50, "tenure_days"] = np.nan          # missing values
    bad = bad.drop(columns=["auto_renew"])        # schema change
    r = validate.check(bad, params()["validation"])
    failed = {c["check"] for c in r["checks"] if not c["passed"]}
    assert not r["passed"] and "schema" in failed


def test_features_are_scale_free(pipeline_artifacts):
    df = featurize.build(_raw(), clip=3.0)
    for f in ("price_pct", "activity_pct", "discount_ratio"):
        assert df[f].between(0, 1).all(), f
    assert df.activity_trend.between(0, 3).all()
    assert set(df.auto_renew.unique()) <= {0, 1}


def test_featurize_is_deterministic(pipeline_artifacts):
    a, b = featurize.build(_raw()), featurize.build(_raw())
    pd.testing.assert_frame_equal(a, b)


def test_temporal_split_has_no_leakage(pipeline_artifacts):
    df = pd.read_csv(WORKDIR / params()["features"]["output"])
    tr, te = split.split(df, {**params()["split"], "strategy": "temporal"})
    assert tr.ref_month.astype(str).max() < te.ref_month.astype(str).min()
    assert len(tr) + len(te) == len(df)


def test_cross_validation_and_threshold(pipeline_artifacts):
    m = json.loads((WORKDIR / "reports/train_metrics.json").read_text())["models"]
    for name in ("logistic_regression", "xgboost"):
        assert m[name]["n_folds"] >= 3
        assert 0.5 < m[name]["cv_roc_auc_mean"] <= 1
        assert 0.1 <= m[name]["threshold"] <= 0.9


def test_model_beats_random_and_gate(pipeline_artifacts):
    metrics = json.loads((WORKDIR / "reports/metrics.json").read_text())
    gate = json.loads((WORKDIR / "reports/gate.json").read_text())
    assert metrics["roc_auc"] > 0.6
    assert gate["passed"]
    model = joblib.load(model_dir() / "model.joblib")
    test = pd.read_csv(WORKDIR / "data/processed/test.csv")
    p = model.predict_proba(test[params()["features"]["list"]].head(10))[:, 1]
    assert p.shape == (10,) and ((p >= 0) & (p <= 1)).all()


def test_registry_staging_production_rollback(pipeline_artifacts):
    from cofoundr.pipeline import evaluate, registry, train

    first = registry.version_for_alias("production").version
    train.run()
    evaluate.run()
    assert registry.version_for_alias("staging").version != first
    r = registry.promote(force=True)
    assert r["promoted"] and registry.version_for_alias("previous-production").version == first
    back = registry.rollback()
    assert back["rolled_back"] and registry.version_for_alias("production").version == first
    assert (WORKDIR / "models/production/model.joblib").exists()
