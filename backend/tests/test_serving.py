"""Integration tests of the churn prediction API: endpoints, payload validation, latency, metrics,
prediction logging and production monitoring (drift detection)."""
import statistics
import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.integration

VALID = {"tenure_days": 420, "price_pct": 0.62, "auto_renew": 0, "n_cancellations": 1, "activity_pct": 0.18, "activity_trend": 0.55, "discount_ratio": 0.1}


@pytest.fixture(scope="module")
def client(pipeline_artifacts):
    from cofoundr.serving.app import app

    with TestClient(app) as c:
        yield c


def test_health_ready_model(client):
    assert client.get("/health").json()["model_loaded"]
    assert client.get("/ready").status_code == 200
    m = client.get("/model").json()
    assert m["source"].startswith("mlflow:") and m["features"] and 0 < m["threshold"] < 1


def test_predict(client):
    r = client.post("/predict", json={"customer_id": 7, "features": VALID})
    assert r.status_code == 200
    b = r.json()
    assert 0 <= b["churn_probability"] <= 1 and b["risk_level"] in {"low", "medium", "high"} and b["request_id"]
    assert b["churn"] == (b["churn_probability"] >= b["threshold"])


@pytest.mark.parametrize("payload", [
    {"features": {**VALID, "price_pct": 1.5}},                     # out of range
    {"features": {k: v for k, v in VALID.items() if k != "auto_renew"}},  # missing feature
    {"features": {**VALID, "tenure_days": "long"}},                # wrong type
    {},                                                            # empty body
])
def test_invalid_payloads_are_rejected(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_batch(client):
    r = client.post("/predict/batch", json={"instances": [{"customer_id": i, "features": VALID} for i in range(100)]})
    assert r.status_code == 200 and len(r.json()["predictions"]) == 100
    assert client.post("/predict/batch", json={"instances": []}).status_code == 422


def test_latency(client):
    lat = []
    for _ in range(50):
        t = time.perf_counter()
        client.post("/predict", json={"features": VALID})
        lat.append(time.perf_counter() - t)
    assert statistics.median(lat) < 0.1 and sorted(lat)[int(0.95 * 49)] < 0.25


def test_feedback_metrics_and_logs(client):
    from cofoundr.serving.logs import prediction_log_path

    rid = client.post("/predict", json={"features": VALID}).json()["request_id"]
    assert client.post("/feedback", json={"request_id": rid, "actual_churn": 1}).json()["stored"]
    text = client.get("/metrics").text
    for metric in ("churn_predictions_total", "http_request_duration_seconds_bucket", "churn_feedback_total", "churn_model_info"):
        assert metric in text
    assert rid in prediction_log_path("test").read_text()


def test_reload(client):
    assert client.post("/admin/reload").json()["version"]


def test_monitoring_detects_drift(client):
    from cofoundr.monitoring import production
    from cofoundr.pipeline.common import WORKDIR, params
    from cofoundr.serving.simulate_traffic import shift

    feats = params()["features"]["list"]
    test = pd.read_csv(WORKDIR / "data/processed/test.csv").head(200)
    for _, r in test.iterrows():
        resp = client.post("/predict", json={"features": {f: float(r[f]) if f not in ("auto_renew", "n_cancellations") else int(r[f]) for f in feats}})
        client.post("/feedback", json={"request_id": resp.json()["request_id"], "actual_churn": int(r.is_churn)})
    healthy = production.run("test", last=200)
    assert healthy["n_predictions"] >= 200 and healthy["performance"] is not None
    import numpy as np

    drifted = shift(test, np.random.default_rng(0))
    for _, r in drifted.iterrows():
        client.post("/predict", json={"features": {f: float(r[f]) if f not in ("auto_renew", "n_cancellations") else int(r[f]) for f in feats}})
    report = production.run("test", last=200)
    assert report["drift_detected"] == 1 and report["retrain_recommended"] == 1
    assert "churn_drift_detected" in client.get("/metrics").text
