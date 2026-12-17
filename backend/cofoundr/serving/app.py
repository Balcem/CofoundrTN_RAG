"""CofoundrTN churn prediction API (inference service of the MLOps pipeline).

    uvicorn cofoundr.serving.app:app --port 8100      (or: python manage.py serve)

Endpoints: POST /predict, POST /predict/batch, POST /feedback, GET /model, GET /health, GET /ready,
GET /metrics (Prometheus), POST /admin/reload, POST /alerts (Alertmanager webhook).
Interactive documentation: /docs (Swagger UI) and /redoc; schema: /openapi.json.
"""
from __future__ import annotations

import json
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from prometheus_client.core import GaugeMetricFamily
from pydantic import BaseModel, ConfigDict, Field

from cofoundr.config import ROOT, env
from cofoundr.serving.logs import app_logger, append_jsonl, feedback_log_path, log_dir, prediction_log_path
from cofoundr.serving.model_store import ModelStore

ENV = env("APP_ENV", "dev")
log = app_logger()
store = ModelStore()

# ------------------------------------------------------------------ Prometheus
REGISTRY = CollectorRegistry()
REQUESTS = Counter("http_requests_total", "HTTP requests", ["method", "path", "status"], registry=REGISTRY)
LATENCY = Histogram("http_request_duration_seconds", "HTTP request latency", ["path"], registry=REGISTRY,
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
PREDICTIONS = Counter("churn_predictions_total", "Predictions served", ["env", "model_version", "predicted_class"], registry=REGISTRY)
PRED_ERRORS = Counter("churn_prediction_errors_total", "Prediction errors", ["env", "type"], registry=REGISTRY)
PROBA = Histogram("churn_prediction_probability", "Predicted churn probability", ["env"], registry=REGISTRY, buckets=[i / 10 for i in range(1, 11)])
FEEDBACK = Counter("churn_feedback_total", "Ground-truth labels received", ["env", "actual"], registry=REGISTRY)
MODEL_LOADED = Gauge("churn_model_loaded", "1 when a model is loaded", ["env"], registry=REGISTRY)
ALERTS = Counter("alertmanager_notifications_total", "Alerts received from Alertmanager", ["alertname", "status"], registry=REGISTRY)


class MonitoringCollector:
    """Exposes the latest production-monitoring report (drift, live performance) as gauges."""

    def collect(self):
        p = Path(env("MONITORING_REPORT", str(ROOT / "reports" / "monitoring" / f"latest_{ENV}.json")))
        info = GaugeMetricFamily("churn_model_info", "Model currently served", labels=["env", "version", "source"])
        if store.current:
            info.add_metric([ENV, store.current.version, store.current.source], 1)
        yield info
        if not p.exists():
            return
        try:
            r = json.loads(p.read_text())
        except Exception:  # noqa: BLE001
            return
        psi = GaugeMetricFamily("churn_feature_drift_psi", "PSI of each feature: production vs training reference", labels=["env", "feature"])
        for f in r.get("feature_drift", []):
            if f.get("psi") is not None:
                psi.add_metric([ENV, f["feature"]], f["psi"])
        yield psi
        for name, key, doc in [("churn_drift_share", "drift_share", "Share of drifting features"),
                               ("churn_drift_detected", "drift_detected", "1 when data drift is detected"),
                               ("churn_prediction_drift_psi", "prediction_psi", "PSI of the predicted probabilities"),
                               ("churn_retrain_recommended", "retrain_recommended", "1 when monitoring recommends retraining")]:
            g = GaugeMetricFamily(name, doc, labels=["env"])
            if r.get(key) is not None:
                g.add_metric([ENV], float(r[key]))
            yield g
        perf = r.get("performance") or {}
        g = GaugeMetricFamily("churn_live_metric", "Live model quality on labelled feedback", labels=["env", "metric"])
        for k in ("roc_auc", "pr_auc", "f1", "precision", "recall"):
            if perf.get(k) is not None:
                g.add_metric([ENV, k], perf[k])
        yield g
        ts = GaugeMetricFamily("churn_monitoring_last_run_timestamp", "Unix time of the last monitoring run", labels=["env"])
        ts.add_metric([ENV], float(r.get("generated_ts", 0)))
        yield ts


REGISTRY.register(MonitoringCollector())


# --------------------------------------------------------------------- schemas
class ChurnFeatures(BaseModel):
    """Scale-free features of one customer at a renewal decision (see cofoundr.ml.features)."""

    model_config = ConfigDict(json_schema_extra={"example": {"tenure_days": 420, "price_pct": 0.62, "auto_renew": 0, "n_cancellations": 1,
                                                             "activity_pct": 0.18, "activity_trend": 0.55, "discount_ratio": 0.1}})
    tenure_days: Annotated[float, Field(ge=0, le=20000, description="Days since signup")]
    price_pct: Annotated[float, Field(ge=0, le=1, description="Percentile of the monthly price")]
    auto_renew: Annotated[int, Field(ge=0, le=1, description="1 if the subscription renews automatically")]
    n_cancellations: Annotated[int, Field(ge=0, le=100, description="Past cancellation requests")]
    activity_pct: Annotated[float, Field(ge=0, le=1, description="Percentile of last-month usage")]
    activity_trend: Annotated[float, Field(ge=0, le=3, description="Last-month usage / previous months")]
    discount_ratio: Annotated[float, Field(ge=0, le=1, description="1 - paid price / list price")]


class PredictRequest(BaseModel):
    customer_id: str | int | None = Field(None, description="Optional business id, logged with the prediction")
    features: ChurnFeatures


class BatchRequest(BaseModel):
    instances: Annotated[list[PredictRequest], Field(min_length=1, max_length=1000)]


class Prediction(BaseModel):
    request_id: str
    customer_id: str | int | None
    churn_probability: float
    churn: bool
    risk_level: str
    threshold: float
    model_version: str


class PredictResponse(Prediction):
    latency_ms: float


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    model_version: str
    latency_ms: float


class FeedbackRequest(BaseModel):
    request_id: str
    actual_churn: Annotated[int, Field(ge=0, le=1)]


# ------------------------------------------------------------------------- app
@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        m = store.load()
        MODEL_LOADED.labels(ENV).set(1)
        log.info("model loaded", extra={"extra_fields": {"env": ENV, "version": m.version, "source": m.source}})
    except Exception as exc:  # noqa: BLE001  (the service starts; /ready reports 503 until a model is loaded)
        MODEL_LOADED.labels(ENV).set(0)
        log.error("no model loaded", extra={"extra_fields": {"env": ENV, "error": str(exc)}})
    yield


app = FastAPI(
    title="CofoundrTN Churn Prediction API",
    version="1.0.0",
    description="Inference service of the CofoundrTN MLOps pipeline. Serves the churn model registered in MLflow "
                "(alias **staging** or **production** depending on the environment), logs every prediction for "
                "monitoring and exposes Prometheus metrics.",
    lifespan=lifespan,
    openapi_tags=[{"name": "prediction"}, {"name": "monitoring"}, {"name": "operations"}],
)


@app.middleware("http")
async def observe(request: Request, call_next):
    start = time.perf_counter()
    path = request.scope.get("route").path if request.scope.get("route") else request.url.path
    try:
        response = await call_next(request)
    except Exception:
        PRED_ERRORS.labels(ENV, "unhandled").inc()
        log.exception("unhandled error", extra={"extra_fields": {"path": request.url.path}})
        response = JSONResponse({"detail": "internal error"}, status_code=500)
    route = request.scope.get("route")
    path = route.path if route else path
    if path != "/metrics":
        REQUESTS.labels(request.method, path, str(response.status_code)).inc()
        LATENCY.labels(path).observe(time.perf_counter() - start)
    return response


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException):
    if exc.status_code >= 500:
        PRED_ERRORS.labels(ENV, f"http_{exc.status_code}").inc()
    log.warning("http error", extra={"extra_fields": {"path": request.url.path, "status": exc.status_code, "detail": exc.detail}})
    return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)


def _model():
    if store.current is None:
        PRED_ERRORS.labels(ENV, "no_model").inc()
        raise HTTPException(503, f"No model loaded: {store.last_error}")
    return store.current


def _risk(p: float, thr: float) -> str:
    return "high" if p >= max(thr, 0.5) + 0.15 else "medium" if p >= thr else "low"


def _predict(reqs: list[PredictRequest]) -> list[Prediction]:
    m = _model()
    X = pd.DataFrame([r.features.model_dump() for r in reqs])[m.features]
    try:
        proba = np.asarray(m.model.predict_proba(X)[:, 1], dtype=float)
    except Exception as exc:  # noqa: BLE001
        PRED_ERRORS.labels(ENV, "model").inc()
        log.exception("prediction failed")
        raise HTTPException(500, f"prediction failed: {exc}") from exc
    now = datetime.now(UTC).isoformat(timespec="milliseconds")
    out, rows = [], []
    for r, p in zip(reqs, proba):
        pred = Prediction(request_id=uuid.uuid4().hex, customer_id=r.customer_id, churn_probability=round(float(p), 4), churn=bool(p >= m.threshold),
                          risk_level=_risk(float(p), m.threshold), threshold=m.threshold, model_version=m.version)
        out.append(pred)
        rows.append({"ts": now, "env": ENV, "request_id": pred.request_id, "customer_id": r.customer_id, "model_version": m.version,
                     "features": r.features.model_dump(), "churn_probability": pred.churn_probability, "churn": pred.churn})
        PREDICTIONS.labels(ENV, m.version, str(int(pred.churn))).inc()
        PROBA.labels(ENV).observe(float(p))
    try:
        append_jsonl(prediction_log_path(ENV), rows)
    except OSError as exc:  # a logging failure must not fail the prediction, but it is counted and alerted on
        PRED_ERRORS.labels(ENV, "prediction_log").inc()
        log.error("prediction log write failed", extra={"extra_fields": {"error": str(exc)}})
    return out


@app.post("/predict", response_model=PredictResponse, tags=["prediction"], summary="Churn probability of one customer")
def predict(req: PredictRequest) -> PredictResponse:
    t = time.perf_counter()
    p = _predict([req])[0]
    return PredictResponse(**p.model_dump(), latency_ms=round((time.perf_counter() - t) * 1000, 2))


@app.post("/predict/batch", response_model=BatchResponse, tags=["prediction"], summary="Churn probabilities of up to 1000 customers")
def predict_batch(req: BatchRequest) -> BatchResponse:
    t = time.perf_counter()
    preds = _predict(req.instances)
    return BatchResponse(predictions=preds, model_version=preds[0].model_version, latency_ms=round((time.perf_counter() - t) * 1000, 2))


@app.post("/feedback", tags=["monitoring"], summary="Ground truth for a past prediction (used to measure live performance)")
def feedback(req: FeedbackRequest) -> dict:
    append_jsonl(feedback_log_path(ENV), [{"ts": datetime.now(UTC).isoformat(), "request_id": req.request_id, "actual_churn": req.actual_churn}])
    FEEDBACK.labels(ENV, str(req.actual_churn)).inc()
    return {"stored": True}


@app.get("/model", tags=["operations"], summary="Model currently served")
def model_info() -> dict:
    m = _model()
    return {"env": ENV, "name": store.name, "alias": store.alias, "version": m.version, "source": m.source, "threshold": m.threshold,
            "features": m.features, "loaded_at": m.loaded_at, "metrics": m.metrics}


@app.get("/health", tags=["operations"], summary="Liveness")
def health() -> dict:
    return {"status": "ok", "env": ENV, "model_loaded": store.current is not None,
            "model_version": store.current.version if store.current else None}


@app.get("/ready", tags=["operations"], summary="Readiness: 200 only when a model is loaded")
def ready():
    if store.current is None:
        return JSONResponse({"ready": False, "error": store.last_error}, status_code=503)
    return {"ready": True, "model_version": store.current.version}


@app.post("/admin/reload", tags=["operations"], summary="Reload the model from the registry (after a promotion or a rollback)")
def reload_model() -> dict:
    old = store.current.version if store.current else None
    try:
        m = store.load()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(503, f"reload failed, still serving version {old}: {exc}") from exc
    MODEL_LOADED.labels(ENV).set(1)
    log.info("model reloaded", extra={"extra_fields": {"from": old, "to": m.version, "source": m.source}})
    return {"previous_version": old, "version": m.version, "source": m.source}


@app.post("/alerts", tags=["monitoring"], summary="Alertmanager webhook receiver (alerts are logged as JSON)")
async def alerts(request: Request) -> dict:
    body = await request.json()
    rows = []
    for a in body.get("alerts", []):
        name = a.get("labels", {}).get("alertname", "unknown")
        ALERTS.labels(name, a.get("status", "firing")).inc()
        rows.append({"ts": datetime.now(UTC).isoformat(), "alertname": name, "status": a.get("status"), "labels": a.get("labels"),
                     "annotations": a.get("annotations")})
        log.warning("alert received", extra={"extra_fields": rows[-1]})
    append_jsonl(log_dir() / "alerts.jsonl", rows)
    return {"received": len(rows)}


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)
