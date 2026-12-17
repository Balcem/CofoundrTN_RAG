# Churn prediction API

Interactive documentation (Swagger UI): **http://localhost:8100/docs** (ReDoc: `/redoc`). The OpenAPI schema is exported in
[`openapi.json`](openapi.json) (`python manage.py export-openapi`).

| Method | Path | Purpose |
|---|---|---|
| POST | `/predict` | churn probability of one customer |
| POST | `/predict/batch` | up to 1000 customers |
| POST | `/feedback` | ground truth (`actual_churn`) for a past `request_id`, used to measure live performance |
| GET | `/model` | version, alias, source (MLflow or file), threshold, features |
| GET | `/health` | liveness |
| GET | `/ready` | readiness: 200 only when a model is loaded (used by deploy and the Docker healthcheck) |
| POST | `/admin/reload` | reload the model of the alias (after a promotion or a model rollback) |
| POST | `/alerts` | Alertmanager webhook (alerts are logged) |
| GET | `/metrics` | Prometheus metrics |

## Example

```bash
curl -X POST http://localhost:8100/predict -H "Content-Type: application/json" -d '{
  "customer_id": 1042,
  "features": {"tenure_days": 420, "price_pct": 0.62, "auto_renew": 0, "n_cancellations": 1,
               "activity_pct": 0.18, "activity_trend": 0.55, "discount_ratio": 0.1}}'
```
```json
{"request_id": "ecff10f8...", "customer_id": 1042, "churn_probability": 0.8591, "churn": true,
 "risk_level": "high", "threshold": 0.325, "model_version": "1", "latency_ms": 8.9}
```

## Input features

| Feature | Range | Meaning |
|---|---|---|
| `tenure_days` | 0-20000 | days since signup |
| `price_pct` | 0-1 | percentile of the monthly price |
| `auto_renew` | 0/1 | auto-renewal enabled |
| `n_cancellations` | 0-100 | past cancellation requests |
| `activity_pct` | 0-1 | percentile of last-month usage |
| `activity_trend` | 0-3 | last-month usage / previous months |
| `discount_ratio` | 0-1 | 1 - paid / list price |

Invalid payloads (missing field, wrong type, out of range) return **422** with the list of errors.

## Logging and metrics

* stdout: one JSON object per line (requests, errors, model loads, alerts)
* `data/monitoring/predictions_<env>.jsonl`: every prediction (features, probability, version), `feedback_<env>.jsonl`: labels
* Prometheus: `http_requests_total`, `http_request_duration_seconds`, `churn_predictions_total`, `churn_prediction_probability`,
  `churn_prediction_errors_total`, `churn_feedback_total`, `churn_model_loaded`, `churn_model_info`, and from the latest monitoring
  report `churn_feature_drift_psi`, `churn_drift_share`, `churn_drift_detected`, `churn_prediction_drift_psi`, `churn_live_metric`,
  `churn_retrain_recommended`, `churn_monitoring_last_run_timestamp`

## Tests

`backend/tests/test_serving.py` (integration, `pytest -m integration`): endpoints, 4 invalid payloads, batch, latency
(median < 100 ms, p95 < 250 ms in-process), metrics, prediction log, reload, drift detection end to end.
Measured here: p50 4.4 ms / p95 5.7 ms (local process), p50 5.3 ms / p95 8.9 ms (Docker container), 0 errors on 300 requests.
