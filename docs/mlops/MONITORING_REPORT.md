# Model performance and monitoring report

Produced on 2026-12-13 with the synthetic NexaFlow data (seed 42), `params.yaml` as shipped, on the build machine.
Re-run to regenerate: `python manage.py pipeline` (offline metrics, `reports/`), then the monitoring scenario
(`simulate-traffic`, `monitor`) for `reports/monitoring/monitoring_report_prod.md`. NexaFlow numbers illustrate the system;
for reportable results switch `data.source` to `kkbox`.

## 1. Data

| | |
|---|---|
| Renewal decisions | 5,249 (2024-2026), churn rate 8.9% |
| Validation | 7 checks, all passed (schema, size, missing values, ranges, binary label, churn rate, duplicates) |
| Split | temporal: train = renewals up to 2026-06 (4,717 rows), test = 2026-07 onwards, the last 4 months (532 rows, churn 6.4%) |

## 2. Offline model performance

Cross-validation on the training set (`TimeSeriesSplit`, 5 folds):

| Model | CV ROC-AUC | CV PR-AUC | Threshold (OOF, best F1) |
|---|---|---|---|
| Majority class (notebook) | 0.500 | 0.093 | - |
| Logistic regression (baseline) | 0.659 ± 0.034 | 0.163 | 0.60 |
| XGBoost (candidate) | 0.658 ± 0.027 | 0.195 | 0.33 |

Held-out test set (`reports/metrics.json`):

| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall |
|---|---|---|---|---|---|
| Logistic regression | 0.720 | 0.193 | 0.241 | - | - |
| **XGBoost (registered, v1)** | **0.723** | **0.362** | 0.207 | 0.124 | 0.618 |

Confusion matrix at threshold 0.325: TN 350, FP 148, FN 13, TP 21. The threshold favours recall (62% of churners flagged),
which suits a retention campaign where contacting a customer is cheap. Quality gate passed (ROC-AUC 0.723 >= 0.65,
PR-AUC 0.362 >= 0.20, not worse than the baseline) → alias `staging`, then promoted to `production`.
XGBoost nearly doubles the baseline's PR-AUC, the metric that matters with 6% positives.

## 3. Service performance

| | Local process | Docker container |
|---|---|---|
| Requests | 300, 0 errors | 100, 0 errors |
| Latency p50 / p95 | 4.4 ms / 5.7 ms | 5.3 ms / 8.9 ms |

Target p95 < 300 ms (alert `ChurnApiHighLatency`).

## 4. Production monitoring

Reference = test window (532 rows). Two traffic scenarios through the API, with half of the predictions receiving their label:

| Scenario | Predictions | Drifting features | Drift share | Prediction PSI | Live ROC-AUC | Decision |
|---|---|---|---|---|---|---|
| Normal traffic | 300 | none | 0% | 0.014 | 0.701 | healthy |
| Drifted traffic (usage collapse, auto-renew off) | 400 | auto_renew (PSI 1.13), activity_pct (5.61), activity_trend (4.53) | 43% | 1.73 | 0.507 | **retraining recommended** |

In the drift scenario the predicted churn rate jumps from 32% to 87% and live ROC-AUC falls under the 0.65 threshold, so
the monitoring flow triggers `training-pipeline` (continuous training) and Prometheus raises `ChurnDataDrift` and
`ChurnLivePerformanceDrop`. The Evidently HTML report (`reports/monitoring/evidently_prod.html`) shows the same three features.

Retraining after a drifted batch (ingestion flow, 400 new rows): the new candidate (v3) passed the ROC-AUC and PR-AUC thresholds
but did not beat the baseline, so the gate failed and production kept the previous version. This is the expected safe behaviour.

## 5. Limits

* Synthetic data: churn depends on hidden variables plus noise, so ROC-AUC around 0.72 is the ceiling for these features.
* Labels arrive 30 days after the renewal, so live performance lags; drift is the early signal.
* The drift simulation is artificial (`--drift`); the synthetic history also contains a real usage shift from 2026-08.
