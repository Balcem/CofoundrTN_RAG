# MLOps architecture

The MLOps part industrialises one model of CofoundrTN: the **churn-at-renewal classifier** (XGBoost, logistic-regression
baseline). The copilot (agents, RAG, MCP) keeps using the same production model through the MLflow alias `champion`.

## Business problem and success metrics

| | |
|---|---|
| Problem | Predict, for each subscription reaching its expiry date, the probability that the customer does **not renew within 30 days**, so customer success can act before the renewal |
| Data | NexaFlow renewal decisions (synthetic, seeded, 5,249 rows, about 9% churn), or KKBox (real) with `data.source: kkbox` |
| Model metrics | ROC-AUC and PR-AUC on a temporal hold-out (last 4 months). Quality gate: ROC-AUC >= 0.65 and PR-AUC >= 0.20, at least as good as the baseline |
| Business metric | Recall on churners at the chosen threshold and MRR at risk identified |
| Service metrics | p95 latency < 300 ms, error rate < 5%, model always loaded |

## System diagram

```mermaid
flowchart LR
  subgraph Dev["Dev (feature/* branches)"]
    NB[notebooks/ EDA + experiments] --> CODE[backend/cofoundr/pipeline]
  end
  subgraph Data["Data versioning (DVC)"]
    SRC[(NexaFlow DB / KKBox)] --> ING
    NEW[data/incoming<br/>new labelled batches<br/>dvc add] --> ING
    REMOTE[(DVC remote<br/>local folder / S3)]
  end
  subgraph Pipeline["dvc.yaml + params.yaml"]
    ING[ingest] --> VAL[validate] --> FEAT[featurize] --> SPL[split] --> TR[train<br/>CV, baseline vs XGBoost] --> EV[evaluate<br/>quality gate]
  end
  subgraph Registry["MLflow (tracking + Model Registry)"]
    RUNS[runs: params, CV + test metrics, git commit, data hash]
    REG[cofoundr-churn<br/>aliases: staging, production,<br/>previous-production, champion]
  end
  subgraph Orchestration["Prefect"]
    F1[training-pipeline<br/>weekly]
    F2[data-ingestion<br/>every 15 min]
    F3[production-monitoring<br/>hourly]
  end
  subgraph Serving["Inference (Docker, registry)"]
    STG[churn API staging :8101<br/>alias staging]
    PRD[churn API prod :8100<br/>alias production]
  end
  subgraph Monitoring
    LOGS[(prediction + feedback logs JSONL)]
    MON[drift PSI/KS + Evidently<br/>live ROC-AUC]
    PROM[Prometheus + alert rules] --> GRAF[Grafana dashboard]
    PROM --> AM[Alertmanager] --> PRD
  end
  ING -.cache/outs.-> REMOTE
  TR --> RUNS
  TR -- new version --> REG
  EV -- gate passed: alias staging --> REG
  REG -- promote: alias production --> PRD
  REG --> STG
  F1 --> Pipeline
  F2 --> NEW
  F2 -- enough new rows --> F1
  PRD --> LOGS --> MON
  F3 --> MON
  MON -- drift or performance drop --> F1
  MON -- gauges --> PRD
  PRD -- /metrics --> PROM
  STG -- /metrics --> PROM
```

## CI/CD/CT

```mermaid
flowchart LR
  PUSH[push / PR] --> CI[CI: ruff, unit tests, integration tests,<br/>pipeline smoke + gate, image container test, frontend build]
  DEV[merge to develop] --> CDS[CD: pipeline, build image, push ghcr.io,<br/>deploy staging, smoke tests]
  MAIN[merge to main] --> CDS --> APPROVAL{environment<br/>production<br/>reviewers} --> CDP[deploy prod<br/>auto-rollback on failure]
  SCHED[weekly / new data .dvc / params.yaml /<br/>repository_dispatch retrain from monitoring] --> CT[CT: dvc pull, pipeline, gate] -- passed --> CDS
```

## Components

| Concern | Choice | Where |
|---|---|---|
| Code versioning | Git, branches `main` (prod), `develop` (staging), `feature/*` (dev) | `.gitignore`, `docs/mlops/DEPLOYMENT.md` |
| Data and artefact versioning | DVC, local remote by default (`../cofoundr-dvc-storage`), S3/GCS possible | `.dvc/`, `data/incoming.dvc`, `dvc.lock` |
| Pipeline | DVC pipeline, 6 stages, parameters in `params.yaml` | `dvc.yaml`, `backend/cofoundr/pipeline/` |
| Experiment tracking | MLflow (SQLite locally, server in Docker) | `pipeline/train.py`, `notebooks/02_baseline_experiments.ipynb` |
| Model registry | MLflow aliases `staging` → `production` (+ `previous-production` for rollback) | `pipeline/registry.py` |
| Inference API | FastAPI, Pydantic validation, Swagger | `backend/cofoundr/serving/app.py` |
| Images | `docker/serve.Dockerfile` (multi-stage, slim, non-root, healthcheck), `docker/train.Dockerfile` | `docker/` |
| Orchestration | Prefect 3: three flows with schedules, retries, timeouts, failure hooks | `backend/cofoundr/orchestration/flows.py` |
| CI/CD/CT | GitHub Actions | `.github/workflows/ci.yml`, `cd.yml`, `ct.yml` |
| Environments | dev / staging / prod (`configs/env/*.env`) | `docker-compose.mlops.yml` |
| Docker registry | `registry:2` locally (:5001), GHCR in CD | `docker-compose.mlops.yml`, `cd.yml` |
| Rollback | image rollback (`manage.py rollback`, automatic on failed deploy) and model rollback (`manage.py rollback-model`) | `backend/cofoundr/deploy.py`, `pipeline/registry.py` |
| Monitoring | JSON logs, Prometheus metrics, PSI/KS + Evidently drift, live performance from feedback, Grafana, Alertmanager | `monitoring/`, `backend/cofoundr/monitoring/production.py` |

## Design decisions

* **Local-first.** Everything runs on a laptop (SQLite MLflow, local DVC remote, Docker Compose). Cloud is a configuration change: an S3 DVC remote, `MLFLOW_TRACKING_URI`, and a self-hosted runner for CD.
* **One source of truth for the pipeline.** Prefect runs each stage with `dvc repro --single-item <stage>`, so a stage whose inputs did not change is skipped, and the same `dvc.yaml` runs locally, in Prefect and in CI.
* **Aliases, not stages.** MLflow 3 deprecates stages; aliases let the API load `models:/cofoundr-churn@production` and let a promotion or a rollback happen without redeploying.
* **Two kinds of rollback.** A bad model is rolled back by moving an alias and calling `/admin/reload`; a bad image is rolled back by redeploying the previous tag. `deploy` does the latter automatically when the health check or smoke test fails.
* **Drift reference = test window.** Usage drifts over time by design (2026-08 shift); the most recent labelled window that the model was validated on is the reference (`monitoring.reference`, can be `train`).
* **Training/serving consistency.** The API takes the same seven scale-free features as the model. Percentile features are computed by the caller from the same definitions (`cofoundr.ml.features`, used by the copilot).
