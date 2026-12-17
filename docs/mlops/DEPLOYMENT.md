# Deployment guide (step by step)

Two ways to run the MLOps part: **A. local** (Python only, fastest, enough for development and for the MLflow / Prefect UIs)
and **B. Docker** (the full stack: registry, staging + prod APIs, Prometheus, Grafana, Alertmanager, Prefect).
Commands are the same on Windows, macOS and Linux (`python manage.py ...`); `make` shortcuts exist on macOS/Linux.

## 0. Prerequisites

* Python 3.11-3.13, Git, Docker Desktop (part B), Node 18+ (only for the web app)
* Install:
  ```bash
  python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
  pip install -r backend/requirements-dev.txt -r backend/requirements-mlops.txt
  ```

## A. Local (no Docker)

```bash
# 1. Git + DVC (once): creates the repo if needed, dvc init, local remote ../cofoundr-dvc-storage, tracks data/incoming
python manage.py mlops-init
git add -A && git commit -m "init MLOps"

# 2. Reproducible pipeline: ingest -> validate -> featurize -> split -> train -> evaluate
python manage.py pipeline          # = dvc repro ; then: dvc dag, dvc metrics show, dvc plots show
dvc push                           # data and models to the DVC remote
git add dvc.lock reports && git commit -m "pipeline run"

# 3. Promote the candidate (MLflow alias staging -> production) and export it
python manage.py promote

# 4. Prediction API (Swagger at http://localhost:8100/docs)
python manage.py serve --env prod --port 8100
python manage.py serve --env staging --port 8101 --alias staging     # optional second terminal

# 5. Traffic + monitoring
python manage.py simulate-traffic --url http://localhost:8100 --n 300           # normal traffic, half of it labelled
python manage.py monitor --env prod                                              # reports/monitoring/monitoring_report_prod.md
python manage.py simulate-traffic --url http://localhost:8100 --n 300 --drift   # drifted traffic
python manage.py monitor --env prod --last 300                                   # -> "retraining recommended"

# 6. UIs
mlflow ui --backend-store-uri sqlite:///data/mlflow.db          # http://localhost:5000 (runs, registry, aliases)
prefect server start                                            # http://localhost:4200
python manage.py flow serve                                     # registers the 3 scheduled flows (keep running)
python manage.py flow train | flow ingest | flow monitor        # or run one flow now
```

Tune the model in `params.yaml` (for example `train.xgboost.max_depth`), run `dvc repro`: only `train` and `evaluate` re-run,
and `dvc params diff` / `dvc metrics diff` compare with the last commit.

## B. Docker stack

```bash
cp .env.example .env
docker compose -f docker-compose.mlops.yml up -d mlflow registry prefect prometheus alertmanager grafana

# train against the MLflow server of the stack (either on the host...)
MLFLOW_TRACKING_URI=http://localhost:5000 python manage.py pipeline --promote      # Windows: set MLFLOW_TRACKING_URI=... first
# ...or in the training container
docker compose -f docker-compose.mlops.yml run --rm trainer

# build the inference image, push it to the local registry, deploy staging then prod
python manage.py release --tag v1
python manage.py deploy --env staging --tag v1        # health check + smoke test, automatic rollback on failure
python manage.py deploy --env prod --tag v1

# scheduled flows (weekly retraining, ingestion every 15 min, hourly monitoring) visible in Prefect
docker compose -f docker-compose.mlops.yml up -d orchestrator
```

| Service | URL |
|---|---|
| Churn API prod / staging | http://localhost:8100/docs, http://localhost:8101/docs |
| MLflow | http://localhost:5000 |
| Prefect | http://localhost:4200 |
| Docker registry | http://localhost:5001/v2/_catalog |
| Prometheus (targets, alerts) | http://localhost:9090/targets, http://localhost:9090/alerts |
| Alertmanager | http://localhost:9093 |
| Grafana (admin / admin) | http://localhost:3001, dashboard "CofoundrTN - Churn model in production" |

**Traffic and monitoring in Docker.** The prediction logs live in a Docker volume shared by the APIs and the orchestrator,
so run the simulator and the monitor inside the orchestrator (there, the default API URL is `http://serving-prod:8100`):
```bash
docker compose -f docker-compose.mlops.yml exec orchestrator python manage.py simulate-traffic --n 300
docker compose -f docker-compose.mlops.yml exec orchestrator python manage.py simulate-traffic --n 300 --drift
docker compose -f docker-compose.mlops.yml exec orchestrator python manage.py monitor --env prod --last 300
docker compose -f docker-compose.mlops.yml exec orchestrator python manage.py simulate-traffic --url http://serving-staging:8100 --n 100   # staging
```
Inside a container `localhost` is the container itself, never the API: use the service names `serving-prod` / `serving-staging`
(port 8100 for both). From the host, the APIs are on http://localhost:8100 and http://localhost:8101, but traffic sent from the host
only reaches the Docker volume, so `monitor` must still run in the orchestrator. The report appears in `reports/monitoring/` on the host.
The copilot stack (`docker-compose.yml`) can run at the same time: `docker compose -f docker-compose.yml -f docker-compose.mlops.yml up -d`.

## C. Environments and branches

| Environment | Branch | Model alias | Where |
|---|---|---|---|
| dev | `feature/*` | any (`serve --alias`) | developer machine, `configs/env/dev.env` |
| staging | `develop` | `staging` (last candidate that passed the gate) | `serving-staging` :8101, `configs/env/staging.env` |
| prod | `main` | `production` | `serving-prod` :8100, `configs/env/prod.env` |

Workflow: branch from `develop` (`feature/xxx`), open a PR (CI runs), merge into `develop` (CD deploys staging),
then PR `develop` → `main` (CD deploys staging again, then prod after approval).

**GitHub setup (once):** push the repository, then in *Settings → Environments* create `staging` and `production`
(add yourself as required reviewer on `production`); *Settings → Actions → General*: allow workflows to write packages.
Optional: secret `DVC_REMOTE_URL` (+ AWS keys) so CT pulls the versioned data; variable `DEPLOY_RUNNER` with the label of a
self-hosted runner to deploy to a persistent machine (otherwise CD deploys inside the GitHub runner, as a rehearsal).

## D. Rollback

| Problem | Action |
|---|---|
| New image unhealthy | Automatic: `deploy` checks `/ready` and a smoke prediction and redeploys the previous tag |
| Roll back an image by hand | `python manage.py rollback --env prod` (previous tag from `deploy/state/prod.json`) |
| New model worse in production | `python manage.py rollback-model` (alias production → previous-production), then `curl -X POST localhost:8100/admin/reload` |
| Bad data batch | `git revert` the `data/incoming.dvc` commit, `dvc checkout`, `dvc repro` |

## E. Retraining procedure

1. Trigger: weekly schedule, new data (ingestion flow, or a `data/*.dvc` change pushed to GitHub), or the monitoring flow
   (drift share >= 30% or live ROC-AUC < 0.65, also raised as Prometheus alerts `ChurnDataDrift` / `ChurnLivePerformanceDrop`).
2. `training-pipeline` flow (or CT workflow): `dvc repro` with the new data → new MLflow version.
3. Quality gate (`reports/gate.json`): if it fails, nothing changes in production.
4. If it passes: alias `staging`, staging API reloads; promotion to `production` only if the ROC-AUC is not worse than the current production model by more than 0.005 (`evaluate.max_regression`).
5. Production API reloads (`/admin/reload`), `dvc push`, commit `dvc.lock`. The previous model stays available as `previous-production`.

## F. 10-minute demo scenario (ingestion → training → deployment → prediction → monitoring)

1. *Ingestion*: `python manage.py simulate-new-data --n 400` then `python manage.py flow ingest` (Prefect UI shows the run and its tasks).
2. *Training*: the ingestion flow triggers `training-pipeline`; show `dvc dag`, `dvc metrics show`, the MLflow runs and the new version with alias `staging`.
3. *Deployment*: `python manage.py promote`, `python manage.py release --tag v2`, `python manage.py deploy --env prod --tag v2`.
4. *Prediction*: Swagger http://localhost:8100/docs, `POST /predict`.
5. *Monitoring*: `simulate-traffic --drift`, `monitor`, Grafana dashboard (drift panel turns red), Prometheus alert `ChurnDataDrift`, `flow monitor` starts the retraining. With the Docker stack, prefix these with `docker compose -f docker-compose.mlops.yml exec orchestrator python manage.py` (part B).
6. *Rollback*: `python manage.py rollback --env prod`.

## G. Troubleshooting

* `dvc repro` says a dependency is missing: run `python manage.py mlops-init` (creates `data/incoming`).
* API `/ready` returns 503: no model in the registry for its alias and no `models/production/model.joblib`; run `pipeline` then `promote`.
* Evidently report not generated: `pip install evidently "pandas<3"` (the PSI/KS monitoring works without it).
* Docker on Linux, permission errors on `reports/`: `mkdir -p reports/monitoring data` before `up`.
* `failed to solve: lstat /models` when building `serving-*` (older copies of the project): the image copies `models/production/`,
  which ships with a `.gitkeep`. Recreate it (`mkdir models\production` on Windows, `mkdir -p models/production` elsewhere) or use the
  current `docker/serve.Dockerfile`. The image builds without a model; the API then loads it from MLflow (`/ready` is 503 until
  `pipeline --promote` has run).
* `monitor` says "no predictions logged yet" in Docker: the traffic went to `localhost` inside a container, or monitor ran on the
  host. Run both through `docker compose ... exec orchestrator` (part B); the default URL there is `http://serving-prod:8100`.
* `run --rm trainer` finished but `models/production/` is empty: the pipeline or the promotion failed (look for `gate FAILED` or a
  traceback in its output), so there is no production model yet.
