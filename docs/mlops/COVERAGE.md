# Cahier des charges MLOps: coverage

Requirement by requirement, what implements it in CofoundrTN. "Existing" = already in the capstone; "Added" = MLOps extension.

## Étapes du projet

| # | Exigence | Statut | Implémentation |
|---|---|---|---|
| 1 | Problème métier + métriques de succès | Added | Churn au renouvellement; ROC-AUC / PR-AUC + gate, recall, latence ([ARCHITECTURE.md](ARCHITECTURE.md), notebook 01) |
| 1 | Collecte et inventaire des données | Existing + Added | Générateur NexaFlow, KKBox; stage `ingest`, inventaire dans `notebooks/01_eda.ipynb` |
| 1 | Environnement de développement | Existing + Added | `requirements*.txt`, venv, `configs/env/dev.env`, `docker/train.Dockerfile` |
| 1 | Repo Git structuré (branches, .gitignore, README, src/data/models/tests) | Added | `backend/cofoundr` (= src), `data/`, `models/`, `backend/tests`, `notebooks/`, `configs/`; branches main/develop/feature (DEPLOYMENT.md §C) |
| 2 | EDA | Added | `notebooks/01_eda.ipynb` (exécuté, avec sorties) |
| 2 | Feature engineering reproductible | Existing + Added | `ml/features.py`, stage `featurize` (déterministe, testé) |
| 2 | DVC + remote | Added | `.dvc/`, `manage.py mlops-init` (remote local `../cofoundr-dvc-storage`, S3 possible), `data/incoming.dvc`, `dvc push` testé |
| 2 | Notebooks d'expérimentation versionnés | Added | `notebooks/01_eda.ipynb`, `02_baseline_experiments.ipynb` (dans git) |
| 3 | Modèles baseline | Existing + Added | Classe majoritaire (notebook), régression logistique (baseline suivie à chaque run), XGBoost |
| 3 | MLflow tracking + comparaison | Existing + Added | Expérience `churn-pipeline`: params, métriques CV et test, commit git, hash des données |
| 3 | Model Registry: enregistrement, staging, promotion | Added | Alias `staging` (gate) → `production` (`promote`), `previous-production`, rollback (`pipeline/registry.py`) |
| 3 | Métriques d'évaluation + validation croisée | Added | `TimeSeriesSplit` 5 folds, seuil choisi hors test, `reports/metrics.json` |
| 4 | `dvc.yaml` preprocessing → entraînement → évaluation | Added | 6 stages: ingest, validate, featurize, split, train, evaluate (+ metrics et plots DVC) |
| 4 | `params.yaml` | Added | Toutes les valeurs du pipeline, du gate et du monitoring |
| 4 | Dockerfile d'entraînement | Added | `docker/train.Dockerfile` (service `trainer` et `orchestrator`) |
| 4 | Tests unitaires données / features / modèle | Added | `tests/test_ml_pipeline.py` (9 tests: schéma, validation qui bloque, features, déterminisme, fuite, CV, gate, registry) |
| 5 | API de prédiction FastAPI | Added | `serving/app.py`: `/predict`, `/predict/batch`, `/feedback`, `/model`, `/health`, `/ready`, `/metrics`, `/admin/reload` |
| 5 | Dockerfile d'inférence optimisé | Added | `docker/serve.Dockerfile`: multi-stage, slim, code de serving seul, utilisateur non-root, healthcheck (testé) |
| 5 | Tests d'intégration (endpoints, payload, latence) | Added | `tests/test_serving.py` (11 tests) + test du conteneur en CI |
| 5 | Documentation Swagger / OpenAPI | Added | `/docs`, `/redoc`, `docs/mlops/openapi.json`, [API.md](API.md) |
| 6 | Orchestration Prefect: scheduling + monitoring des pipelines | Added | `orchestration/flows.py`, `manage.py flow serve` → 3 déploiements planifiés visibles dans l'UI Prefect (testé) |
| 6 | Flows: réentraînement périodique, ingestion | Added | `training-pipeline` (hebdo), `data-ingestion` (15 min), `production-monitoring` (horaire) |
| 6 | Dépendances et erreurs | Added | Ordre des stages, retries, timeouts, hook d'échec, gate qui bloque la promotion, validation qui stoppe le pipeline |
| 7 | GitHub Actions | Existing + Added | `ci.yml` (étendu), `cd.yml`, `ct.yml` |
| 7 | CI: lint, tests unitaires, intégration à chaque push | Existing + Added | ruff, `pytest -m "not integration"`, `pytest -m integration`, pipeline smoke + gate, test du conteneur |
| 7 | CD: build Docker, staging puis prod | Added | `cd.yml`: build + push GHCR → deploy staging → deploy prod (environnement protégé) |
| 7 | CT: réentraînement sur nouvelles données ou dégradation | Added | `ct.yml` (planning, `data/*.dvc`, `params.yaml`, `repository_dispatch` du flow de monitoring) + flows Prefect en local |
| 7 | Environnements dev / staging / prod | Added | `configs/env/*.env`, services `serving-staging` / `serving-prod`, alias MLflow par environnement |
| 8 | Déploiement cloud ou local | Added | Local (Docker Compose); cloud = runner auto-hébergé + remote DVC S3 |
| 8 | Registry Docker | Added | `registry:2` (:5001) en local, GHCR en CD |
| 8 | Stratégie de rollback | Added | Rollback automatique si health/smoke échoue, `rollback --env`, `rollback-model` (testés) |
| 9 | Logging structuré prédictions + erreurs | Added | Logs JSON stdout, `predictions_<env>.jsonl`, `feedback_<env>.jsonl`, `alerts.jsonl` |
| 9 | Métriques de performance en production | Added | ROC-AUC / PR-AUC / F1 live sur les feedbacks, latence, erreurs |
| 9 | Drift données et prédictions (Evidently…) | Existing + Added | PSI + KS par feature, PSI des prédictions, rapport HTML Evidently |
| 9 | Alertes Prometheus + Grafana | Added | 9 règles d'alerte, Alertmanager → webhook, dashboard Grafana provisionné |
| 9 | Procédure de réentraînement | Added | DEPLOYMENT.md §E, automatisée par le flow de monitoring |

## Livrables

| Livrable | Où |
|---|---|
| Repo structuré et documenté, README complet | `README.md` §8, `docs/mlops/` |
| GitHub Actions fonctionnelles | `.github/workflows/` |
| Tests automatisés (unitaires + intégration) | `backend/tests/` (37 tests, dont 20 nouveaux) |
| DVC + pipeline reproductible | `dvc.yaml`, `params.yaml`, `dvc.lock` (après le premier `dvc repro`) |
| MLflow tracking + Model Registry | `pipeline/train.py`, `pipeline/registry.py` |
| API déployée avec Dockerfile | `serving/`, `docker/serve.Dockerfile` |
| Orchestrateur configuré | Prefect, `orchestration/flows.py` |
| CI/CD/CT opérationnel | `ci.yml`, `cd.yml`, `ct.yml` |
| Monitoring (drift, métriques, alertes) | `monitoring/`, `cofoundr/monitoring/production.py` |
| Schéma d'architecture | [ARCHITECTURE.md](ARCHITECTURE.md) (Mermaid) |
| Guide de déploiement pas à pas | [DEPLOYMENT.md](DEPLOYMENT.md) |
| Documentation de l'API | [API.md](API.md), `/docs` |
| Rapport de monitoring et de performance | [MONITORING_REPORT.md](MONITORING_REPORT.md) |
| Démo live 10 min | Scénario dans DEPLOYMENT.md §F |
| Slides | Non fournies (à préparer: architecture, choix, résultats, captures MLflow et Prefect) |
