# CofoundrTN — one command per pipeline stage (Windows: use `python manage.py <command>`)
PY ?= python

.PHONY: install install-ml bootstrap api ui mcp ingest train train-kkbox download-docs download-kkbox eval finetune drift test lint docker-up docker-down \
	install-mlops mlops-init pipeline promote rollback-model serve serve-staging traffic traffic-drift monitor flows prefect-ui mlflow-ui mlops-up mlops-down release deploy-staging deploy-prod rollback-prod docker-traffic docker-traffic-drift docker-monitor

install:            ## install backend + frontend dependencies
	$(PY) -m pip install -r backend/requirements-dev.txt
	cd frontend && npm install

install-ml:         ## neural embeddings, fine-tuning and optional integrations
	$(PY) -m pip install -r backend/requirements-ml.txt

bootstrap:          ## synthetic data + documents + index + churn model
	$(PY) manage.py bootstrap

api:                ## FastAPI on :8000
	$(PY) manage.py api --reload

ui:                 ## React dev server on :5173
	cd frontend && npm run dev

mcp:                ## MCP server over HTTP on :8765
	$(PY) manage.py mcp --http

ingest:
	$(PY) manage.py ingest

train:
	$(PY) manage.py train

train-kkbox:
	$(PY) manage.py train --source kkbox

download-docs:
	$(PY) manage.py download-docs && $(PY) manage.py ingest

download-kkbox:
	$(PY) manage.py download-kkbox

eval:               ## retrieval + agents (ablation) + generation
	$(PY) manage.py eval

finetune:           ## FT-1 embeddings (+ FT-2 reranker), promote if better
	$(PY) manage.py finetune --promote --reranker

drift:
	$(PY) manage.py drift

test:
	cd backend && $(PY) -m pytest -q

lint:
	cd backend && ruff check cofoundr tests

docker-up:          ## full stack: postgres, qdrant, mlflow, mcp, api, frontend
	docker compose up --build -d
	docker compose exec api python /app/manage.py bootstrap

docker-down:
	docker compose down

# ------------------------------------------------------------------ MLOps (docs/mlops/DEPLOYMENT.md)
TAG ?= dev

install-mlops:      ## DVC, Prefect, Evidently, Jupyter
	$(PY) -m pip install -r backend/requirements-mlops.txt

mlops-init:         ## git + DVC + local remote
	$(PY) manage.py mlops-init

pipeline:           ## dvc repro (ingest -> validate -> featurize -> split -> train -> evaluate)
	$(PY) manage.py pipeline

promote:            ## MLflow alias staging -> production
	$(PY) manage.py promote

rollback-model:
	$(PY) manage.py rollback-model

serve:              ## churn prediction API (prod alias) on :8100
	$(PY) manage.py serve --env prod --port 8100

serve-staging:
	$(PY) manage.py serve --env staging --port 8101 --alias staging

traffic:
	$(PY) manage.py simulate-traffic --url http://localhost:8100 --n 300

traffic-drift:
	$(PY) manage.py simulate-traffic --url http://localhost:8100 --n 300 --drift

monitor:
	$(PY) manage.py monitor --env prod

prefect-ui:
	prefect server start

flows:              ## register the scheduled Prefect flows (needs prefect-ui running)
	$(PY) manage.py flow serve

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///data/mlflow.db

mlops-up:           ## MLflow, registry, Prefect, Prometheus, Alertmanager, Grafana (+ orchestrator)
	mkdir -p reports/monitoring data models/production
	docker compose -f docker-compose.mlops.yml up -d mlflow registry prefect prometheus alertmanager grafana orchestrator

mlops-down:
	docker compose -f docker-compose.mlops.yml down

release:            ## build + push the serving image:  make release TAG=v1
	$(PY) manage.py release --tag $(TAG)

deploy-staging:
	$(PY) manage.py deploy --env staging --tag $(TAG)

deploy-prod:
	$(PY) manage.py deploy --env prod --tag $(TAG)

rollback-prod:
	$(PY) manage.py rollback --env prod

# Docker stack: traffic and monitoring run inside the orchestrator (default API there: http://serving-prod:8100)
DC_EXEC = docker compose -f docker-compose.mlops.yml exec orchestrator python manage.py

docker-traffic:
	$(DC_EXEC) simulate-traffic --n 300

docker-traffic-drift:
	$(DC_EXEC) simulate-traffic --n 300 --drift

docker-monitor:
	$(DC_EXEC) monitor --env prod --last 300
