Docker images of the MLOps part:
- serve.Dockerfile: churn prediction API (inference), optimised multi-stage image
- train.Dockerfile: training pipeline (DVC + MLflow) and Prefect flows
The existing backend/Dockerfile is the copilot API and frontend/Dockerfile the web app.
