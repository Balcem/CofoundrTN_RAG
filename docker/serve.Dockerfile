# Inference image (churn prediction API), optimised: multi-stage, slim base, only the serving code,
# non-root user, healthcheck. The production model exported by `manage.py promote` (models/production/)
# is baked in as a fallback when the MLflow registry is unreachable.
#   docker build -f docker/serve.Dockerfile -t localhost:5001/cofoundr-serve:dev .
FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY backend/requirements-serve.txt /tmp/
RUN pip install --prefix=/install -r /tmp/requirements-serve.txt

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/backend \
    APP_ENV=prod MODEL_NAME=cofoundr-churn MODEL_ALIAS=production MODEL_SOURCE=auto \
    PREDICTION_LOG_DIR=/data/monitoring MLFLOW_HTTP_REQUEST_MAX_RETRIES=1 MLFLOW_HTTP_REQUEST_TIMEOUT=10
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app && mkdir -p /data/monitoring /app/models/production /app/reports/monitoring \
    && chown -R app /data /app
COPY --from=builder /install /usr/local
WORKDIR /app
COPY configs/config.yaml /app/configs/config.yaml
COPY backend/cofoundr/__init__.py backend/cofoundr/config.py /app/backend/cofoundr/
COPY backend/cofoundr/serving /app/backend/cofoundr/serving
# model fallback: the folder ships with a .gitkeep, so this COPY works on a fresh clone (no model yet: the API
# then loads the model from the MLflow registry); after `manage.py promote` it also carries model.joblib + meta.json
COPY models/production/ /app/models/production/
USER app
EXPOSE 8100
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8100/health', timeout=2)"
CMD ["uvicorn", "cofoundr.serving.app:app", "--host", "0.0.0.0", "--port", "8100"]
