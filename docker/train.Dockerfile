# Training / orchestration environment: the DVC pipeline, MLflow client and the Prefect flows.
#   docker build -f docker/train.Dockerfile -t cofoundr-train .
#   docker run --rm -v "$PWD:/workspace" -e MLFLOW_TRACKING_URI=http://host.docker.internal:5000 cofoundr-train
# In docker-compose.mlops.yml the repository is mounted on /workspace, so DVC and git see the real project.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 EMBEDDING_BACKEND=hashing \
    PREFECT_SERVER_ANALYTICS_ENABLED=false DO_NOT_TRACK=1 MLFLOW_ENABLE_TELEMETRY=false
RUN apt-get update && apt-get install -y --no-install-recommends git build-essential libgomp1 && rm -rf /var/lib/apt/lists/*
COPY backend/requirements.txt backend/requirements-mlops.txt /tmp/
RUN pip install -r /tmp/requirements-mlops.txt
COPY . /workspace
WORKDIR /workspace
RUN git config --global --add safe.directory /workspace
CMD ["python", "manage.py", "pipeline"]
