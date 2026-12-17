FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libgomp1 && rm -rf /var/lib/apt/lists/*
COPY backend/requirements.txt backend/requirements-ml.txt /app/backend/
ARG WITH_ML=false
RUN pip install -r /app/backend/requirements.txt && \
    if [ "$WITH_ML" = "true" ]; then pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install sentence-transformers; fi
COPY backend /app/backend
COPY configs /app/configs
COPY corpus /app/corpus
COPY manage.py /app/manage.py
WORKDIR /app/backend
EXPOSE 8000 8765
CMD ["uvicorn", "cofoundr.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
