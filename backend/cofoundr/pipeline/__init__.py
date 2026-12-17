"""Reproducible churn pipeline (MLOps course). Each module is one DVC stage of dvc.yaml,
parameterised by params.yaml: ingest -> validate -> featurize -> split -> train -> evaluate.
Registry operations (staging -> production, rollback) live in registry.py."""
STAGES = ["ingest", "validate", "featurize", "split", "train", "evaluate"]
