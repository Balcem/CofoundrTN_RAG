"""Prefect orchestration of the churn MLOps pipeline.

Flows
  training_flow    ingest -> validate -> featurize -> split -> train -> evaluate (each = a DVC stage)
                   -> promote staging -> production -> reload the serving APIs -> dvc push
  ingestion_flow   detects new labelled batches in data/incoming, versions them with DVC and
                   triggers training_flow when enough new rows arrived
  monitoring_flow  drift + live performance on the logged predictions; triggers training_flow
                   when drift or a performance drop is detected (continuous training)

Run once:      python manage.py flow train|ingest|monitor
Schedules:     prefect server start   (UI http://localhost:4200)   then   python manage.py flow serve
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys

import httpx
import yaml
from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE

from cofoundr.config import ROOT, env
from cofoundr.pipeline import STAGES
from cofoundr.pipeline.common import path, read_json, write_json

STATE = "data/.ingestion_state.json"


def _dvc_ready() -> bool:
    return shutil.which("dvc") is not None and (ROOT / ".dvc").exists() and env("USE_DVC", "1") == "1"


def _run(cmd: list[str] | str, shell: bool = False) -> str:
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, shell=shell)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd} failed ({r.returncode}):\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return r.stdout[-3000:]


def _on_failure(tsk, run, state):  # noqa: ARG001
    print(f"[prefect] task {tsk.name} failed: {state.message}", file=sys.stderr)


@task(retries=2, retry_delay_seconds=10, timeout_seconds=1800, cache_policy=NO_CACHE, on_failure=[_on_failure])
def run_stage(stage: str) -> str:
    """One DVC stage. With DVC: `dvc repro --single-item` (skipped when its deps and params did not change);
    without DVC: the stage command from dvc.yaml."""
    logger = get_run_logger()
    if _dvc_ready():
        out = _run(["dvc", "repro", "--single-item", stage])
    else:
        cmd = yaml.safe_load((ROOT / "dvc.yaml").read_text())["stages"][stage]["cmd"]
        out = _run(cmd.replace("python ", f'"{sys.executable}" ', 1), shell=True)
    logger.info("stage %s done\n%s", stage, out[-800:])
    return out


@task(retries=1, cache_policy=NO_CACHE)
def promote_task(force: bool = False) -> dict:
    from cofoundr.pipeline.registry import promote

    gate = read_json("reports/gate.json", {})
    if not gate.get("passed"):
        get_run_logger().warning("quality gate failed: the candidate stays out of production")
        return {"promoted": False, "reason": "quality gate failed", "gate": gate}
    r = promote(force=force)
    get_run_logger().info("promotion: %s", json.dumps(r, default=str)[:600])
    return r


@task(retries=3, retry_delay_seconds=5, cache_policy=NO_CACHE)
def reload_serving(urls: list[str]) -> dict:
    out = {}
    for u in urls:
        try:
            out[u] = httpx.post(f"{u.rstrip('/')}/admin/reload", timeout=30).json()
        except Exception as exc:  # noqa: BLE001  (a stopped API is not a pipeline failure)
            out[u] = f"unreachable: {exc}"
    get_run_logger().info("reload: %s", out)
    return out


@task(cache_policy=NO_CACHE)
def dvc_push() -> str:
    if not _dvc_ready():
        return "dvc not configured: skipped"
    try:
        return _run(["dvc", "push"])
    except RuntimeError as exc:
        get_run_logger().warning("dvc push failed (remote not configured?): %s", exc)
        return "failed"


def _serving_urls() -> list[str]:
    return [u for u in env("SERVING_URLS", "http://localhost:8100,http://localhost:8101").split(",") if u]


@flow(name="training-pipeline", log_prints=True)
def training_flow(promote: bool = True, reason: str = "manual") -> dict:
    logger = get_run_logger()
    logger.info("training triggered: %s", reason)
    for s in STAGES:
        run_stage(s)
    metrics, gate = read_json("reports/metrics.json"), read_json("reports/gate.json")
    result = {"reason": reason, "metrics": metrics, "gate_passed": gate.get("passed")}
    if promote:
        result["promotion"] = promote_task()
        if result["promotion"].get("promoted"):
            result["reload"] = reload_serving(_serving_urls())
    result["dvc_push"] = dvc_push()
    write_json("reports/last_training_flow.json", result)
    return result


@task(cache_policy=NO_CACHE)
def detect_new_batches() -> list[str]:
    from cofoundr.pipeline.common import params

    seen = set(read_json(STATE, {}).get("seen", []))
    files = sorted(p.name for p in path(params()["data"]["incoming_dir"]).glob("*.csv"))
    return [f for f in files if f not in seen]


@task(cache_policy=NO_CACHE)
def validate_batches(names: list[str]) -> int:
    import pandas as pd

    from cofoundr.pipeline.common import params
    from cofoundr.pipeline.ingest import RAW_COLUMNS

    total = 0
    for n in names:
        df = pd.read_csv(path(params()["data"]["incoming_dir"]) / n)
        missing = set(RAW_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"batch {n} rejected: missing columns {sorted(missing)}")
        total += len(df)
    return total


@task(cache_policy=NO_CACHE)
def version_incoming() -> str:
    from cofoundr.pipeline.common import params

    if not _dvc_ready():
        return "dvc not configured: skipped"
    return _run(["dvc", "add", params()["data"]["incoming_dir"]])


@flow(name="data-ingestion", log_prints=True)
def ingestion_flow(min_new_rows: int = 200, retrain: bool = True) -> dict:
    new = detect_new_batches()
    if not new:
        return {"new_batches": 0}
    rows = validate_batches(new)
    version_incoming()
    state = read_json(STATE, {"seen": []})
    write_json(STATE, {"seen": sorted(set(state["seen"]) | set(new))})
    out = {"new_batches": len(new), "new_rows": rows}
    if retrain and rows >= min_new_rows:
        out["training"] = training_flow(reason=f"{rows} new labelled rows ({len(new)} batches)")
    return out


@task(cache_policy=NO_CACHE)
def monitor_task(env: str) -> dict:
    from cofoundr.monitoring.production import run

    return run(env)


@task(retries=2, retry_delay_seconds=10, cache_policy=NO_CACHE)
def notify_github(reason: str) -> str:
    """Optional: start the CT workflow on GitHub (repository_dispatch "retrain")."""
    repo, token = env("GITHUB_REPOSITORY"), env("GITHUB_TOKEN")
    if not repo or not token:
        return "GITHUB_REPOSITORY / GITHUB_TOKEN not set: skipped"
    r = httpx.post(f"https://api.github.com/repos/{repo}/dispatches", timeout=20,
                   headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
                   json={"event_type": "retrain", "client_payload": {"reason": reason}})
    r.raise_for_status()
    return "dispatched"


@flow(name="production-monitoring", log_prints=True)
def monitoring_flow(env: str = "prod", retrain: bool = True) -> dict:
    r = monitor_task(env)
    logger = get_run_logger()
    logger.info("monitoring %s: %s %s", env, r.get("status"), r.get("retrain_reasons"))
    out = {"status": r.get("status"), "reasons": r.get("retrain_reasons", [])}
    if retrain and r.get("retrain_recommended"):
        reason = "continuous training: " + "; ".join(r["retrain_reasons"])
        out["github"] = notify_github(reason)
        out["training"] = training_flow(reason=reason)
    return out


def serve_all() -> None:
    """Long-running process that registers the three deployments with their schedules in the Prefect UI."""
    from prefect import serve

    serve(
        training_flow.to_deployment(name="weekly-retraining", cron=env("TRAIN_CRON", "0 3 * * 1"), parameters={"reason": "scheduled weekly"}),
        ingestion_flow.to_deployment(name="ingest-new-data", interval=int(env("INGEST_INTERVAL_S", "900"))),
        monitoring_flow.to_deployment(name="hourly-monitoring", cron=env("MONITOR_CRON", "0 * * * *")),
    )


if __name__ == "__main__":
    {"train": lambda: print(json.dumps(training_flow(), indent=2, default=str)), "ingest": lambda: print(ingestion_flow()),
     "monitor": lambda: print(monitoring_flow()), "serve": serve_all}[sys.argv[1] if len(sys.argv) > 1 else "train"]()
