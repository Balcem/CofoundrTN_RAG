"""Release, deployment and rollback of the serving API (cross-platform, used locally and by CD).

  python manage.py release --tag v3                 build the serving image and push it to the registry
  python manage.py deploy --env staging --tag v3    deploy a tag, health-check + smoke-test it, auto-rollback on failure
  python manage.py deploy --env prod --tag v3
  python manage.py rollback --env prod              go back to the previously deployed tag (image rollback)
  python manage.py rollback-model                   go back to the previous production model (model rollback)

The registry is REGISTRY (default localhost:5001, the registry:2 service of docker-compose.mlops.yml;
CD uses ghcr.io/<owner>). The deployed tags are recorded in deploy/state/<env>.json."""
from __future__ import annotations

import json
import os
import subprocess
import time

import httpx

from cofoundr.config import ROOT, env

COMPOSE = ["docker", "compose", "-f", str(ROOT / "docker-compose.mlops.yml")]
ENVS = {"staging": {"service": "serving-staging", "port": 8101, "var": "STAGING_TAG"},
        "prod": {"service": "serving-prod", "port": 8100, "var": "PROD_TAG"}}
SMOKE = {"customer_id": "smoke-test", "features": {"tenure_days": 400, "price_pct": 0.5, "auto_renew": 1, "n_cancellations": 0,
                                                   "activity_pct": 0.5, "activity_trend": 1.0, "discount_ratio": 0.0}}


def registry() -> str:
    return env("REGISTRY", "localhost:5001")


def image(tag: str) -> str:
    return f"{registry()}/cofoundr-serve:{tag}"


def _state_path(env: str):
    p = ROOT / "deploy" / "state" / f"{env}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def state(env: str) -> dict:
    p = _state_path(env)
    return json.loads(p.read_text()) if p.exists() else {"current": None, "previous": None, "history": []}


def _sh(cmd: list[str], env: dict | None = None) -> None:
    print("$", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True, env={**os.environ, **(env or {})})


def release(tag: str, push: bool = True) -> str:
    img = image(tag)
    _sh(["docker", "build", "-f", "docker/serve.Dockerfile", "-t", img, "."])
    if push:
        _sh(["docker", "push", img])
    return img


def check(env: str, base_url: str | None = None, timeout_s: int = 90) -> tuple[bool, str]:
    """Readiness (model loaded) then a smoke prediction."""
    url = base_url or f"http://localhost:{ENVS[env]['port']}"
    deadline, last = time.time() + timeout_s, ""
    while time.time() < deadline:
        try:
            r = httpx.get(f"{url}/ready", timeout=5)
            if r.status_code == 200:
                p = httpx.post(f"{url}/predict", json=SMOKE, timeout=10)
                if p.status_code == 200 and 0 <= p.json()["churn_probability"] <= 1:
                    return True, f"ready, smoke prediction {p.json()['churn_probability']} (model v{p.json()['model_version']})"
                last = f"smoke test failed: {p.status_code} {p.text[:200]}"
            else:
                last = f"/ready {r.status_code}: {r.text[:200]}"
        except Exception as exc:  # noqa: BLE001
            last = str(exc)
        time.sleep(3)
    return False, last


def _up(env: str, tag: str) -> None:
    e = ENVS[env]
    try:
        _sh([*COMPOSE, "pull", e["service"]], env={e["var"]: tag, "REGISTRY": registry()})
    except subprocess.CalledProcessError as exc:
        # registry unreachable: acceptable only if the image is already on this machine
        if subprocess.run(["docker", "image", "inspect", image(tag)], capture_output=True).returncode != 0:
            raise SystemExit(f"{image(tag)} is neither in the registry nor on this machine") from exc
        print(f"registry unreachable, using the local image {image(tag)}")
    _sh([*COMPOSE, "up", "-d", "--no-deps", "--force-recreate", e["service"]], env={e["var"]: tag, "REGISTRY": registry()})


def deploy(env: str, tag: str, base_url: str | None = None) -> dict:
    st = state(env)
    print(f"Deploying {image(tag)} to {env} (current: {st['current']})")
    _up(env, tag)
    ok, detail = check(env, base_url)
    if ok:
        st = {"current": tag, "previous": st["current"] if st["current"] != tag else st["previous"],
              "history": (st["history"] + [{"tag": tag, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "result": "deployed"}])[-20:]}
        _state_path(env).write_text(json.dumps(st, indent=2))
        print(f"✅ {env} now runs {tag}: {detail}")
        return {"deployed": True, "env": env, "tag": tag, "detail": detail}
    print(f"❌ {tag} failed its checks on {env}: {detail}")
    if st["current"]:
        print(f"↩ automatic rollback to {st['current']}")
        _up(env, st["current"])
        ok2, d2 = check(env, base_url)
        print(("✅ " if ok2 else "❌ ") + f"rollback: {d2}")
    st["history"] = (st["history"] + [{"tag": tag, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "result": f"failed: {detail}"}])[-20:]
    _state_path(env).write_text(json.dumps(st, indent=2))
    raise SystemExit(1)


def rollback(env: str, base_url: str | None = None) -> dict:
    st = state(env)
    if not st["previous"]:
        raise SystemExit(f"No previous deployment recorded for {env}")
    print(f"Rolling {env} back from {st['current']} to {st['previous']}")
    _up(env, st["previous"])
    ok, detail = check(env, base_url)
    if not ok:
        raise SystemExit(f"rollback deployment unhealthy: {detail}")
    st = {"current": st["previous"], "previous": st["current"],
          "history": (st["history"] + [{"tag": st["previous"], "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "result": "rollback"}])[-20:]}
    _state_path(env).write_text(json.dumps(st, indent=2))
    print(f"✅ {env} back on {st['current']}: {detail}")
    return {"rolled_back": True, **st}
