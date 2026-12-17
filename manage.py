#!/usr/bin/env python
"""CofoundrTN command line (works on Windows, macOS and Linux).

    python manage.py bootstrap        # synthetic data + documents + index + churn model (≈1 min)
    python manage.py api              # backend on http://localhost:8000 (also serves the built frontend)
    python manage.py mcp [--http]     # MCP server (stdio or HTTP :8765)
    python manage.py download-docs    # official Tunisian PDFs -> corpus/regulatory (then: python manage.py ingest)
    python manage.py corpus-status    # which RAG documents are present
    python manage.py langsmith-eval   # LangSmith evaluation of the RAG (needs LANGSMITH_API_KEY)
    python manage.py download-kkbox   # KKBox churn data via Kaggle (then: python manage.py train --source kkbox)
    python manage.py ingest | train | drift | test
    python manage.py eval             # retrieval + agents + generation evaluation
    python manage.py finetune         # pairs + embedding fine-tuning (+ reranker with --reranker)

MLOps pipeline (see docs/mlops/):
    python manage.py mlops-init       # git + DVC init, local DVC remote, data/incoming tracked by DVC
    python manage.py pipeline         # dvc repro (ingest -> validate -> featurize -> split -> train -> evaluate)
    python manage.py stage <name>     # one stage (called by dvc.yaml)
    python manage.py promote          # MLflow alias staging -> production (+ export for serving)
    python manage.py rollback-model   # production -> previous-production
    python manage.py serve [--env dev] [--port 8100]     # churn prediction API
    python manage.py simulate-traffic [--drift]  |  simulate-new-data [--drift]  |  monitor [--env prod]
    python manage.py flow train|ingest|monitor|serve      # Prefect flows (serve = schedules)
    python manage.py release --tag T  |  deploy --env staging|prod --tag T  |  rollback --env prod
    python manage.py export-openapi   # docs/mlops/openapi.json
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))
os.chdir(BACKEND)


def step(title: str) -> None:
    print(f"\n\033[1;34m▶ {title}\033[0m")


def bootstrap(_a) -> None:
    from cofoundr.data.generator import main as gen
    from cofoundr.data.internal_docs import main as docs

    step("1/4 Generating the NexaFlow synthetic database")
    sys.argv = ["gen"]
    gen()
    from cofoundr.config import get_settings

    if (get_settings().corpus_dir / "internal" / "manifest.csv").exists():
        step("2/4 Internal documents: using the PDFs shipped in corpus/internal")
    else:
        step("2/4 Generating internal documents (PDF)")
        docs()
    ingest(_a)
    step("4/4 Training churn models (MLflow tracking + registry)")
    train(argparse.Namespace(source="auto"))
    print("\n✅ Ready. Start the API with:  python manage.py api   (and the UI: cd frontend && npm install && npm run dev)")


def ingest(_a) -> None:
    from cofoundr.rag.index import ingest_all

    step("Indexing documents (chunking + embeddings + Qdrant)")
    print(ingest_all())


def train(a) -> None:
    from cofoundr.ml.train_churn import main as m

    sys.argv = ["train", "--source", getattr(a, "source", "auto")]
    m()


def evaluate(a) -> None:
    from cofoundr.eval import agent_eval, generation_eval, retrieval_eval

    step("Retrieval evaluation")
    sys.argv = ["retrieval_eval"]
    retrieval_eval.main()
    step("Agent evaluation (+ single vs multi-agent ablation when an LLM is configured)")
    sys.argv = ["agent_eval"]
    agent_eval.main()
    step("Generation evaluation")
    sys.argv = ["generation_eval", "--n", str(a.n)]
    generation_eval.main()


def finetune(a) -> None:
    from cofoundr.finetune import generate_pairs

    step("Generating fine-tuning pairs")
    sys.argv = ["generate_pairs"]
    generate_pairs.main()
    step("FT-1 embedding fine-tuning")
    from cofoundr.finetune import train_embeddings

    sys.argv = ["train_embeddings"] + (["--promote"] if a.promote else [])
    train_embeddings.main()
    if a.reranker:
        step("FT-2 reranker fine-tuning")
        from cofoundr.finetune import train_reranker

        sys.argv = ["train_reranker"] + (["--promote"] if a.promote else [])
        train_reranker.main()


# ------------------------------------------------------------------ MLOps
def _run_root(cmd: list[str]) -> None:
    subprocess.run(cmd, cwd=ROOT, check=True)


def stage(a) -> None:
    import importlib

    importlib.import_module(f"cofoundr.pipeline.{a.name}").run()


def pipeline(a) -> None:
    import shutil

    if shutil.which("dvc") and (ROOT / ".dvc").exists() and not a.no_dvc:
        (ROOT / "data" / "incoming").mkdir(parents=True, exist_ok=True)
        _run_root(["dvc", "repro"] + (["--force"] if a.force else []))
        _run_root(["dvc", "metrics", "show", "reports/metrics.json"])
    else:
        from cofoundr.pipeline import STAGES

        print("DVC not initialised (python manage.py mlops-init): running the stages directly")
        for s in STAGES:
            step(f"stage {s}")
            stage(argparse.Namespace(name=s))
    if a.promote:
        promote(argparse.Namespace(force=False))


def promote(a) -> None:
    import json

    from cofoundr.pipeline.registry import promote as do

    print(json.dumps(do(force=a.force), indent=2, default=str))


def rollback_model(_a) -> None:
    import json

    from cofoundr.pipeline.registry import rollback

    print(json.dumps(rollback(), indent=2, default=str))


def mlops_init(a) -> None:
    import shutil

    if not (ROOT / ".git").exists():
        _run_root(["git", "init", "-b", "main"])
    if shutil.which("dvc") is None:
        raise SystemExit("DVC is not installed: pip install -r backend/requirements-mlops.txt")
    if not (ROOT / ".dvc" / "config").exists() or "[core]" not in (ROOT / ".dvc" / "config").read_text():
        _run_root(["dvc", "init", "-f"])
    remote = a.remote or str((ROOT.parent / "cofoundr-dvc-storage").resolve())
    _run_root(["dvc", "remote", "add", "-d", "-f", "localstorage", remote])
    (ROOT / "models" / "production").mkdir(parents=True, exist_ok=True)
    incoming = ROOT / "data" / "incoming"
    incoming.mkdir(parents=True, exist_ok=True)
    (incoming / "README.txt").write_text("New labelled batches (CSV). Version with: dvc add data/incoming\n")
    _run_root(["dvc", "add", "data/incoming"])
    print(f"\n✅ DVC ready (remote: {remote}). Next: python manage.py pipeline && dvc push && git add -A && git commit -m 'pipeline'")


def serve(a) -> None:
    os.environ.setdefault("APP_ENV", a.env)
    os.environ["APP_ENV"] = a.env
    if a.alias:
        os.environ["MODEL_ALIAS"] = a.alias
    subprocess.run([sys.executable, "-m", "uvicorn", "cofoundr.serving.app:app", "--host", "0.0.0.0", "--port", str(a.port)], check=True)


def run_flow(a) -> None:
    import json

    from cofoundr.orchestration import flows

    if a.name == "serve":
        flows.serve_all()
        return
    fn = {"train": lambda: flows.training_flow(reason="manual (manage.py)"), "ingest": flows.ingestion_flow, "monitor": flows.monitoring_flow}[a.name]
    print(json.dumps(fn(), indent=2, default=str)[:4000])


def export_openapi(_a) -> None:
    import json

    from cofoundr.serving.app import app as serving_app

    out = ROOT / "docs" / "mlops" / "openapi.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(serving_app.openapi(), indent=2))
    print(f"wrote {out}")


def main() -> None:
    p = argparse.ArgumentParser(description="CofoundrTN")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("bootstrap").set_defaults(fn=bootstrap)
    sub.add_parser("ingest").set_defaults(fn=ingest)
    t = sub.add_parser("train")
    t.add_argument("--source", default="auto", choices=["auto", "kkbox", "nexaflow"])
    t.set_defaults(fn=train)
    e = sub.add_parser("eval")
    e.add_argument("--n", type=int, default=20)
    e.set_defaults(fn=evaluate)
    f = sub.add_parser("finetune")
    f.add_argument("--promote", action="store_true")
    f.add_argument("--reranker", action="store_true")
    f.set_defaults(fn=finetune)
    sub.add_parser("drift").set_defaults(fn=lambda a: __import__("cofoundr.monitoring.drift", fromlist=["main"]).main())
    sub.add_parser("download-docs").set_defaults(fn=lambda a: subprocess.run([sys.executable, "-m", "cofoundr.data.download", "docs"], check=True))
    sub.add_parser("corpus-status").set_defaults(fn=lambda a: subprocess.run([sys.executable, "-m", "cofoundr.data.download", "status"], check=False))
    le = sub.add_parser("langsmith-eval", add_help=False)
    le.set_defaults(fn=lambda a: subprocess.run([sys.executable, "-m", "cofoundr.eval.langsmith_eval", *a.rest], check=True))
    sub.add_parser("download-kkbox").set_defaults(fn=lambda a: subprocess.run([sys.executable, "-m", "cofoundr.data.download", "kkbox"], check=True))
    api = sub.add_parser("api")
    api.add_argument("--port", type=int, default=8000)
    api.add_argument("--reload", action="store_true")
    api.set_defaults(fn=lambda a: subprocess.run([sys.executable, "-m", "uvicorn", "cofoundr.api.main:app", "--host", "0.0.0.0", "--port", str(a.port)]
                                                 + (["--reload"] if a.reload else []), check=True))
    mcp = sub.add_parser("mcp")
    mcp.add_argument("--http", action="store_true")
    mcp.set_defaults(fn=lambda a: subprocess.run([sys.executable, "-m", "cofoundr.mcp_server"] + (["--http"] if a.http else []), check=True))
    sub.add_parser("test").set_defaults(fn=lambda a: subprocess.run([sys.executable, "-m", "pytest", "-q"], check=True))
    # ---- MLOps
    from cofoundr.pipeline import STAGES

    st = sub.add_parser("stage")
    st.add_argument("name", choices=STAGES)
    st.set_defaults(fn=stage)
    pl = sub.add_parser("pipeline")
    pl.add_argument("--force", action="store_true")
    pl.add_argument("--no-dvc", action="store_true")
    pl.add_argument("--promote", action="store_true")
    pl.set_defaults(fn=pipeline)
    pr = sub.add_parser("promote")
    pr.add_argument("--force", action="store_true")
    pr.set_defaults(fn=promote)
    sub.add_parser("rollback-model").set_defaults(fn=rollback_model)
    mi = sub.add_parser("mlops-init")
    mi.add_argument("--remote", default=None, help="DVC remote (folder, s3://..., gs://...); default ../cofoundr-dvc-storage")
    mi.set_defaults(fn=mlops_init)
    sv = sub.add_parser("serve")
    sv.add_argument("--env", default="dev")
    sv.add_argument("--port", type=int, default=8100)
    sv.add_argument("--alias", default=None, help="MLflow alias to serve (default production)")
    sv.set_defaults(fn=serve)
    fl = sub.add_parser("flow")
    fl.add_argument("name", choices=["train", "ingest", "monitor", "serve"])
    fl.set_defaults(fn=run_flow)
    tr = sub.add_parser("simulate-traffic", add_help=False)
    tr.set_defaults(fn=lambda a: __import__("cofoundr.serving.simulate_traffic", fromlist=["main"]).main(a.rest))
    nd = sub.add_parser("simulate-new-data")
    nd.add_argument("--n", type=int, default=300)
    nd.add_argument("--drift", action="store_true")
    nd.set_defaults(fn=lambda a: print(__import__("cofoundr.pipeline.simulate", fromlist=["make_batch"]).make_batch(a.n, a.drift)))
    mo = sub.add_parser("monitor", add_help=False)
    mo.set_defaults(fn=lambda a: (setattr(sys, "argv", ["monitor", *a.rest]), __import__("cofoundr.monitoring.production", fromlist=["main"]).main()))
    rl = sub.add_parser("release")
    rl.add_argument("--tag", required=True)
    rl.add_argument("--no-push", action="store_true")
    rl.set_defaults(fn=lambda a: __import__("cofoundr.deploy", fromlist=["release"]).release(a.tag, push=not a.no_push))
    dp = sub.add_parser("deploy")
    dp.add_argument("--env", required=True, choices=["staging", "prod"])
    dp.add_argument("--tag", required=True)
    dp.add_argument("--url", default=None)
    dp.set_defaults(fn=lambda a: __import__("cofoundr.deploy", fromlist=["deploy"]).deploy(a.env, a.tag, a.url))
    rb = sub.add_parser("rollback")
    rb.add_argument("--env", required=True, choices=["staging", "prod"])
    rb.add_argument("--url", default=None)
    rb.set_defaults(fn=lambda a: __import__("cofoundr.deploy", fromlist=["rollback"]).rollback(a.env, a.url))
    sub.add_parser("export-openapi").set_defaults(fn=export_openapi)
    a, rest = p.parse_known_args()
    if rest and a.cmd not in ("simulate-traffic", "monitor", "langsmith-eval"):
        p.error(f"unrecognized arguments: {' '.join(rest)}")
    a.rest = rest
    a.fn(a)


if __name__ == "__main__":
    main()
