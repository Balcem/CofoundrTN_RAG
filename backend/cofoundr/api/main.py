"""FastAPI backend of CofoundrTN.

Run:  uvicorn cofoundr.api.main:app --reload --port 8000
"""
from __future__ import annotations

import json
import logging
import shutil
import statistics
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import case, func, select, text

from cofoundr.config import ROOT, get_settings
from cofoundr.db.models import Feedback, ToolAudit
from cofoundr.db.session import get_engine, session_scope
from cofoundr.observability import status as langsmith_status

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
app = FastAPI(title="CofoundrTN API", version="1.0.0", description="Agentic BI and decision-support copilot for SaaS startups")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def _err(exc: Exception) -> HTTPException:
    return HTTPException(status_code=400, detail=str(exc))


# ------------------------------------------------------------------- health
@app.get("/api/health")
def health() -> dict:
    s = get_settings()
    from cofoundr.rag.index import load_index

    chunks, _, meta = load_index()
    churn_meta = s.models_dir / "churn" / "champion.json"
    return {"status": "ok", "company": s.get("company", "name"), "llm": {"enabled": s.llm_enabled, "model": s.llm_model if s.llm_enabled else "offline"},
            "tool_transport": __import__("os").environ.get("TOOL_TRANSPORT", "local"),
            "index": {"chunks": len(chunks), "embedder": meta.get("embedder"), "documents": len({c["doc_id"] for c in chunks})},
            "churn_model": json.loads(churn_meta.read_text()) if churn_meta.exists() else None, "prompt_version": s.prompt_version}


# ---------------------------------------------------------------- dashboard
@app.get("/api/dashboard")
def dashboard(months: int = 18) -> dict:
    from cofoundr.tools.business import calculate_cash_runway, expense_breakdown, late_invoices_summary, monthly_table

    df = monthly_table().tail(months)
    last, prev = df.iloc[-1], df.iloc[-2]
    yoy = df.iloc[-13] if len(df) >= 13 else df.iloc[0]
    runway = calculate_cash_runway()
    cash_series = []
    full = monthly_table()
    s = get_settings()
    from cofoundr.tools.business import _load

    f = _load(s.company_id)
    opening = float(f["company"].opening_cash.iloc[0])
    fund = f["funding"]
    cum = opening
    for idx, row in full.iterrows():
        raised = float(fund[fund.round_date.dt.to_period("M") == idx].amount.sum()) if not fund.empty else 0.0
        cum += row.revenue - row.expenses + raised
        cash_series.append({"month": str(idx), "cash": round(cum, 2)})

    def card(metric: str, unit: str) -> dict:
        ch = None if prev[metric] == 0 else round((last[metric] - prev[metric]) / abs(prev[metric]) * 100, 1)
        return {"metric": metric, "value": round(float(last[metric]), 2), "previous": round(float(prev[metric]), 2), "change_pct": ch, "unit": unit,
                "yoy_pct": None if yoy[metric] == 0 else round((last[metric] - yoy[metric]) / abs(yoy[metric]) * 100, 1)}

    return {
        "as_of": str(df.index[-1]), "currency": "TND",
        "cards": [card("mrr", "TND"), card("arr", "TND"), card("revenue", "TND"), card("expenses", "TND"), card("active_customers", ""),
                  card("churn_rate", "%"), card("late_invoice_rate", "%"), card("arpa", "TND")],
        "runway": runway,
        "monthly": [{"month": str(i), **{k: round(float(v), 2) for k, v in r.items()}} for i, r in df.iterrows()],
        "cash": cash_series[-months:],
        "expenses": expense_breakdown(),
        "collections": late_invoices_summary(),
        "funding": [{"date": r.round_date.date().isoformat(), "round": r.round_name, "investor": r.investor, "amount": r.amount} for r in fund.itertuples()],
    }


# ------------------------------------------------------------------ copilot
class CopilotRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    mode: Literal["multi", "single"] = "multi"


@app.post("/api/copilot")
def copilot(req: CopilotRequest) -> dict:
    from cofoundr.agents.service import run_copilot

    try:
        return run_copilot(req.question, req.mode)
    except Exception as exc:  # noqa: BLE001
        logging.exception("copilot failed")
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc


class FeedbackRequest(BaseModel):
    trace_id: str = ""
    question: str
    answer: str
    rating: Literal[1, -1]


@app.post("/api/feedback")
def feedback(req: FeedbackRequest) -> dict:
    with session_scope() as db:
        db.add(Feedback(company_id=get_settings().company_id, question=req.question[:4000], answer=req.answer[:8000], rating=req.rating, trace_id=req.trace_id))
    return {"ok": True}


@app.get("/api/copilot/examples")
def examples() -> list[dict]:
    return [
        {"label": "Cash vs revenue", "question": "Notre MRR augmente mais notre trésorerie se dégrade. Analyse la situation, identifie les raisons et recommande ce que nous devons faire."},
        {"label": "Churn risk", "question": "Which customers are most likely to cancel their subscription next month, and what factors contribute to this risk?"},
        {"label": "Runway", "question": "What is our current cash runway and how does it compare to the target in our business plan?"},
        {"label": "Startup label", "question": "Quelle est la durée de validité du label startup et quels sont ses avantages ?"},
        {"label": "Payment terms", "question": "Quel est le délai de paiement de nos factures et quelles sont les pénalités de retard ?"},
        {"label": "Pricing versions", "question": "Compare la grille tarifaire 2025 et la grille tarifaire 2026."},
        {"label": "Monthly report", "question": "Generate the monthly management report."},
    ]


# ---------------------------------------------------------------- customers
@app.get("/api/customers/churn")
def churn(top_n: int = 50, risk: str | None = None, expiring_within_days: int | None = None) -> dict:
    from cofoundr.tools.churn import predict_customer_churn

    try:
        out = predict_customer_churn(top_n=200, expiring_within_days=expiring_within_days)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    if risk:
        out["customers"] = [c for c in out["customers"] if c["risk_level"] == risk]
    out["customers"] = out["customers"][:top_n]
    return out


@app.get("/api/customers/segments")
def segments() -> dict:
    from cofoundr.tools.churn import score_customers

    df = score_customers()
    by = lambda col: df.groupby(col).agg(customers=("customer_id", "count"), mrr=("monthly_price", "sum"),  # noqa: E731
                                         avg_risk=("churn_probability", "mean")).round(3).reset_index().to_dict(orient="records")
    return {"by_plan": by("plan"), "by_industry": by("industry"), "by_city": by("city"),
            "risk_distribution": df.risk_level.value_counts().to_dict()}


@app.get("/api/customers/{customer_id}")
def customer_detail(customer_id: int) -> dict:
    eng = get_engine()
    p = {"c": get_settings().company_id, "id": customer_id}
    cust = pd.read_sql(text("select * from customers where company_id=:c and id=:id"), eng, params=p)
    if cust.empty:
        raise HTTPException(404, "customer not found")
    q = lambda sql: json.loads(pd.read_sql(text(sql), eng, params=p).to_json(orient="records", date_format="iso"))  # noqa: E731
    out = {"customer": q("select * from customers where company_id=:c and id=:id")[0],
           "subscriptions": q("select s.*, p.name as plan from subscriptions s join plans p on p.id=s.plan_id where s.company_id=:c and customer_id=:id order by start_date"),
           "invoices": q("select * from invoices where company_id=:c and customer_id=:id order by issue_date desc limit 24"),
           "usage": q("select month, sessions, active_users, feature_events from usage_events where company_id=:c and customer_id=:id order by month"),
           "tickets": q("select created_at, category, priority, resolution_days, satisfaction, text from support_tickets where company_id=:c and customer_id=:id order by created_at desc limit 20")}
    try:
        from cofoundr.tools.churn import predict_customer_churn

        out["churn"] = predict_customer_churn(top_n=1, customer_id=customer_id)["customers"][0]
    except Exception:  # noqa: BLE001
        out["churn"] = None
    return out


# ---------------------------------------------------------------- documents
@app.get("/api/documents")
def documents() -> list[dict]:
    from cofoundr.tools.documents import list_documents

    return list_documents()


@app.get("/api/documents/search")
def doc_search(q: str, collection: str | None = None, language: str | None = None, mode: str = "hybrid_rerank", top_k: int = 8) -> dict:
    from cofoundr.tools.documents import search_documents

    try:
        return search_documents(q, collection or None, language or None, None, top_k, mode)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc


@app.get("/api/documents/compare")
def doc_compare(a: str, b: str) -> dict:
    from cofoundr.tools.documents import compare_documents

    try:
        return compare_documents(a, b)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc


@app.get("/api/documents/{doc_id}")
def doc_detail(doc_id: str) -> dict:
    from cofoundr.rag.retriever import get_retriever

    chunks = get_retriever().document_text(doc_id)
    if not chunks:
        raise HTTPException(404, "document not found")
    return {"doc_id": doc_id, "title": chunks[0]["title"], "chunks": [{k: c[k] for k in ("chunk_id", "page", "text")} for c in chunks]}


@app.get("/api/documents/{doc_id}/file")
def doc_file(doc_id: str):
    from cofoundr.rag.index import load_manifests

    for row in load_manifests():
        if row["doc_id"] == doc_id:
            return FileResponse(row["path"], media_type="application/pdf" if row["path"].endswith(".pdf") else "text/plain")
    raise HTTPException(404, "document not found")


@app.post("/api/documents/upload")
async def upload(file: UploadFile = File(...), title: str = Form(""), collection: str = Form("internal")) -> dict:
    from cofoundr.rag.index import add_uploaded_document
    from cofoundr.rag.retriever import reload_retriever

    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in (".pdf", ".txt", ".md", ".docx"):
        raise HTTPException(400, "Only PDF, TXT, MD and DOCX files are accepted")
    if collection not in ("internal", "regulatory"):
        raise HTTPException(400, "collection must be internal or regulatory")
    dest_dir = get_settings().docs_dir / "uploads"
    dest_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in Path(file.filename).name)
    dest = dest_dir / safe
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        result = add_uploaded_document(dest, title or Path(safe).stem, collection)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    reload_retriever()
    return result


# ------------------------------------------------------------------ reports
@app.get("/api/reports/monthly")
def monthly_report(month: str | None = None) -> dict:
    from cofoundr.tools.business import generate_business_report

    try:
        return generate_business_report(month)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc


@app.get("/api/reports/months")
def report_months() -> list[str]:
    from cofoundr.tools.business import monthly_table

    return [str(m) for m in monthly_table().index[::-1]]


# -------------------------------------------------------------------- MLOps
def _read_result(name: str):
    p = get_settings().results_dir / name
    return json.loads(p.read_text()) if p.exists() else None


@app.get("/api/mlops")
def mlops() -> dict:
    from cofoundr.agents.service import read_traces
    from cofoundr.monitoring.tracking import recent_runs, registry_overview

    traces = read_traces()
    lat = [t["latency_s"] for t in traces]
    with session_scope() as db:
        audit = db.execute(select(ToolAudit.tool, func.count(), func.avg(ToolAudit.latency_ms),
                                  func.sum(case((ToolAudit.ok.is_(False), 1), else_=0))).group_by(ToolAudit.tool)).all()
        fb = db.execute(select(Feedback.rating, func.count()).group_by(Feedback.rating)).all()
    q = lambda xs, p: round(sorted(xs)[min(len(xs) - 1, int(p * len(xs)))], 2) if xs else None  # noqa: E731
    return {
        "registry": registry_overview(),
        "runs": recent_runs(25),
        "results": {k: _read_result(f"{k}.json") for k in ("churn_results", "retrieval_eval", "generation_eval", "agent_eval", "finetune_embeddings",
                                                           "finetune_reranker", "drift_report")},
        "observability": {
            "queries": len(traces), "latency_p50_s": q(lat, 0.5), "latency_p95_s": q(lat, 0.95),
            "median_latency_s": round(statistics.median(lat), 2) if lat else None,
            "total_cost_usd": round(sum(t["usage"]["cost_usd"] for t in traces), 4),
            "tokens": sum(t["usage"]["input_tokens"] + t["usage"]["output_tokens"] for t in traces),
            "verified_share": round(sum(1 for t in traces if t["verified"]) / len(traces), 3) if traces else None,
            "tool_error_rate": round(sum(t["tool_errors"] for t in traces) / max(sum(len(t["tools_called"]) for t in traces), 1), 3),
            "recent": traces[-15:][::-1],
            "langfuse": bool(get_settings().langfuse_public_key),
            "langsmith": langsmith_status(),
        },
        "tool_audit": [{"tool": t, "calls": int(n), "avg_latency_ms": round(float(a or 0), 1), "errors": int(e or 0)} for t, n, a, e in audit],
        "feedback": {("positive" if r == 1 else "negative"): int(n) for r, n in fb},
        "config": {"prompt_version": get_settings().prompt_version, "targets": get_settings().get("evaluation", "targets")},
        "pipeline": _pipeline_status(),
    }


def _pipeline_status() -> dict:
    """MLOps pipeline outputs (DVC stages, quality gate, production monitoring) for the MLOps page."""
    from cofoundr.pipeline.common import read_json

    return {"validation": read_json("reports/data_validation.json"), "metrics": read_json("reports/metrics.json"),
            "gate": read_json("reports/gate.json"), "train": read_json("reports/train_metrics.json"),
            "monitoring": read_json("reports/monitoring/latest_prod.json"), "last_flow": read_json("reports/last_training_flow.json")}


@app.post("/api/mlops/drift")
def run_drift() -> dict:
    from cofoundr.monitoring.drift import run as drift_run

    return drift_run()


@app.get("/api/tools")
def tools() -> list[dict]:
    from cofoundr.tools.registry import TOOLS

    return [{"name": t.name, "description": t.description, "tier": t.tier, "input_schema": t.schema.model_json_schema()} for t in TOOLS.values()]


# --------------------------------------------------- serve the built frontend
_dist = ROOT / "frontend" / "dist"
if _dist.exists():
    app.mount("/assets", StaticFiles(directory=_dist / "assets"), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):
        target = _dist / full_path
        if full_path and target.is_file():
            return FileResponse(target)
        return FileResponse(_dist / "index.html")
