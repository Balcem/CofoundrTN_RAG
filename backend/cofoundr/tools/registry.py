"""Single registry of business tools, shared by the MCP server, the agents and the API.

Each tool has a pydantic input schema (validation), a description, and is
audited (inputs, latency, success) in the tool_audit table.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from cofoundr.config import get_settings
from cofoundr.tools.business import AVAILABLE_METRICS, calculate_cash_runway, generate_business_report, get_business_metrics
from cofoundr.tools.churn import predict_customer_churn
from cofoundr.tools.documents import compare_documents, search_documents

MetricName = Literal[tuple(AVAILABLE_METRICS)]  # type: ignore[valid-type]


class MetricsInput(BaseModel):
    metrics: list[MetricName] | None = Field(None, description="KPIs to return. Default: mrr, revenue, expenses, net_burn, active_customers, churn_rate, late_invoice_rate")
    start_month: str | None = Field(None, description="First month YYYY-MM (default: last 6 months)")
    end_month: str | None = Field(None, description="Last month YYYY-MM")


class RunwayInput(BaseModel):
    window_months: int = Field(3, ge=1, le=12, description="Number of recent months used to average the net burn")
    as_of_month: str | None = Field(None, description="Month YYYY-MM (default: latest month)")


class ChurnInput(BaseModel):
    top_n: int = Field(10, ge=1, le=200, description="Number of customers to return, sorted by churn probability")
    customer_id: int | None = Field(None, description="Restrict to one customer")
    min_probability: float = Field(0.0, ge=0, le=1)
    expiring_within_days: int | None = Field(None, ge=0, le=400, description="Only customers whose subscription expires within N days")


class SearchInput(BaseModel):
    query: str = Field(..., min_length=1, max_length=500, description="Question or keywords")
    collection: Literal["regulatory", "internal"] | None = Field(None, description="'regulatory' = official Tunisian texts, 'internal' = company documents")
    language: Literal["fr", "en", "ar"] | None = None
    doc_type: str | None = Field(None, description="law, decree, circular, policy, contract, pricing, memo, financial_report, business_plan, playbook, report, guide")
    top_k: int = Field(5, ge=1, le=20)


class CompareInput(BaseModel):
    doc_id_a: str = Field(..., description="Identifier of the first (older) document")
    doc_id_b: str = Field(..., description="Identifier of the second (newer) document")


class ReportInput(BaseModel):
    month: str | None = Field(None, description="Month YYYY-MM (default: latest month)")


@dataclass
class Tool:
    name: str
    description: str
    schema: type[BaseModel]
    fn: Callable[..., dict]
    tier: str

    def run(self, **kwargs: Any) -> dict:
        args = self.schema(**kwargs).model_dump(exclude_none=True)
        start = time.perf_counter()
        ok = True
        try:
            return self.fn(**args)
        except Exception:
            ok = False
            raise
        finally:
            _audit(self.name, args, (time.perf_counter() - start) * 1000, ok)


def _audit(tool: str, args: dict, latency_ms: float, ok: bool) -> None:
    try:
        from cofoundr.db.models import ToolAudit
        from cofoundr.db.session import session_scope

        with session_scope() as db:
            db.add(ToolAudit(company_id=get_settings().company_id, tool=tool, inputs=json.dumps(args, default=str)[:2000],
                             latency_ms=round(latency_ms, 1), ok=ok))
    except Exception:  # noqa: BLE001  (auditing must never break a tool call)
        pass


TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("get_business_metrics", "Retrieve monthly business KPIs (MRR, ARR, revenue, expenses, net burn, customers, churn rate, late invoices...) "
         "computed deterministically from the database, with a last-month vs previous-month summary.", MetricsInput, get_business_metrics, "must"),
    Tool("calculate_cash_runway", "Compute cash balance, average monthly net burn and estimated runway in months.", RunwayInput, calculate_cash_runway, "must"),
    Tool("predict_customer_churn", "Return active customers ranked by churn probability with the main contributing factors (SHAP).", ChurnInput,
         predict_customer_churn, "must"),
    Tool("search_documents", "Hybrid search over the knowledge base: official Tunisian regulation (Startup Act, BCT circulars, laws) and "
         "internal company documents (policies, contracts, pricing, reports). Returns passages with citations.", SearchInput, search_documents, "must"),
    Tool("compare_documents", "Compare two documents or two versions of a document and list the changes (including numbers).", CompareInput,
         compare_documents, "should"),
    Tool("generate_business_report", "Generate a structured monthly management report: KPIs, runway, collections, costs and risks.", ReportInput,
         generate_business_report, "should"),
]}


def run_tool(name: str, **kwargs: Any) -> dict:
    if name not in TOOLS:
        raise KeyError(f"Unknown tool {name}")
    return TOOLS[name].run(**kwargs)
