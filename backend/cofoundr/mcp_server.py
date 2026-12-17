"""MCP server exposing CofoundrTN business tools.

Run (stdio, for Claude Desktop / MCP Inspector):
    python -m cofoundr.mcp_server
Run (streamable HTTP on port 8765):
    python -m cofoundr.mcp_server --http

Every tool is read-only, validates its inputs and is audited.
"""
from __future__ import annotations

import argparse
import json
from typing import Literal

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from cofoundr.config import env
from cofoundr.tools.registry import run_tool

mcp = FastMCP("cofoundrtn", instructions="Business intelligence tools for NexaFlow Tunisia (amounts in TND). "
              "Numbers returned by tools are authoritative; do not recompute them.")


def _call(name: str, **kwargs) -> str:
    return json.dumps(run_tool(name, **{k: v for k, v in kwargs.items() if v is not None}), ensure_ascii=False, default=str)


@mcp.tool()
def get_business_metrics(metrics: list[str] | None = None, start_month: str | None = None, end_month: str | None = None) -> str:
    """Retrieve monthly business KPIs (mrr, arr, revenue, billed, expenses, net_burn, active_customers, new_customers,
    churned_customers, churn_rate, late_invoice_rate, arpa, infrastructure_cost, salaries_cost). Months are YYYY-MM."""
    return _call("get_business_metrics", metrics=metrics, start_month=start_month, end_month=end_month)


@mcp.tool()
def calculate_cash_runway(window_months: int = 3, as_of_month: str | None = None) -> str:
    """Cash balance, average monthly net burn over the last N months and runway in months."""
    return _call("calculate_cash_runway", window_months=window_months, as_of_month=as_of_month)


@mcp.tool()
def predict_customer_churn(top_n: int = 10, customer_id: int | None = None, min_probability: float = 0.0,
                           expiring_within_days: int | None = None) -> str:
    """Active customers ranked by churn probability, with the main contributing factors."""
    return _call("predict_customer_churn", top_n=top_n, customer_id=customer_id, min_probability=min_probability,
                 expiring_within_days=expiring_within_days)


@mcp.tool()
def search_documents(query: str, collection: Literal["regulatory", "internal"] | None = None, language: Literal["fr", "en", "ar"] | None = None,
                     doc_type: str | None = None, top_k: int = 5) -> str:
    """Hybrid search over official Tunisian regulation and internal company documents. Returns passages with citations."""
    return _call("search_documents", query=query, collection=collection, language=language, doc_type=doc_type, top_k=top_k)


@mcp.tool()
def compare_documents(doc_id_a: str, doc_id_b: str) -> str:
    """Compare two documents (e.g. nf_pricing_grid_2025 vs nf_pricing_grid_2026) and list changes."""
    return _call("compare_documents", doc_id_a=doc_id_a, doc_id_b=doc_id_b)


@mcp.tool()
def generate_business_report(month: str | None = None) -> str:
    """Structured monthly management report: KPIs, runway, collections, costs and risks."""
    return _call("generate_business_report", month=month)


DEFAULT_ALLOWED_HOSTS = ["localhost", "127.0.0.1", "mcp"]  # "mcp" = the service name in docker-compose


def transport_security() -> TransportSecuritySettings:
    """DNS-rebinding protection of the HTTP transport, with the hosts this deployment is reached by.

    FastMCP enables the protection with only localhost allowed, so in Docker every call from the API
    (Host: mcp:8765) was rejected with 421 Misdirected Request. Extra hosts: MCP_ALLOWED_HOSTS=host1,host2
    (names without port; any port is accepted)."""
    names = DEFAULT_ALLOWED_HOSTS + [h.strip() for h in env("MCP_ALLOWED_HOSTS", "").split(",") if h.strip()]
    hosts = [h for n in names for h in (n, f"{n}:*")]
    origins = [o for n in names for o in (f"http://{n}", f"http://{n}:*", f"https://{n}", f"https://{n}:*")]
    return TransportSecuritySettings(enable_dns_rebinding_protection=True, allowed_hosts=hosts, allowed_origins=origins)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--http", action="store_true", help="serve over streamable HTTP instead of stdio")
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    if a.http:
        mcp.settings.host = "0.0.0.0"
        mcp.settings.port = a.port
        mcp.settings.transport_security = transport_security()
        mcp.run(transport="streamable-http")
    else:
        mcp.run()


if __name__ == "__main__":
    main()
