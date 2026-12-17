import pytest
from pydantic import ValidationError

from cofoundr.tools.business import calculate_cash_runway, get_business_metrics, monthly_table
from cofoundr.tools.registry import TOOLS, run_tool


def test_metrics_are_consistent():
    df = monthly_table()
    assert ((df.arr - df.mrr * 12).abs() < 0.1).all()
    assert ((df.net_burn - (df.expenses - df.revenue)).abs() < 0.02).all()
    out = get_business_metrics(["mrr", "expenses"], "2026-01", "2026-06")
    assert out["period"] == {"start": "2026-01", "end": "2026-06"}
    assert len(out["monthly"]) == 6


def test_runway_formula():
    r = calculate_cash_runway(3)
    if r["runway_months"] is not None:
        assert abs(r["runway_months"] - r["cash_balance"] / r["avg_monthly_net_burn"]) < 0.06


def test_input_validation():
    with pytest.raises(ValidationError):
        run_tool("get_business_metrics", metrics=["not_a_metric"])
    with pytest.raises(ValidationError):
        run_tool("calculate_cash_runway", window_months=50)
    with pytest.raises(ValueError):
        get_business_metrics(start_month="2026/01")


def test_all_must_tools_run():
    assert {"get_business_metrics", "calculate_cash_runway", "predict_customer_churn", "search_documents"} <= set(TOOLS)
    churn = run_tool("predict_customer_churn", top_n=5)
    assert len(churn["customers"]) == 5
    probs = [c["churn_probability"] for c in churn["customers"]]
    assert probs == sorted(probs, reverse=True)
    docs = run_tool("search_documents", query="délai de paiement", collection="internal")
    assert docs["results"] and docs["results"][0]["citation"].startswith("[1]")


def test_compare_documents_detects_price_change():
    r = run_tool("compare_documents", doc_id_a="nf_pricing_grid_2025", doc_id_b="nf_pricing_grid_2026")
    flat = " ".join(" ".join(c["after"] for c in r["changes"]))
    assert "299 TND" in flat.replace(" ", " ") or any("299" in str(n["after"]) for n in r["numeric_changes"])
