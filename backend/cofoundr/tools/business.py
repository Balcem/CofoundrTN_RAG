"""Deterministic business analytics (the LLM never computes numbers itself).

All functions read the operational database with fixed, read-only queries,
filtered by company_id.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from sqlalchemy import text

from cofoundr.config import get_settings
from cofoundr.db.session import get_engine

AVAILABLE_METRICS = {
    "mrr": "Monthly recurring revenue (TND, monthly equivalent of active subscriptions)",
    "arr": "Annual recurring revenue = 12 x MRR (TND)",
    "revenue": "Cash collected from customers during the month (TND)",
    "billed": "Amount invoiced during the month (TND, excl. VAT)",
    "expenses": "Total operating expenses (TND)",
    "net_burn": "Expenses minus cash collected (TND, positive = burning cash)",
    "active_customers": "Customers with an active subscription",
    "new_customers": "Customers who signed up during the month",
    "churned_customers": "Customers who did not renew within 30 days of expiry",
    "churn_rate": "Churned customers / active customers (%)",
    "late_invoice_rate": "Share of invoices issued in the month that were paid late or are unpaid (%)",
    "arpa": "Average revenue per account = MRR / active customers (TND)",
    "infrastructure_cost": "Cloud and hosting expenses (TND)",
    "salaries_cost": "Payroll including employer social contributions (TND)",
}


@dataclass
class _Cache:
    loaded_at: float = 0.0
    frames: dict | None = None


_cache = _Cache()


def _load(company_id: str) -> dict[str, pd.DataFrame]:
    if _cache.frames is not None and time.time() - _cache.loaded_at < 300 and _cache.frames.get("_company") == company_id:
        return _cache.frames
    eng = get_engine()
    p = {"c": company_id}
    q = lambda sql, dates: pd.read_sql(text(sql), eng, params=p, parse_dates=dates)  # noqa: E731
    frames = {
        "company": q("select * from companies where id=:c", ["opening_date"]),
        "funding": q("select * from funding_rounds where company_id=:c", ["round_date"]),
        "subs": q("select * from subscriptions where company_id=:c", ["start_date", "end_date"]),
        "customers": q("select * from customers where company_id=:c", ["signup_date", "churn_date"]),
        "invoices": q("select * from invoices where company_id=:c", ["issue_date", "due_date"]),
        "payments": q("select * from payments where company_id=:c", ["payment_date"]),
        "expenses": q("select * from expenses where company_id=:c", ["expense_date"]),
    }
    frames["_company"] = company_id
    _cache.frames, _cache.loaded_at = frames, time.time()
    return frames


def clear_cache() -> None:
    _cache.frames = None


def _validate_month(value: str | None, name: str) -> pd.Period | None:
    if value in (None, ""):
        return None
    if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", str(value)):
        raise ValueError(f"{name} must be formatted YYYY-MM, got {value!r}")
    try:
        return pd.Period(value, freq="M")
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"{name} must be formatted YYYY-MM, got {value!r}") from exc


def monthly_table(company_id: str | None = None) -> pd.DataFrame:
    company_id = company_id or get_settings().company_id
    f = _load(company_id)
    inv, pay, exp, subs, cus = f["invoices"], f["payments"], f["expenses"], f["subs"], f["customers"]
    if inv.empty:
        raise ValueError(f"No data for company {company_id!r}")
    start = min(inv.issue_date.min(), exp.expense_date.min()).to_period("M")
    end = max(inv.issue_date.max(), exp.expense_date.max()).to_period("M")
    months = pd.period_range(start, end, freq="M")
    df = pd.DataFrame(index=months)
    df.index.name = "month"
    df["revenue"] = pay.groupby(pay.payment_date.dt.to_period("M")).amount.sum()
    df["billed"] = inv.groupby(inv.issue_date.dt.to_period("M")).amount.sum()
    df["expenses"] = exp.groupby(exp.expense_date.dt.to_period("M")).amount.sum()
    for cat in ("infrastructure", "salaries"):
        e = exp[exp.category == cat]
        df[f"{cat}_cost"] = e.groupby(e.expense_date.dt.to_period("M")).amount.sum()
    late = inv[inv.status != "pending"].assign(late=lambda d: d.status.isin(["late", "unpaid"]))
    df["late_invoice_rate"] = late.groupby(late.issue_date.dt.to_period("M")).late.mean() * 100
    df["new_customers"] = cus.groupby(cus.signup_date.dt.to_period("M")).size()
    df["churned_customers"] = cus.groupby(cus.churn_date.dt.to_period("M")).size()
    monthly_equiv = subs.paid_price / subs.billing_cycle.map({"monthly": 1, "annual": 12})
    mrr, active = [], []
    for p in months:
        m_start, m_end = p.start_time, p.end_time
        mask = (subs.start_date <= m_end) & (subs.end_date >= m_start)
        mrr.append(float(monthly_equiv[mask].sum()))
        active.append(int(subs.loc[mask, "customer_id"].nunique()))
    df["mrr"] = mrr
    df["active_customers"] = active
    df = df.fillna(0.0)
    df["arr"] = df.mrr * 12
    df["net_burn"] = df.expenses - df.revenue
    df["churn_rate"] = np.where(df.active_customers > 0, df.churned_customers / df.active_customers * 100, 0.0)
    df["arpa"] = np.where(df.active_customers > 0, df.mrr / df.active_customers, 0.0)
    return df.round(2)


def get_business_metrics(metrics: list[str] | None = None, start_month: str | None = None, end_month: str | None = None,
                         company_id: str | None = None) -> dict:
    """Return monthly KPIs for a period, with a summary of the last month vs the previous one."""
    metrics = metrics or ["mrr", "revenue", "expenses", "net_burn", "active_customers", "churn_rate", "late_invoice_rate"]
    unknown = [m for m in metrics if m not in AVAILABLE_METRICS]
    if unknown:
        raise ValueError(f"Unknown metrics {unknown}. Available: {sorted(AVAILABLE_METRICS)}")
    df = monthly_table(company_id)
    s, e = _validate_month(start_month, "start_month"), _validate_month(end_month, "end_month")
    if s is not None:
        df = df[df.index >= s]
    if e is not None:
        df = df[df.index <= e]
    if df.empty:
        raise ValueError("No data in the requested period")
    if s is None and e is None:
        df = df.tail(6)
    table = df[metrics]
    last, prev = table.iloc[-1], table.iloc[-2] if len(table) > 1 else table.iloc[-1]
    summary = {}
    for m in metrics:
        change = None if prev[m] == 0 else round((last[m] - prev[m]) / abs(prev[m]) * 100, 1)
        summary[m] = {"last": round(float(last[m]), 2), "previous": round(float(prev[m]), 2), "change_pct": change,
                      "period_total": round(float(table[m].sum()), 2), "period_avg": round(float(table[m].mean()), 2)}
    return {
        "company_id": company_id or get_settings().company_id,
        "currency": "TND",
        "period": {"start": str(table.index[0]), "end": str(table.index[-1])},
        "definitions": {m: AVAILABLE_METRICS[m] for m in metrics},
        "monthly": [{"month": str(idx), **{m: round(float(v), 2) for m, v in row.items()}} for idx, row in table.iterrows()],
        "summary": summary,
    }


def calculate_cash_runway(window_months: int = 3, as_of_month: str | None = None, company_id: str | None = None) -> dict:
    """Cash balance, average net burn over the last N months and runway in months."""
    if not 1 <= int(window_months) <= 12:
        raise ValueError("window_months must be between 1 and 12")
    company_id = company_id or get_settings().company_id
    f = _load(company_id)
    df = monthly_table(company_id)
    as_of = _validate_month(as_of_month, "as_of_month") or df.index[-1]
    df = df[df.index <= as_of]
    opening = float(f["company"].opening_cash.iloc[0])
    fund = f["funding"]
    funding_total = float(fund[fund.round_date.dt.to_period("M") <= as_of].amount.sum()) if not fund.empty else 0.0
    cash = opening + funding_total + float(df.revenue.sum()) - float(df.expenses.sum())
    recent = df.tail(int(window_months))
    avg_burn = float(recent.net_burn.mean())
    runway = None if avg_burn <= 0 else round(cash / avg_burn, 1)
    if runway is None:
        status = "cash-flow positive"
    elif runway < 6:
        status = "critical (< 6 months)"
    elif runway < 12:
        status = "below target (< 12 months)"
    else:
        status = "healthy (>= 12 months)"
    return {
        "company_id": company_id, "currency": "TND", "as_of": str(as_of),
        "cash_balance": round(cash, 2), "opening_cash": opening, "funding_received": funding_total,
        "window_months": int(window_months),
        "monthly_net_burn": [{"month": str(i), "net_burn": round(float(v), 2)} for i, v in recent.net_burn.items()],
        "avg_monthly_net_burn": round(avg_burn, 2),
        "avg_monthly_revenue": round(float(recent.revenue.mean()), 2),
        "avg_monthly_expenses": round(float(recent.expenses.mean()), 2),
        "runway_months": runway, "status": status,
        "formula": "runway = cash_balance / average monthly net burn over the window",
    }


def late_invoices_summary(company_id: str | None = None, months: int = 3) -> dict:
    company_id = company_id or get_settings().company_id
    f = _load(company_id)
    inv, cus = f["invoices"], f["customers"]
    last = inv.issue_date.max().to_period("M")
    recent = inv[inv.issue_date.dt.to_period("M") > last - months]
    bad = recent[recent.status.isin(["late", "unpaid"])].merge(cus[["id", "name"]], left_on="customer_id", right_on="id", suffixes=("", "_c"))
    top = bad.groupby("name").amount.sum().sort_values(ascending=False).head(5)
    return {"months": months, "late_or_unpaid_invoices": int(len(bad)), "amount": round(float(bad.amount.sum()), 2),
            "share_pct": round(len(bad) / max(int((recent.status != "pending").sum()), 1) * 100, 1),
            "pending_not_yet_due": int((recent.status == "pending").sum()),
            "top_customers": [{"customer": k, "amount": round(float(v), 2)} for k, v in top.items()]}


def expense_breakdown(company_id: str | None = None, months: int = 3) -> dict:
    company_id = company_id or get_settings().company_id
    exp = _load(company_id)["expenses"]
    last = exp.expense_date.max().to_period("M")
    cur = exp[exp.expense_date.dt.to_period("M") > last - months]
    prev = exp[(exp.expense_date.dt.to_period("M") <= last - months) & (exp.expense_date.dt.to_period("M") > last - 2 * months)]
    a, b = cur.groupby("category").amount.sum(), prev.groupby("category").amount.sum()
    rows = []
    for cat in sorted(set(a.index) | set(b.index)):
        ca, cb = float(a.get(cat, 0)), float(b.get(cat, 0))
        rows.append({"category": cat, "current": round(ca, 2), "previous": round(cb, 2),
                     "change_pct": None if cb == 0 else round((ca - cb) / cb * 100, 1)})
    return {"months": months, "categories": rows}


def generate_business_report(month: str | None = None, company_id: str | None = None) -> dict:
    """Structured monthly management report combining KPIs, runway, collections and costs."""
    df = monthly_table(company_id)
    target = _validate_month(month, "month") or df.index[-1]
    start = str(target - 2)
    metrics = get_business_metrics(["mrr", "revenue", "expenses", "net_burn", "active_customers", "churn_rate", "late_invoice_rate"],
                                   start, str(target), company_id)
    runway = calculate_cash_runway(3, str(target), company_id)
    late = late_invoices_summary(company_id)
    costs = expense_breakdown(company_id)
    risks = []
    if runway["runway_months"] is not None and runway["runway_months"] < 12:
        risks.append(f"Runway of {runway['runway_months']} months is below the 12-month target of the business plan.")
    late_avg = metrics["summary"]["late_invoice_rate"]["period_avg"]
    if late_avg > 15:
        risks.append(f"Average late invoice rate of {late_avg}% over the last 3 months exceeds the 15% objective.")
    if metrics["summary"]["churn_rate"]["last"] > 3:
        risks.append(f"Monthly churn of {metrics['summary']['churn_rate']['last']}% exceeds the 3% objective.")
    infra = next((c for c in costs["categories"] if c["category"] == "infrastructure"), None)
    if infra and infra["change_pct"] and infra["change_pct"] > 20:
        risks.append(f"Infrastructure costs changed by {infra['change_pct']}% versus the previous quarter.")
    return {"month": str(target), "kpis": metrics, "runway": runway, "collections": late, "costs": costs, "risks": risks}


def today_month(company_id: str | None = None) -> str:
    return str(monthly_table(company_id).index[-1])


def as_date(period: str) -> date:
    return pd.Period(period, freq="M").start_time.date()
