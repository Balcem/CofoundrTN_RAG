"""Churn feature engineering for KKBox (real) and NexaFlow (synthetic).

The same scale-free feature set is built for both datasets so that a model
trained and evaluated on KKBox can be applied to NexaFlow customers:

  tenure_days      days since registration / signup
  price_pct        percentile of the monthly-equivalent price within the dataset
  auto_renew       1 if the current subscription renews automatically
  n_cancellations  explicit cancellations in previous periods
  activity_pct     percentile of the activity of the last month within the dataset
  activity_trend   activity of the last period / activity of the previous period(s)
  discount_ratio   1 - paid price / list price

Churn label (both datasets): no renewal within 30 days after expiry.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text

from cofoundr.config import get_settings
from cofoundr.db.session import get_engine

FEATURES = ["tenure_days", "price_pct", "auto_renew", "n_cancellations", "activity_pct", "activity_trend", "discount_ratio"]
FEATURE_LABELS = {
    "tenure_days": "customer tenure",
    "price_pct": "price level of the plan",
    "auto_renew": "auto-renewal setting",
    "n_cancellations": "past cancellation requests",
    "activity_pct": "product usage last month",
    "activity_trend": "usage trend (last month vs previous months)",
    "discount_ratio": "commercial discount",
}


def _pct(s: pd.Series) -> pd.Series:
    return s.rank(pct=True, method="average").fillna(0.0)


# --------------------------------------------------------------------- NexaFlow
def _load_nexaflow(company_id: str) -> dict[str, pd.DataFrame]:
    eng = get_engine()
    p = {"c": company_id}
    return {
        "subs": pd.read_sql(text("select * from subscriptions where company_id=:c"), eng, params=p, parse_dates=["start_date", "end_date"]),
        "cus": pd.read_sql(text("select * from customers where company_id=:c"), eng, params=p, parse_dates=["signup_date", "churn_date"]),
        "use": pd.read_sql(text("select customer_id, month, sessions from usage_events where company_id=:c"), eng, params=p, parse_dates=["month"]),
    }


def _activity(use: pd.DataFrame, customer_id: int, ref: pd.Timestamp) -> tuple[float, float]:
    u = use[(use.customer_id == customer_id) & (use.month <= ref)].sort_values("month").sessions.to_numpy()
    if len(u) == 0:
        return 0.0, 1.0
    last = float(u[-1])
    prev = u[-4:-1]
    trend = float(np.clip(last / (prev.mean() + 1e-6), 0, 3)) if len(prev) else 1.0
    return last, trend


def nexaflow_training_set(company_id: str | None = None) -> pd.DataFrame:
    """One row per renewal decision (end of a subscription term)."""
    company_id = company_id or get_settings().company_id
    d = _load_nexaflow(company_id)
    subs, cus, use = d["subs"], d["cus"].set_index("id"), d["use"]
    end_of_data = subs.end_date.max()
    data_end = pd.Timestamp(get_settings().get("synthetic_data", "end_date"))
    subs = subs.sort_values(["customer_id", "start_date"])
    rows = []
    by_customer_use = {cid: g for cid, g in use.groupby("customer_id")}
    for cid, g in subs.groupby("customer_id"):
        g = g.reset_index(drop=True)
        u = by_customer_use.get(cid, pd.DataFrame(columns=["customer_id", "month", "sessions"]))
        c = cus.loc[cid]
        for i, sub in g.iterrows():
            ref = sub.end_date
            if ref + pd.Timedelta(days=30) > data_end:  # label not observable yet
                continue
            last, trend = _activity(u, cid, ref)
            churn = pd.notna(c.churn_date) and c.churn_date == ref + pd.Timedelta(days=1)
            rows.append({
                "customer_id": cid, "ref_date": ref, "ref_month": ref.to_period("M").strftime("%Y-%m"),
                "tenure_days": (ref - c.signup_date).days,
                "monthly_price": sub.paid_price / (12 if sub.billing_cycle == "annual" else 1),
                "auto_renew": int(sub.auto_renew),
                "n_cancellations": int(g.loc[: i - 1, "is_cancel"].sum()) if i > 0 else 0,
                "activity_30d": last, "activity_trend": trend,
                "discount_ratio": float(1 - sub.paid_price / sub.list_price) if sub.list_price else 0.0,
                "is_churn": int(churn),
            })
    df = pd.DataFrame(rows)
    del end_of_data
    df["price_pct"] = _pct(df.monthly_price)
    df["activity_pct"] = _pct(df.activity_30d)
    return df


def nexaflow_scoring_set(company_id: str | None = None) -> pd.DataFrame:
    """Features of currently active customers, as of the last data date."""
    company_id = company_id or get_settings().company_id
    d = _load_nexaflow(company_id)
    subs, cus, use = d["subs"], d["cus"], d["use"]
    data_end = pd.Timestamp(get_settings().get("synthetic_data", "end_date"))
    active = cus[cus.status == "active"].set_index("id")
    rows = []
    for cid, g in subs[subs.customer_id.isin(active.index)].sort_values("start_date").groupby("customer_id"):
        cur = g.iloc[-1]
        c = active.loc[cid]
        last, trend = _activity(use[use.customer_id == cid], cid, data_end)
        rows.append({
            "customer_id": cid, "name": c["name"], "industry": c.industry, "city": c.city, "size_band": c.size_band,
            "plan_id": int(cur.plan_id), "billing_cycle": cur.billing_cycle, "expiry_date": cur.end_date.date().isoformat(),
            "days_to_expiry": int((cur.end_date - data_end).days),
            "tenure_days": (data_end - c.signup_date).days,
            "monthly_price": cur.paid_price / (12 if cur.billing_cycle == "annual" else 1),
            "auto_renew": int(cur.auto_renew), "cancellation_requested": int(cur.is_cancel),
            "n_cancellations": int(g.iloc[:-1].is_cancel.sum()), "activity_30d": last, "activity_trend": trend,
            "discount_ratio": float(1 - cur.paid_price / cur.list_price) if cur.list_price else 0.0,
        })
    df = pd.DataFrame(rows)
    df["price_pct"] = _pct(df.monthly_price)
    df["activity_pct"] = _pct(df.activity_30d)
    return df


# ------------------------------------------------------------------------ KKBox
def kkbox_dir() -> Path:
    return get_settings().data_dir / "kkbox"


def kkbox_available() -> bool:
    d = kkbox_dir()
    return all((d / f).exists() for f in ("train_v2.csv", "transactions_v2.csv", "members_v3.csv"))


def kkbox_training_set(sample_users: int | None = 300_000, seed: int = 42) -> pd.DataFrame:
    """Build features for users whose membership expires in March 2017 (train_v2 labels)."""
    d = kkbox_dir()
    ref = pd.Timestamp("2017-03-31")
    labels = pd.read_csv(d / "train_v2.csv")
    if sample_users and len(labels) > sample_users:
        labels = labels.sample(sample_users, random_state=seed)
    users = set(labels.msno)

    tx = pd.read_csv(d / "transactions_v2.csv", parse_dates=["transaction_date", "membership_expire_date"], date_format="%Y%m%d")
    tx = tx[tx.msno.isin(users)].sort_values(["msno", "transaction_date"])
    last = tx.groupby("msno").tail(1).set_index("msno")
    cancels = tx.groupby("msno").is_cancel.sum() - last.is_cancel

    mem = pd.read_csv(d / "members_v3.csv", usecols=["msno", "registration_init_time"])
    mem = mem[mem.msno.isin(users)].set_index("msno")
    mem["registration"] = pd.to_datetime(mem.registration_init_time.astype(str), format="%Y%m%d", errors="coerce")

    secs_total: dict[str, float] = {}
    secs_h1: dict[str, float] = {}
    logs = d / "user_logs_v2.csv"
    if logs.exists():
        for chunk in pd.read_csv(logs, usecols=["msno", "date", "total_secs"], chunksize=2_000_000):
            chunk = chunk[chunk.msno.isin(users)]
            chunk["total_secs"] = chunk.total_secs.clip(lower=0, upper=86400)
            for k, v in chunk.groupby("msno").total_secs.sum().items():
                secs_total[k] = secs_total.get(k, 0.0) + float(v)
            h1 = chunk[chunk["date"] < 20170316]
            for k, v in h1.groupby("msno").total_secs.sum().items():
                secs_h1[k] = secs_h1.get(k, 0.0) + float(v)

    df = labels.set_index("msno").join(last[["payment_plan_days", "plan_list_price", "actual_amount_paid", "is_auto_renew"]], how="inner")
    df = df.join(mem[["registration"]], how="left")
    df["tenure_days"] = (ref - df.registration).dt.days.fillna(0).clip(lower=0)
    df["monthly_price"] = (df.actual_amount_paid / df.payment_plan_days.replace(0, np.nan) * 30).fillna(0)
    df["auto_renew"] = df.is_auto_renew.astype(int)
    df["n_cancellations"] = cancels.reindex(df.index).fillna(0).astype(int)
    df["activity_30d"] = pd.Series(secs_total).reindex(df.index).fillna(0.0)
    h1 = pd.Series(secs_h1).reindex(df.index).fillna(0.0)
    df["activity_trend"] = np.clip((df.activity_30d - h1) / (h1 + 1e-6), 0, 3)
    df.loc[df.activity_30d == 0, "activity_trend"] = 0.0
    df["discount_ratio"] = np.clip(1 - df.actual_amount_paid / df.plan_list_price.replace(0, np.nan), 0, 1).fillna(0)
    df["price_pct"] = _pct(df.monthly_price)
    df["activity_pct"] = _pct(df.activity_30d)
    df = df.rename(columns={"is_churn": "is_churn"}).reset_index()
    df["ref_month"] = "2017-03"
    return df


def describe_factor(name: str, value: float, contribution: float) -> str:
    direction = "increases" if contribution > 0 else "reduces"
    if name == "activity_trend" and abs(value - 1.0) < 1e-9:
        v = "not enough usage history yet (recent or annual customer)"
    elif name == "activity_trend":
        v = f"usage at {value:.0%} of the previous months"
    elif name == "activity_pct":
        v = f"usage in the {value:.0%} percentile"
    elif name == "auto_renew":
        v = "auto-renewal enabled" if value >= 0.5 else "auto-renewal disabled"
    elif name == "tenure_days":
        v = f"{int(value)} days of tenure"
    elif name == "discount_ratio":
        v = f"{value:.0%} discount"
    elif name == "price_pct":
        v = f"price in the {value:.0%} percentile"
    else:
        v = f"{int(value)} past cancellation(s)"
    return f"{FEATURE_LABELS[name]}: {v} ({direction} risk)"


def today() -> date:
    return pd.Timestamp(get_settings().get("synthetic_data", "end_date")).date()
