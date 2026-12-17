"""Data-drift monitoring of the churn model inputs (proposal §14.7).

Compares the distribution of the raw usage/billing signals of recent months
(current window) with the reference window used to train the model, using the
Population Stability Index (PSI) and the two-sample Kolmogorov-Smirnov test.
If Evidently is installed, an HTML report is also produced.
The synthetic data contains a deliberate usage shift (new mobile app) from the
month configured in synthetic_data.scenarios.drift_from.

Usage:  python -m cofoundr.monitoring.drift
"""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sqlalchemy import text

from cofoundr.config import get_settings
from cofoundr.db.session import get_engine

SIGNALS = ["sessions", "feature_events", "active_users", "events_per_session", "invoice_days_late"]


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) < 10 or len(cur) < 10:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def load_signals() -> pd.DataFrame:
    eng = get_engine()
    p = {"c": get_settings().company_id}
    use = pd.read_sql(text("select customer_id, month, sessions, feature_events, active_users from usage_events where company_id=:c"), eng, params=p, parse_dates=["month"])
    use["events_per_session"] = use.feature_events / use.sessions.replace(0, np.nan)
    pay = pd.read_sql(text("select p.payment_date, p.days_late from payments p where p.company_id=:c"), eng, params=p, parse_dates=["payment_date"])
    pay["month"] = pay.payment_date.dt.to_period("M").dt.to_timestamp()
    pay = pay.rename(columns={"days_late": "invoice_days_late"})[["month", "invoice_days_late"]]
    # one row per customer-month (usage) or per payment (billing): signals are compared on their own rows
    return pd.concat([use, pay], ignore_index=True)


def run(current_months: int = 3, reference_months: int = 6) -> dict:
    s = get_settings()
    cfg = s.get("monitoring")
    df = load_signals()
    months = sorted(df.dropna(subset=['sessions']).month.unique())
    cur_m, ref_m = months[-current_months:], months[-(current_months + reference_months):-current_months]
    cur, ref = df[df.month.isin(cur_m)], df[df.month.isin(ref_m)]
    rows = []
    for sig in SIGNALS:
        a, b = ref[sig].to_numpy(dtype=float), cur[sig].to_numpy(dtype=float)
        value = psi(a, b)
        ks = ks_2samp(a[~np.isnan(a)], b[~np.isnan(b)]) if len(a) and len(b) else None
        drift = (value > cfg["psi_threshold"]) or (ks is not None and ks.pvalue < cfg["ks_pvalue"] and value > cfg["psi_threshold"] / 2)
        rows.append({"signal": sig, "psi": round(value, 4), "ks_statistic": round(float(ks.statistic), 4) if ks else None,
                     "ks_pvalue": float(f"{ks.pvalue:.3g}") if ks else None, "reference_mean": round(float(np.nanmean(a)), 3),
                     "current_mean": round(float(np.nanmean(b)), 3), "drift": bool(drift)})
    drifted = [r["signal"] for r in rows if r["drift"]]
    report = {
        "generated_at": datetime.utcnow().isoformat(timespec="seconds"),
        "reference_window": [str(pd.Timestamp(ref_m[0]).date()), str(pd.Timestamp(ref_m[-1]).date())],
        "current_window": [str(pd.Timestamp(cur_m[0]).date()), str(pd.Timestamp(cur_m[-1]).date())],
        "thresholds": {"psi": cfg["psi_threshold"], "ks_pvalue": cfg["ks_pvalue"]},
        "signals": rows, "drift_detected": bool(drifted), "drifted_signals": drifted,
        "action": ("Retraining recommended: re-run `make train` and promote only if the challenger beats the champion on the frozen test set."
                   if drifted else "No action needed."),
    }
    try:  # optional Evidently HTML report
        from evidently import Report
        from evidently.presets import DataDriftPreset

        snap = Report([DataDriftPreset()]).run(reference_data=ref[SIGNALS], current_data=cur[SIGNALS])
        out = s.results_dir / "drift_report.html"
        snap.save_html(str(out))
        report["evidently_html"] = str(out)
    except Exception:  # noqa: BLE001
        pass
    (s.results_dir / "drift_report.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    r = run()
    print(f"Drift detected: {r['drift_detected']} {r['drifted_signals']}")
    for row in r["signals"]:
        print(f"  {row['signal']:<20} PSI={row['psi']:<8} KS p={row['ks_pvalue']}  {'DRIFT' if row['drift'] else ''}")


if __name__ == "__main__":
    main()
