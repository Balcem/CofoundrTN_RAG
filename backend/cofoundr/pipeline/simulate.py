"""Simulate a new labelled data batch (for the ingestion flow and the CT demo).

The batch is sampled from the latest renewals and stamped with the next month. With --drift the
usage collapses and churn rises (a competitor launch), which the monitoring detects.
Output: data/incoming/batch_<timestamp>.csv. Version it with `dvc add data/incoming`."""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from cofoundr.pipeline.common import params, path
from cofoundr.pipeline.ingest import RAW_COLUMNS


def make_batch(n: int = 300, drift: bool = False, seed: int | None = None) -> str:
    rng = np.random.default_rng(seed)
    raw = pd.read_csv(path(params()["data"]["raw_path"]))
    last = sorted(raw.ref_month.astype(str).unique())
    recent = raw[raw.ref_month.astype(str).isin(last[-6:])]
    b = recent.sample(n, replace=len(recent) < n, random_state=int(rng.integers(1e9)))[RAW_COLUMNS].copy()
    nxt = (pd.Period(last[-1], "M") + 1).strftime("%Y-%m")
    b["ref_month"] = nxt
    b["customer_id"] = b.customer_id.astype(int) + 100_000 + int(rng.integers(0, 1000)) * 1000
    b["activity_30d"] = (b.activity_30d * rng.lognormal(0, 0.15, n)).round(1)
    if drift:
        b["activity_30d"] = (b.activity_30d * rng.uniform(0.2, 0.6, n)).round(1)
        b["activity_trend"] = (b.activity_trend * rng.uniform(0.3, 0.7, n)).round(3)
        b["auto_renew"] = (rng.random(n) < 0.35).astype(int)
        b["is_churn"] = np.where(rng.random(n) < 0.35, 1, b.is_churn)
    out = path(params()["data"]["incoming_dir"]) / f"batch_{datetime.now():%Y%m%d_%H%M%S}{'_drift' if drift else ''}.csv"
    b.to_csv(out, index=False)
    return str(out)
