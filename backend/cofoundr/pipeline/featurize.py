"""Stage 3 - featurize: build the scale-free model features from the raw extract
(same definitions as cofoundr.ml.features, so the app, the pipeline and the serving API agree).

  price_pct      percentile of the monthly-equivalent price within the dataset
  activity_pct   percentile of last-month activity within the dataset
  activity_trend clipped to [0, features.activity_trend_clip]

Output: data/processed/features.csv"""
from __future__ import annotations

import pandas as pd

from cofoundr.pipeline.common import log, params, path


def build(raw: pd.DataFrame, clip: float = 3.0) -> pd.DataFrame:
    df = raw.copy()
    df["price_pct"] = df.monthly_price.rank(pct=True, method="average").fillna(0.0)
    df["activity_pct"] = df.activity_30d.rank(pct=True, method="average").fillna(0.0)
    df["activity_trend"] = df.activity_trend.clip(0, clip)
    df["auto_renew"] = df.auto_renew.astype(int)
    df["n_cancellations"] = df.n_cancellations.astype(int)
    df["discount_ratio"] = df.discount_ratio.clip(0, 1)
    df["is_churn"] = df.is_churn.astype(int)
    return df


def run() -> pd.DataFrame:
    p = params()
    raw = pd.read_csv(path(p["data"]["raw_path"]))
    df = build(raw, p["features"]["activity_trend_clip"])
    cols = ["customer_id", "ref_month", "batch", *p["features"]["list"], "is_churn"]
    out = path(p["features"]["output"])
    df[cols].to_csv(out, index=False)
    log.info("featurize: %d rows x %d features -> %s", len(df), len(p["features"]["list"]), out)
    return df[cols]


if __name__ == "__main__":
    run()
