"""Stage 4 - split: train / test split without leakage.
temporal (default for NexaFlow): the last `test_months` months are the test set, so the model is
evaluated on renewals that happen after everything it was trained on. stratified (KKBox): 80/20 by user.

Outputs: data/processed/train.csv, data/processed/test.csv"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from cofoundr.pipeline.common import log, params, path


def split(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    if cfg["strategy"] == "temporal":
        months = sorted(df.ref_month.astype(str).unique())
        cutoff = months[-cfg["test_months"]]
        return df[df.ref_month.astype(str) < cutoff], df[df.ref_month.astype(str) >= cutoff]
    tr, te = train_test_split(df, test_size=cfg["test_size"], stratify=df.is_churn, random_state=cfg["seed"])
    return tr, te


def run() -> tuple[pd.DataFrame, pd.DataFrame]:
    p = params()
    df = pd.read_csv(path(p["features"]["output"]))
    tr, te = split(df, p["split"])
    tr.to_csv(path("data/processed/train.csv"), index=False)
    te.to_csv(path("data/processed/test.csv"), index=False)
    log.info("split (%s): train=%d (churn %.3f)  test=%d (churn %.3f)", p["split"]["strategy"], len(tr), tr.is_churn.mean(), len(te), te.is_churn.mean())
    return tr, te


if __name__ == "__main__":
    run()
