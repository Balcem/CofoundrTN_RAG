"""Stage 2 - validate: data-quality checks on the raw extract. The stage fails (non-zero exit)
when a blocking check fails, which stops `dvc repro` and the Prefect flow before training.

Output: reports/data_validation.json (DVC metrics)."""
from __future__ import annotations

import sys

import pandas as pd

from cofoundr.pipeline.common import log, params, path, write_json
from cofoundr.pipeline.ingest import RAW_COLUMNS

RANGES = {"tenure_days": (0, 20000), "monthly_price": (0, 1e6), "auto_renew": (0, 1), "n_cancellations": (0, 100),
          "activity_30d": (0, 1e9), "activity_trend": (0, 1000), "discount_ratio": (0, 1), "is_churn": (0, 1)}


def check(df: pd.DataFrame, cfg: dict) -> dict:
    checks = []

    def add(name: str, ok: bool, detail: str, blocking: bool = True) -> None:
        checks.append({"check": name, "passed": bool(ok), "blocking": blocking, "detail": detail})

    missing_cols = sorted(set(RAW_COLUMNS) - set(df.columns))
    add("schema", not missing_cols, f"missing columns: {missing_cols}" if missing_cols else "all expected columns present")
    add("min_rows", len(df) >= cfg["min_rows"], f"{len(df)} rows (min {cfg['min_rows']})")
    if not missing_cols:
        miss = float(df[RAW_COLUMNS].isna().mean().max())
        add("missing_values", miss <= cfg["max_missing_ratio"], f"max missing ratio {miss:.4f} (max {cfg['max_missing_ratio']})")
        bad = {c: int(((df[c] < lo) | (df[c] > hi)).sum()) for c, (lo, hi) in RANGES.items()}
        bad = {c: n for c, n in bad.items() if n}
        add("value_ranges", not bad, f"out-of-range values: {bad}" if bad else "all values in range")
        add("binary_label", set(df.is_churn.dropna().unique()) <= {0, 1}, f"label values {sorted(df.is_churn.dropna().unique().tolist())}")
        rate = float(df.is_churn.mean())
        lo, hi = cfg["churn_rate_range"]
        add("churn_rate", lo <= rate <= hi, f"churn rate {rate:.3f} (expected {lo}-{hi})")
        dup = int(df.duplicated(subset=["customer_id", "ref_month", "batch"]).sum())
        add("duplicates", dup == 0, f"{dup} duplicated (customer_id, ref_month, batch)", blocking=False)
    passed = all(c["passed"] for c in checks if c["blocking"])
    return {"passed": passed, "n_rows": len(df), "churn_rate": round(float(df.is_churn.mean()), 4) if "is_churn" in df else None,
            "n_failed": sum(not c["passed"] for c in checks), "checks": checks}


def run() -> dict:
    p = params()
    df = pd.read_csv(path(p["data"]["raw_path"]))
    report = check(df, p["validation"])
    write_json("reports/data_validation.json", report)
    for c in report["checks"]:
        log.info("%-15s %s  %s", c["check"], "OK  " if c["passed"] else "FAIL", c["detail"])
    if not report["passed"]:
        log.error("Data validation failed: pipeline stopped")
        sys.exit(1)
    return report


if __name__ == "__main__":
    run()
