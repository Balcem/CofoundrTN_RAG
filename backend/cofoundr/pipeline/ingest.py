"""Stage 1 - ingest: extract one labelled row per renewal decision from the source system
and append the new labelled batches dropped in data/incoming/ (the ingestion flow and
`manage.py simulate-new-data` write there; the folder is versioned with `dvc add`).

Output: data/raw/renewals.csv (raw, unscaled columns + label + ref_month + batch)."""
from __future__ import annotations

import pandas as pd

from cofoundr.config import get_settings
from cofoundr.pipeline.common import log, params, path

RAW_COLUMNS = ["customer_id", "ref_month", "tenure_days", "monthly_price", "auto_renew", "n_cancellations",
               "activity_30d", "activity_trend", "discount_ratio", "is_churn"]


def _source_frame(source: str, regenerate: bool) -> pd.DataFrame:
    if source == "kkbox":
        from cofoundr.ml.features import kkbox_available, kkbox_training_set

        if not kkbox_available():
            raise SystemExit("params.yaml data.source=kkbox but data/kkbox is empty: run `python manage.py download-kkbox`")
        return kkbox_training_set()
    from cofoundr.ml.features import nexaflow_training_set

    db = get_settings().database_url
    missing = db.startswith("sqlite") and not path(db.removeprefix("sqlite:///")).exists()
    if regenerate or missing:
        from cofoundr.data.generator import Generator

        log.info("Generating the NexaFlow source database (seeded)")
        Generator().run(reset=True)
    return nexaflow_training_set()


def run() -> pd.DataFrame:
    p = params()["data"]
    base = _source_frame(p["source"], bool(p.get("regenerate")))[RAW_COLUMNS].copy()
    base["batch"] = "source"
    frames = [base]
    incoming = path(p["incoming_dir"])
    incoming.mkdir(parents=True, exist_ok=True)
    for f in sorted(incoming.glob("*.csv")):
        b = pd.read_csv(f)
        missing = set(RAW_COLUMNS) - set(b.columns)
        if missing:
            log.warning("Skipping %s: missing columns %s", f.name, sorted(missing))
            continue
        b = b[RAW_COLUMNS].copy()
        b["batch"] = f.stem
        frames.append(b)
        log.info("Appended incoming batch %s (%d rows)", f.name, len(b))
    df = pd.concat(frames, ignore_index=True)
    out = path(p["raw_path"])
    df.to_csv(out, index=False)
    log.info("ingest: %d rows (%d batches) -> %s", len(df), len(frames), out)
    return df


if __name__ == "__main__":
    run()
