"""Download external data sources (run on your own machine).

* Official Tunisian regulatory PDFs listed in regulatory_manifest.csv
* KKBox churn dataset (WSDM Cup 2018) through the Kaggle API (v2 files only)

Usage:
    python -m cofoundr.data.download docs       # -> corpus/regulatory/ (commit the PDFs once)
    python -m cofoundr.data.download status     # which corpus documents are present
    python -m cofoundr.data.download kkbox      # requires ~/.kaggle/kaggle.json and joining the competition
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

import httpx

from cofoundr.config import get_settings

MANIFEST = Path(__file__).with_name("regulatory_manifest.csv")
KKBOX_FILES = ["train_v2.csv.7z", "transactions_v2.csv.7z", "members_v3.csv.7z", "user_logs_v2.csv.7z"]


FIELDS = ["doc_id", "filename", "collection", "title", "doc_type", "language", "version", "date_publication", "status", "family",
          "official_ref", "source_url", "date_retrieved", "sha256"]


def regulatory_dir() -> Path:
    return get_settings().corpus_dir / "regulatory"


def _write_manifest(out: Path, rows: list[dict]) -> None:
    """corpus/regulatory/manifest.csv lists every expected document (present or not): ingest skips missing files."""
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def download_docs(force: bool = False) -> list[str]:
    """Downloads the official PDFs into corpus/regulatory/ (tracked in git: commit them once).
    Returns the doc_ids that could not be downloaded."""
    out = regulatory_dir()
    out.mkdir(parents=True, exist_ok=True)
    previous = {}
    if (out / "manifest.csv").exists():
        previous = {r["doc_id"]: r for r in csv.DictReader((out / "manifest.csv").open(encoding="utf-8"))}
    rows = list(csv.DictReader(MANIFEST.open(encoding="utf-8")))
    failed = []
    with httpx.Client(follow_redirects=True, timeout=60, headers={"User-Agent": "Mozilla/5.0 CofoundrTN"}) as client:
        for row in rows:
            path = out / row["filename"]
            row["date_retrieved"] = previous.get(row["doc_id"], {}).get("date_retrieved", "")
            if force or not path.exists():
                try:
                    r = client.get(row["source_url"])
                    r.raise_for_status()
                    if not r.content[:5] == b"%PDF-":
                        raise ValueError("response is not a PDF")
                    path.write_bytes(r.content)
                    row["date_retrieved"] = date.today().isoformat()
                except Exception as exc:  # noqa: BLE001
                    print(f"  [missing] {row['doc_id']}: {exc}")
                    failed.append(row["doc_id"])
            if path.exists():
                row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                print(f"  [ok]      {row['doc_id']}  ({path.stat().st_size // 1024} KB)")
            else:
                row["sha256"] = ""
    _write_manifest(out, rows)
    print(f"{len(rows) - len(failed)}/{len(rows)} regulatory documents available in {out}")
    if failed:
        print("If a site blocks the download, open its source_url (backend/cofoundr/data/regulatory_manifest.csv) in a browser, "
              f"save the PDF in {out} with the expected filename, and run this command again.")
    return failed


def status() -> int:
    """Lists every corpus document and whether its file is present. Exit code 1 if one is missing."""
    from cofoundr.rag.index import load_manifests

    rows = load_manifests(include_missing=True)
    missing = 0
    for r in rows:
        ok = r["present"]
        missing += not ok
        size = f"{Path(r['path']).stat().st_size // 1024:>6} KB" if ok else "   MISSING"
        print(f"  {r['collection']:<11}{r['doc_id']:<36}{size}  {r['title'][:70]}")
    print(f"{len(rows) - missing}/{len(rows)} documents present")
    return 1 if missing else 0


def download_kkbox() -> None:
    out = get_settings().data_dir / "kkbox"
    out.mkdir(parents=True, exist_ok=True)
    if shutil.which("kaggle") is None:
        sys.exit("Install the Kaggle CLI (pip install kaggle) and put your API token in ~/.kaggle/kaggle.json")
    for fname in KKBOX_FILES:
        if (out / fname.replace(".7z", "")).exists():
            print(f"  [ok] {fname} already extracted")
            continue
        subprocess.run(["kaggle", "competitions", "download", "-c", "kkbox-churn-prediction-challenge", "-f", fname, "-p", str(out)], check=True)
        archive = out / fname
        if not archive.exists() and (out / (fname + ".zip")).exists():
            shutil.unpack_archive(str(out / (fname + ".zip")), str(out))
        try:
            import py7zr
            with py7zr.SevenZipFile(archive, "r") as z:
                z.extractall(out)
        except ImportError:
            sys.exit("pip install py7zr to extract the .7z archives")
    print(f"KKBox v2 files available in {out}. The data must not be committed or redistributed (competition rules).")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["docs", "kkbox", "all", "status"])
    p.add_argument("--force", action="store_true", help="download again even if the file is present")
    a = p.parse_args()
    if a.what == "status":
        sys.exit(status())
    if a.what in ("docs", "all"):
        download_docs(a.force)
    if a.what in ("kkbox", "all"):
        download_kkbox()


if __name__ == "__main__":
    main()
