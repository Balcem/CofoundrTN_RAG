"""Index every document listed in the manifests.

Usage:  python -m cofoundr.rag.ingest
"""
from __future__ import annotations

import json

from cofoundr.rag.index import ingest_all


def main() -> None:
    print(json.dumps(ingest_all(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
