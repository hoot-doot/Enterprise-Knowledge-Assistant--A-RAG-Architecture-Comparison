"""CLI script to run full ingestion, vector indexing, and knowledge graph build."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings
from app.ingestion.pipeline import run_ingestion_pipeline


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Build InsightGraph vector index and knowledge graph")
    parser.add_argument("--force-rebuild", action="store_true", help="Rebuild sample, vectors, and graph")
    args = parser.parse_args()

    result = run_ingestion_pipeline(settings=settings, force_rebuild=args.force_rebuild)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
