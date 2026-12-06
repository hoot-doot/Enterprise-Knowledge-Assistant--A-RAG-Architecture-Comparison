"""Prepare deterministic benchmark sample (questions, documents, manifest)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings
from app.ingestion.loader import RedwoodDatasetLoader
from app.ingestion.sampling import build_deterministic_sample


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Sample Redwood Inference dataset")
    parser.add_argument("--questions", type=int, default=settings.sample_questions)
    parser.add_argument("--extra-docs", type=int, default=settings.extra_coverage_docs)
    parser.add_argument("--seed", type=int, default=settings.random_seed)
    args = parser.parse_args()

    loader = RedwoodDatasetLoader(settings.dataset_dir)
    manifest = build_deterministic_sample(
        loader=loader,
        output_dir=settings.processed_dir,
        sample_questions=args.questions,
        extra_coverage_docs=args.extra_docs,
        seed=args.seed,
    )
    print(f"Sampled {manifest['selected_question_count']} questions and {manifest['selected_document_count']} documents.")
    print("Categories:", manifest["category_distribution"])
    print("Sources:", manifest["source_distribution"])
    print("Evidence status:", manifest["selected_question_evidence_status"])


if __name__ == "__main__":
    main()
