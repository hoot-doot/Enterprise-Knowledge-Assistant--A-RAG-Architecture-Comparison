"""CLI script to execute reproducible benchmark evaluation across all three architectures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services import get_service


def main() -> None:
    parser = argparse.ArgumentParser(description="Run InsightGraph benchmark evaluation")
    parser.add_argument("--max-questions", type=int, default=None, help="Limit number of questions")
    parser.add_argument("--no-llm", action="store_true", help="Run retrieval-only evaluation")
    parser.add_argument("--no-resume", action="store_true", help="Overwrite existing results")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--sleep", type=float, default=0.0, help="Seconds to pause between LLM calls")
    args = parser.parse_args()

    svc = get_service()
    summary = svc.run_evaluation(
        max_questions=args.max_questions,
        use_llm=not args.no_llm,
        resume=not args.no_resume,
        top_k=args.top_k,
        sleep_between_llm_calls=args.sleep,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
