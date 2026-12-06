"""Reproducible evaluation runner with resume support across all three architectures."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from app.evaluation.metrics import evaluate_single_response
from app.evaluation.reporting import build_evaluation_summary, export_results_csv
from app.generation.llm import AnswerGenerator
from app.models import ArchitectureType, QuestionRecord
from app.retrieval.graph_rag import GraphRAGRetriever
from app.retrieval.hybrid_rag import HybridGraphRAGRetriever
from app.retrieval.vector_rag import VectorRAGRetriever
from app.storage.document_store import DocumentStore


ALL_ARCHITECTURES: List[ArchitectureType] = [
    "vector_rag",
    "graph_rag",
    "hybrid_graph_rag",
]


def load_existing_records(results_jsonl_path: Path) -> Dict[Tuple[str, str], Dict[str, object]]:
    """Load existing evaluation records keyed by (question_id, architecture)."""
    records: Dict[Tuple[str, str], Dict[str, object]] = {}
    if not results_jsonl_path.exists():
        return records
    with open(results_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            key = (str(row["question_id"]), str(row["architecture"]))
            records[key] = row
    return records


def save_records(results_jsonl_path: Path, records: Dict[Tuple[str, str], Dict[str, object]]) -> None:
    results_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records.values(), key=lambda r: (str(r["question_id"]), str(r["architecture"])))
    with open(results_jsonl_path, "w", encoding="utf-8") as f:
        for row in ordered:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_benchmark_evaluation(
    document_store: DocumentStore,
    vector_retriever: VectorRAGRetriever,
    graph_retriever: GraphRAGRetriever,
    hybrid_retriever: HybridGraphRAGRetriever,
    generator: AnswerGenerator,
    evaluation_dir: Path,
    architectures: Optional[List[ArchitectureType]] = None,
    max_questions: Optional[int] = None,
    use_llm: bool = True,
    resume: bool = True,
    top_k: int = 5,
    sleep_between_llm_calls: float = 0.0,
) -> Dict[str, object]:
    """
    Execute benchmark evaluation over sampled questions and persist results incrementally.
    """
    evaluation_dir = Path(evaluation_dir)
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    results_jsonl = evaluation_dir / "eval_results.jsonl"
    results_csv = evaluation_dir / "eval_results.csv"
    summary_json = evaluation_dir / "eval_summary.json"

    archs = architectures or list(ALL_ARCHITECTURES)
    questions: List[QuestionRecord] = document_store.load_questions()
    if max_questions is not None and max_questions < len(questions):
        # Round-robin across categories so subsets stay representative
        by_cat: Dict[str, List[QuestionRecord]] = {}
        for q in questions:
            by_cat.setdefault(q.question_type, []).append(q)
        selected: List[QuestionRecord] = []
        cats = sorted(by_cat.keys())
        idx = 0
        while len(selected) < max_questions:
            progressed = False
            for cat in cats:
                if idx < len(by_cat[cat]):
                    selected.append(by_cat[cat][idx])
                    progressed = True
                    if len(selected) >= max_questions:
                        break
            if not progressed:
                break
            idx += 1
        questions = selected

    records = load_existing_records(results_jsonl) if resume else {}

    retriever_map = {
        "vector_rag": vector_retriever,
        "graph_rag": graph_retriever,
        "hybrid_graph_rag": hybrid_retriever,
    }

    newly_evaluated = 0
    for q in questions:
        for arch in archs:
            key = (q.question_id, arch)
            if resume and key in records:
                # If previous run failed or was retrieval-only while LLM is now requested, allow rerun only if error
                prev = records[key]
                if not prev.get("error_status"):
                    continue

            retriever = retriever_map[arch]
            ret_res = retriever.retrieve(q.question, top_k=top_k)
            gen_res = generator.generate(q.question, ret_res, use_llm=use_llm)
            row = evaluate_single_response(q, gen_res)
            records[key] = row
            newly_evaluated += 1

            # Flush incrementally so interrupted runs preserve progress
            if newly_evaluated % 10 == 0:
                save_records(results_jsonl, records)

            if use_llm and gen_res.generation_mode == "llm" and sleep_between_llm_calls > 0:
                time.sleep(sleep_between_llm_calls)

    save_records(results_jsonl, records)
    all_rows = list(records.values())
    export_results_csv(all_rows, results_csv)
    summary = build_evaluation_summary(all_rows)
    summary["newly_evaluated"] = newly_evaluated
    summary["total_records"] = len(all_rows)

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary
