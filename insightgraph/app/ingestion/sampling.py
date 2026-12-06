"""Deterministic stratified benchmark sampling and manifest generation."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Set, Tuple

from app.ingestion.loader import RedwoodDatasetLoader
from app.models import DocumentRecord, QuestionRecord


def _allocate_category_counts(
    category_counts: Dict[str, int], target_total: int
) -> Dict[str, int]:
    """Proportionally allocate target_total samples across categories deterministically."""
    total_available = sum(category_counts.values())
    if target_total >= total_available:
        return dict(category_counts)

    allocated: Dict[str, int] = {}
    remainders: List[Tuple[float, str]] = []
    for cat in sorted(category_counts.keys()):
        exact = (category_counts[cat] / total_available) * target_total
        base = int(exact)
        if category_counts[cat] > 0 and base == 0 and target_total >= len(category_counts):
            base = 1
        allocated[cat] = min(base, category_counts[cat])
        remainders.append((exact - base, cat))

    diff = target_total - sum(allocated.values())
    if diff > 0:
        remainders.sort(key=lambda x: (-x[0], x[1]))
        for _, cat in remainders:
            if diff == 0:
                break
            if allocated[cat] < category_counts[cat]:
                allocated[cat] += 1
                diff -= 1
    elif diff < 0:
        remainders.sort(key=lambda x: (x[0], x[1]))
        for _, cat in remainders:
            if diff == 0:
                break
            if allocated[cat] > 1:
                allocated[cat] -= 1
                diff += 1
    return allocated


def build_deterministic_sample(
    loader: RedwoodDatasetLoader,
    output_dir: Path,
    sample_questions: int = 150,
    extra_coverage_docs: int = 50,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Create a deterministic, reproducible subset of benchmark questions and documents.

    Writes:
    - questions.jsonl
    - documents.jsonl
    - sampling_manifest.json
    """
    loader.validate_dataset_exists()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    all_questions = loader.load_questions(include_extra=False)
    uuid_index = loader.load_uuid_index()

    # Group questions deterministically by category
    by_category: Dict[str, List[QuestionRecord]] = defaultdict(list)
    for q in all_questions:
        by_category[q.question_type].append(q)
    for cat in by_category:
        by_category[cat].sort(key=lambda q: q.question_id)

    cat_counts = {cat: len(qs) for cat, qs in by_category.items()}
    allocation = _allocate_category_counts(cat_counts, sample_questions)

    selected_questions: List[QuestionRecord] = []
    excluded_questions: List[QuestionRecord] = []

    for cat in sorted(by_category.keys()):
        pool = list(by_category[cat])
        rng.shuffle(pool)
        take = allocation[cat]
        selected_questions.extend(pool[:take])
        excluded_questions.extend(pool[take:])

    selected_questions.sort(key=lambda q: q.question_id)
    excluded_questions.sort(key=lambda q: q.question_id)

    # Collect required relevant document IDs for selected questions
    required_doc_ids: Set[str] = set()
    unavailable_evidence_ids: Set[str] = set()
    for q in selected_questions:
        for doc_id in q.expected_doc_ids:
            if doc_id in uuid_index:
                required_doc_ids.add(doc_id)
            else:
                unavailable_evidence_ids.add(doc_id)

    # Sample additional coverage documents across all 9 source systems
    docs_by_source: Dict[str, List[str]] = defaultdict(list)
    for doc_id, rel_path in uuid_index.items():
        if doc_id in required_doc_ids:
            continue
        src = rel_path.split("/")[0] if "/" in rel_path else "unknown"
        docs_by_source[src].append(doc_id)

    extra_doc_ids: Set[str] = set()
    if extra_coverage_docs > 0 and docs_by_source:
        sources_sorted = sorted(docs_by_source.keys())
        per_source = max(1, extra_coverage_docs // len(sources_sorted))
        for src in sources_sorted:
            candidates = sorted(docs_by_source[src])
            rng.shuffle(candidates)
            extra_doc_ids.update(candidates[:per_source])
        # Top up or trim deterministically to match extra_coverage_docs
        if len(extra_doc_ids) < extra_coverage_docs:
            remaining_pool = []
            for src in sources_sorted:
                for doc_id in docs_by_source[src]:
                    if doc_id not in extra_doc_ids:
                        remaining_pool.append(doc_id)
            remaining_pool.sort()
            rng.shuffle(remaining_pool)
            needed = extra_coverage_docs - len(extra_doc_ids)
            extra_doc_ids.update(remaining_pool[:needed])
        elif len(extra_doc_ids) > extra_coverage_docs:
            extra_doc_ids = set(sorted(extra_doc_ids)[:extra_coverage_docs])

    selected_doc_ids = sorted(required_doc_ids | extra_doc_ids)
    selected_doc_set = set(selected_doc_ids)

    # Load and normalize all selected documents
    documents: List[DocumentRecord] = []
    missing_on_disk: List[str] = []
    for doc_id in selected_doc_ids:
        doc = loader.load_document_by_id(doc_id)
        if doc is None:
            missing_on_disk.append(doc_id)
            unavailable_evidence_ids.add(doc_id)
        else:
            documents.append(doc)

    loaded_doc_ids = {d.doc_id for d in documents}

    # Annotate evidence availability status on every selected question
    # Distinguishes genuinely unanswerable questions from questions missing sampled docs
    selected_question_status: Dict[str, str] = {}
    for q in selected_questions:
        if not q.expected_doc_ids:
            q.evidence_status = "genuinely_unanswerable"
        else:
            present = [d for d in q.expected_doc_ids if d in loaded_doc_ids]
            if len(present) == len(q.expected_doc_ids):
                q.evidence_status = "all_evidence_included"
            elif len(present) > 0:
                q.evidence_status = "partial_evidence_excluded"
            else:
                q.evidence_status = "all_evidence_excluded"
        selected_question_status[q.question_id] = q.evidence_status

    # Also summarize excluded questions' evidence status relative to this sampled corpus
    excluded_evidence_summary = Counter()
    excluded_doc_refs: Set[str] = set()
    for q in excluded_questions:
        if not q.expected_doc_ids:
            excluded_evidence_summary["genuinely_unanswerable"] += 1
        else:
            excluded_doc_refs.update(d for d in q.expected_doc_ids if d not in loaded_doc_ids)
            present = [d for d in q.expected_doc_ids if d in loaded_doc_ids]
            if len(present) == len(q.expected_doc_ids):
                excluded_evidence_summary["all_evidence_included"] += 1
            elif len(present) > 0:
                excluded_evidence_summary["partial_evidence_excluded"] += 1
            else:
                excluded_evidence_summary["all_evidence_excluded"] += 1

    # Write processed documents.jsonl and questions.jsonl
    docs_out_path = output_dir / "documents.jsonl"
    with open(docs_out_path, "w", encoding="utf-8") as f:
        for doc in documents:
            f.write(json.dumps(doc.model_dump(), ensure_ascii=False) + "\n")

    questions_out_path = output_dir / "questions.jsonl"
    with open(questions_out_path, "w", encoding="utf-8") as f:
        for q in selected_questions:
            f.write(json.dumps(q.model_dump(), ensure_ascii=False) + "\n")

    source_distribution = dict(Counter(d.source_system for d in documents))
    category_distribution = dict(Counter(q.question_type for q in selected_questions))

    manifest = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": "EnterpriseRAG-Bench (Redwood Inference)",
        "random_seed": seed,
        "total_corpus_documents": len(uuid_index),
        "total_benchmark_questions": len(all_questions),
        "selected_question_count": len(selected_questions),
        "selected_document_count": len(documents),
        "required_evidence_doc_count": len(required_doc_ids),
        "extra_coverage_doc_count": len(extra_doc_ids),
        "category_distribution": category_distribution,
        "source_distribution": source_distribution,
        "selected_question_ids": [q.question_id for q in selected_questions],
        "excluded_question_ids": [q.question_id for q in excluded_questions],
        "selected_doc_ids": [d.doc_id for d in documents],
        "required_evidence_doc_ids": sorted(required_doc_ids),
        "extra_coverage_doc_ids": sorted(extra_doc_ids),
        "unavailable_evidence_doc_ids": sorted(unavailable_evidence_ids),
        "missing_files_on_disk": sorted(missing_on_disk),
        "excluded_corpus_doc_count": len(uuid_index) - len(selected_doc_set),
        "sample_excluded_evidence_doc_ids": sorted(excluded_doc_refs)[:200],
        "selected_question_evidence_status": dict(Counter(selected_question_status.values())),
        "excluded_question_evidence_status": dict(excluded_evidence_summary),
        "question_evidence_status_map": selected_question_status,
    }

    manifest_path = output_dir / "sampling_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    return manifest
