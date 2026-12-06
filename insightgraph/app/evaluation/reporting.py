"""Evaluation aggregation, summary tables, and CSV export."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


METRIC_COLUMNS = [
    "retrieval_precision",
    "retrieval_recall",
    "answer_correctness",
    "faithfulness",
    "multi_document_reasoning",
    "source_traceability",
    "retrieval_latency_ms",
    "generation_latency_ms",
    "total_latency_ms",
]


def _mean_or_none(series: pd.Series) -> float | None:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return None
    return round(float(clean.mean()), 4)


def build_evaluation_summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate evaluation metrics overall by architecture and by question category."""
    if not rows:
        return {
            "status": "pending",
            "total_records": 0,
            "by_architecture": {},
            "by_category_and_architecture": [],
        }

    df = pd.DataFrame(rows)
    by_arch: Dict[str, Dict[str, Any]] = {}

    for arch, grp in df.groupby("architecture"):
        error_count = int((grp["error_status"].fillna("") != "").sum())
        llm_count = int((grp["generation_mode"] == "llm").sum())
        total_in_tokens = pd.to_numeric(grp["input_tokens"], errors="coerce").dropna().sum()
        total_out_tokens = pd.to_numeric(grp["output_tokens"], errors="coerce").dropna().sum()
        by_arch[str(arch)] = {
            "count": int(len(grp)),
            "llm_generated_count": llm_count,
            "error_count": error_count,
            "human_review_flagged": int(grp["needs_human_review"].fillna(False).sum()),
            "total_input_tokens": int(total_in_tokens) if total_in_tokens else None,
            "total_output_tokens": int(total_out_tokens) if total_out_tokens else None,
            **{col: _mean_or_none(grp[col]) for col in METRIC_COLUMNS if col in grp.columns},
        }

    by_cat_arch: List[Dict[str, Any]] = []
    for (cat, arch), grp in df.groupby(["question_category", "architecture"]):
        entry: Dict[str, Any] = {
            "question_category": str(cat),
            "architecture": str(arch),
            "count": int(len(grp)),
        }
        for col in METRIC_COLUMNS:
            if col in grp.columns:
                entry[col] = _mean_or_none(grp[col])
        by_cat_arch.append(entry)

    # Determine best architecture by average retrieval recall + correctness
    best_arch = None
    best_score = -1.0
    for arch, stats in by_arch.items():
        recall = stats.get("retrieval_recall") or 0.0
        corr = stats.get("answer_correctness") or 0.0
        faith = stats.get("faithfulness") or 0.0
        composite = 0.4 * recall + 0.4 * corr + 0.2 * faith
        if composite > best_score:
            best_score = composite
            best_arch = arch

    return {
        "status": "completed",
        "total_records": int(len(df)),
        "recommended_architecture": best_arch,
        "by_architecture": by_arch,
        "by_category_and_architecture": by_cat_arch,
    }


def export_results_csv(rows: List[Dict[str, Any]], csv_path: Path) -> Path:
    """Export evaluation rows to CSV with list columns joined cleanly."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        pd.DataFrame().to_csv(csv_path, index=False)
        return csv_path

    flat_rows = []
    for r in rows:
        item = dict(r)
        for list_col in ("retrieved_doc_ids", "expected_doc_ids"):
            if isinstance(item.get(list_col), list):
                item[list_col] = ";".join(item[list_col])
        flat_rows.append(item)

    pd.DataFrame(flat_rows).to_csv(csv_path, index=False)
    return csv_path
