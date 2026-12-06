"""Transparent, deterministic evaluation metrics for RAG and GraphRAG."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Set

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.models import GenerationResponse, QuestionRecord


_WORD_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{1,}")
_DOC_ID_RE = re.compile(r"\bdsid_[a-f0-9]{16,}\b")
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "into", "about", "what", "which", "when",
    "where", "who", "how", "direct", "answer", "supporting", "evidence", "relevant",
    "entity", "relationships", "uncertainty", "missing", "information", "none",
    "identified", "retrieved", "source", "sources", "document", "documents",
}


def _content_tokens(text: str) -> Set[str]:
    return {
        t.lower()
        for t in _WORD_RE.findall(text or "")
        if len(t) >= 3 and t.lower() not in _STOPWORDS and not t.lower().startswith("dsid_")
    }


def compute_retrieval_precision(
    retrieved_doc_ids: List[str],
    expected_doc_ids: List[str],
) -> Optional[float]:
    """Precision = |retrieved ∩ expected| / |retrieved| (None if no ground-truth docs)."""
    if not expected_doc_ids:
        return None
    unique_retrieved = list(dict.fromkeys(retrieved_doc_ids))
    if not unique_retrieved:
        return 0.0
    expected_set = set(expected_doc_ids)
    hits = sum(1 for d in unique_retrieved if d in expected_set)
    return round(hits / len(unique_retrieved), 4)


def compute_retrieval_recall(
    retrieved_doc_ids: List[str],
    expected_doc_ids: List[str],
) -> Optional[float]:
    """Recall = |retrieved ∩ expected| / |expected| (None if no ground-truth docs)."""
    if not expected_doc_ids:
        return None
    retrieved_set = set(retrieved_doc_ids)
    expected_set = set(expected_doc_ids)
    hits = len(retrieved_set & expected_set)
    return round(hits / len(expected_set), 4)


def compute_tfidf_similarity(text_a: str, text_b: str) -> float:
    """Compute TF-IDF cosine similarity between two strings."""
    a = (text_a or "").strip()
    b = (text_b or "").strip()
    if not a or not b:
        return 0.0
    try:
        vec = TfidfVectorizer(stop_words="english")
        mat = vec.fit_transform([a, b])
        sim = float(cosine_similarity(mat[0:1], mat[1:2])[0][0])
        return round(max(0.0, min(1.0, sim)), 4)
    except ValueError:
        return 0.0


def compute_answer_correctness(
    question: QuestionRecord,
    response: GenerationResponse,
) -> float:
    """
    Deterministic reference-based answer correctness.

    - For `info_not_found`: rewards abstention / insufficient-evidence signaling.
    - For standard questions: combines deterministic `answer_facts` token coverage
      with TF-IDF similarity against `gold_answer`.
    """
    if question.question_type == "info_not_found":
        return 1.0 if response.insufficient_evidence else 0.0

    target_text = response.answer
    if response.generation_mode == "retrieval_only_fallback" and response.evidence:
        target_text = " ".join(e.text for e in response.evidence)

    if not question.gold_answer and not question.answer_facts:
        return 0.0

    tfidf_sim = compute_tfidf_similarity(target_text, question.gold_answer)

    if question.answer_facts:
        ans_tokens = _content_tokens(target_text)
        fact_scores: List[float] = []
        for fact in question.answer_facts:
            f_tokens = _content_tokens(fact)
            if not f_tokens:
                continue
            overlap_ratio = len(f_tokens & ans_tokens) / len(f_tokens)
            fact_scores.append(1.0 if overlap_ratio >= 0.5 else overlap_ratio)
        fact_cov = sum(fact_scores) / len(fact_scores) if fact_scores else 0.0
        return round(min(1.0, 0.65 * fact_cov + 0.35 * tfidf_sim), 4)

    return tfidf_sim


def compute_faithfulness(response: GenerationResponse) -> float:
    """
    Deterministic faithfulness check measuring whether answer terms and cited doc IDs
    are grounded in the retrieved evidence and graph relationships.
    """
    if not response.evidence:
        return 1.0 if response.insufficient_evidence else 0.0

    evidence_corpus = " ".join(
        [e.title + " " + e.text for e in response.evidence]
        + [
            f"{r.source_name} {r.relationship_type} {r.target_name}"
            for r in response.graph_relationships
        ]
    )
    ev_tokens = _content_tokens(evidence_corpus)
    ans_tokens = _content_tokens(response.answer)

    if not ans_tokens:
        return 0.0

    token_grounding = len(ans_tokens & ev_tokens) / len(ans_tokens)

    # Penalize hallucinated dsid_ citations not present in retrieved evidence
    retrieved_ids = {e.doc_id for e in response.evidence}
    cited_ids = set(_DOC_ID_RE.findall(response.answer))
    if cited_ids:
        invalid_cites = cited_ids - retrieved_ids
        citation_validity = 1.0 - (len(invalid_cites) / len(cited_ids))
    else:
        citation_validity = 1.0

    return round(max(0.0, min(1.0, 0.8 * token_grounding + 0.2 * citation_validity)), 4)


def compute_multi_doc_reasoning(
    question: QuestionRecord,
    response: GenerationResponse,
) -> Optional[float]:
    """
    Assess multi-document synthesis when expected_doc_ids has >= 2 documents.

    Combines multi-doc retrieval recall with whether distinct supporting documents
    are reflected in citations/evidence.
    """
    if len(question.expected_doc_ids) <= 1:
        return None
    expected_set = set(question.expected_doc_ids)
    retrieved_set = {e.doc_id for e in response.evidence}
    recall = len(retrieved_set & expected_set) / len(expected_set)

    if response.generation_mode == "llm":
        cited_in_text = set(_DOC_ID_RE.findall(response.answer)) & expected_set
        synthesis_ratio = (
            len(cited_in_text) / len(expected_set)
            if cited_in_text
            else recall * 0.6
        )
        return round(min(1.0, 0.6 * recall + 0.4 * synthesis_ratio), 4)

    return round(recall, 4)


def compute_source_traceability(response: GenerationResponse) -> float:
    """Assess whether citations exist and validly point to retrieved source documents."""
    if not response.evidence:
        return 1.0 if response.insufficient_evidence else 0.0

    retrieved_ids = {e.doc_id for e in response.evidence}
    cited_objs = {c.doc_id for c in response.citations}
    if not cited_objs:
        return 0.0

    obj_validity = len(cited_objs & retrieved_ids) / len(cited_objs)
    if response.generation_mode == "llm":
        in_text_ids = set(_DOC_ID_RE.findall(response.answer))
        has_inline = 1.0 if (in_text_ids & retrieved_ids) else 0.0
        invalid_inline = len(in_text_ids - retrieved_ids)
        penalty = 0.25 * invalid_inline
        return round(max(0.0, min(1.0, 0.5 * obj_validity + 0.5 * has_inline - penalty)), 4)

    return round(obj_validity, 4)


def evaluate_single_response(
    question: QuestionRecord,
    response: GenerationResponse,
) -> Dict[str, object]:
    """Compute all evaluation metrics for a single (question, architecture) run."""
    retrieved_doc_ids = list(dict.fromkeys(e.doc_id for e in response.evidence))
    precision = compute_retrieval_precision(retrieved_doc_ids, question.expected_doc_ids)
    recall = compute_retrieval_recall(retrieved_doc_ids, question.expected_doc_ids)
    correctness = compute_answer_correctness(question, response)
    faithfulness = compute_faithfulness(response)
    multi_doc = compute_multi_doc_reasoning(question, response)
    traceability = compute_source_traceability(response)

    needs_human_review = (
        question.question_type in {"conflicting_info", "high_level"}
        or (0.25 <= correctness <= 0.55)
    )

    return {
        "question_id": question.question_id,
        "question_category": question.question_type,
        "evidence_status": question.evidence_status,
        "question_text": question.question,
        "architecture": response.architecture,
        "generation_mode": response.generation_mode,
        "generated_answer": response.answer,
        "reference_answer": question.gold_answer,
        "retrieved_doc_ids": retrieved_doc_ids,
        "expected_doc_ids": question.expected_doc_ids,
        "retrieval_precision": precision,
        "retrieval_recall": recall,
        "answer_correctness": correctness,
        "faithfulness": faithfulness,
        "multi_document_reasoning": multi_doc,
        "source_traceability": traceability,
        "retrieval_latency_ms": response.retrieval_time_ms,
        "generation_latency_ms": response.generation_time_ms,
        "total_latency_ms": response.total_time_ms,
        "input_tokens": response.input_tokens,
        "output_tokens": response.output_tokens,
        "estimated_cost_usd": response.estimated_cost_usd,
        "error_status": response.error or "",
        "needs_human_review": needs_human_review,
        "human_review_score": None,
        "human_review_notes": "",
    }
