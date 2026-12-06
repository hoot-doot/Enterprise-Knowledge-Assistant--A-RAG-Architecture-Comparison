"""Evidence deduplication, snippet selection, and weighted hybrid ranking."""

from __future__ import annotations

import re
from typing import Dict, List

from app.models import DocumentRecord, EvidenceItem


_TOKEN_RE = re.compile(r"[a-zA-Z0-9]{3,}")


def select_relevant_excerpt(doc: DocumentRecord, query: str, max_chars: int = 1800) -> str:
    """Select the highest-overlap excerpt from a document for graph-retrieved evidence."""
    content = (doc.content or "").strip()
    header = f"[Source: {doc.source_system} | DocID: {doc.doc_id} | Title: {doc.title}]"
    if not content:
        return header
    if len(content) <= max_chars:
        return f"{header}\n{content}"

    q_terms = {t.lower() for t in _TOKEN_RE.findall(query)}
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", content) if p.strip()]
    if len(paragraphs) <= 1:
        return f"{header}\n{content[:max_chars]}"

    scored_paras = []
    for idx, para in enumerate(paragraphs):
        p_terms = {t.lower() for t in _TOKEN_RE.findall(para)}
        overlap = len(q_terms & p_terms)
        scored_paras.append((overlap, -idx, idx, para))

    scored_paras.sort(reverse=True)
    chosen_indices = []
    total_len = 0
    for _, _, idx, para in scored_paras:
        if total_len + len(para) > max_chars and chosen_indices:
            continue
        chosen_indices.append(idx)
        total_len += len(para)
        if total_len >= max_chars:
            break

    chosen_indices.sort()
    excerpt = "\n\n".join(paragraphs[i] for i in chosen_indices)
    return f"{header}\n{excerpt[:max_chars]}"


def rank_and_deduplicate_hybrid_evidence(
    vector_items: List[EvidenceItem],
    graph_items: List[EvidenceItem],
    vector_weight: float = 0.6,
    graph_weight: float = 0.4,
    top_k: int = 5,
) -> List[EvidenceItem]:
    """
    Combine vector and graph evidence, deduplicate by doc_id, and rank by weighted score.

    Documents corroborated by both semantic vector retrieval and knowledge graph traversal
    receive a consensus boost and preserve both vector_score and graph_score.
    """
    total_w = vector_weight + graph_weight
    vw = vector_weight / total_w if total_w > 0 else 0.6
    gw = graph_weight / total_w if total_w > 0 else 0.4

    max_vec_raw = max(
        ((item.vector_score if item.vector_score is not None else item.score) for item in vector_items),
        default=1.0,
    )
    if max_vec_raw <= 0:
        max_vec_raw = 1.0

    max_graph_raw = max((item.graph_score or item.score for item in graph_items), default=1.0)
    if max_graph_raw <= 0:
        max_graph_raw = 1.0

    merged: Dict[str, EvidenceItem] = {}

    # Keep highest-scoring vector chunk per doc_id as base representation.
    # Blend raw cosine similarity with pool-normalized score so strong semantic hits
    # are not displaced by weakly connected graph-only neighbors.
    for item in vector_items:
        raw_v = item.vector_score if item.vector_score is not None else item.score
        norm_v = 0.5 * raw_v + 0.5 * min(1.0, raw_v / max_vec_raw)
        existing = merged.get(item.doc_id)
        if existing is None or raw_v > (existing.vector_score or 0.0):
            merged[item.doc_id] = EvidenceItem(
                doc_id=item.doc_id,
                chunk_id=item.chunk_id,
                title=item.title,
                source_system=item.source_system,
                text=item.text,
                score=round(vw * norm_v, 4),
                retrieval_channel="hybrid",
                vector_score=round(raw_v, 4),
                graph_score=None,
                matched_entities=list(item.matched_entities),
                supporting_paths=list(item.supporting_paths),
                created_at=item.created_at,
                metadata=dict(item.metadata),
            )

    for g_item in graph_items:
        raw_g = g_item.graph_score if g_item.graph_score is not None else g_item.score
        norm_g = min(1.0, raw_g / max_graph_raw)
        existing = merged.get(g_item.doc_id)
        if existing is not None:
            raw_v = existing.vector_score or 0.0
            norm_v = 0.5 * raw_v + 0.5 * min(1.0, raw_v / max_vec_raw)
            consensus_bonus = 0.12 if (raw_v > 0.15 and norm_g > 0.15) else 0.0
            combined = vw * norm_v + gw * norm_g + consensus_bonus
            existing.graph_score = round(norm_g, 4)
            existing.score = round(min(1.0, combined), 4)
            existing.matched_entities = sorted(
                set(existing.matched_entities) | set(g_item.matched_entities)
            )
            for p in g_item.supporting_paths:
                if p not in existing.supporting_paths:
                    existing.supporting_paths.append(p)
        else:
            # Graph-only discovery scaled below top semantic matches unless highly supported
            merged[g_item.doc_id] = EvidenceItem(
                doc_id=g_item.doc_id,
                chunk_id=None,
                title=g_item.title,
                source_system=g_item.source_system,
                text=g_item.text,
                score=round(gw * norm_g * 0.75, 4),
                retrieval_channel="hybrid",
                vector_score=None,
                graph_score=round(norm_g, 4),
                matched_entities=list(g_item.matched_entities),
                supporting_paths=list(g_item.supporting_paths),
                created_at=g_item.created_at,
                metadata=dict(g_item.metadata),
            )

    ranked = sorted(
        merged.values(),
        key=lambda x: (-x.score, -(x.vector_score or 0.0), -(x.graph_score or 0.0), x.doc_id),
    )
    return ranked[:top_k]
