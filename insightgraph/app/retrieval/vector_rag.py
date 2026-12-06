"""System A: Traditional Vector-based RAG (no graph traversal)."""

from __future__ import annotations

import time
from typing import Optional

from app.models import EvidenceItem, RetrievalResult
from app.storage.vector_store import VectorStore


class VectorRAGRetriever:
    """Baseline semantic vector retrieval using ChromaDB chunk embeddings only."""

    def __init__(self, vector_store: VectorStore, default_top_k: int = 5):
        self.vector_store = vector_store
        self.default_top_k = default_top_k

    def retrieve(self, query: str, top_k: Optional[int] = None) -> RetrievalResult:
        t0 = time.perf_counter()
        k = top_k or self.default_top_k
        # Fetch extra chunks so we still deliver up to k distinct/strong passages
        hits = self.vector_store.query(query_text=query, top_k=k)

        evidence = [
            EvidenceItem(
                doc_id=h["doc_id"],
                chunk_id=h["chunk_id"],
                title=h["title"],
                source_system=h["source_system"],
                text=h["text"],
                score=h["score"],
                retrieval_channel="vector",
                vector_score=h["score"],
                graph_score=None,
                created_at=h.get("created_at"),
                metadata=h.get("metadata") or {},
            )
            for h in hits
        ]

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return RetrievalResult(
            architecture="vector_rag",
            query=query,
            evidence=evidence,
            matched_entities=[],
            graph_relationships=[],
            retrieval_time_ms=elapsed_ms,
            notes=["Vector similarity search over ChromaDB chunks (no graph traversal)."],
        )
