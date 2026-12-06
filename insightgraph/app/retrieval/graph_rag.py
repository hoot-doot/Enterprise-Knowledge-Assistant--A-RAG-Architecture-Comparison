"""System B: Knowledge Graph-based RAG (no vector embeddings)."""

from __future__ import annotations

import time
from typing import List, Optional

from app.graph.traversal import match_entities_to_query, traverse_from_seeds
from app.models import EvidenceItem, RetrievalResult
from app.retrieval.ranking import select_relevant_excerpt
from app.storage.document_store import DocumentStore
from app.storage.graph_store import GraphStore


class GraphRAGRetriever:
    """Entity matching + bounded graph traversal + supporting document retrieval."""

    def __init__(
        self,
        graph_store: GraphStore,
        document_store: DocumentStore,
        default_top_k: int = 5,
        default_depth: int = 2,
        default_max_nodes: int = 25,
    ):
        self.graph_store = graph_store
        self.document_store = document_store
        self.default_top_k = default_top_k
        self.default_depth = default_depth
        self.default_max_nodes = default_max_nodes

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        traversal_depth: Optional[int] = None,
        max_nodes: Optional[int] = None,
    ) -> RetrievalResult:
        t0 = time.perf_counter()
        k = top_k or self.default_top_k
        depth = traversal_depth or self.default_depth
        node_cap = max_nodes or self.default_max_nodes

        seeds = match_entities_to_query(
            query=query,
            graph_store=self.graph_store,
            max_seed_entities=6,
            include_documents=False,
        )
        # Also allow Document title matching as graph entry points so GraphRAG can
        # traverse from relevant documents to linked issues, people, and related docs.
        doc_seeds = match_entities_to_query(
            query=query,
            graph_store=self.graph_store,
            max_seed_entities=4,
            include_documents=True,
        )
        seen_ids = {ent.entity_id for ent, _ in seeds}
        for ent, score in doc_seeds:
            if ent.entity_id not in seen_ids:
                seeds.append((ent, score * 0.9))
                seen_ids.add(ent.entity_id)

        visited_entities, relationships, doc_support = traverse_from_seeds(
            graph_store=self.graph_store,
            seed_entities=seeds,
            max_depth=depth,
            max_nodes=node_cap,
        )

        # Rank supporting documents by accumulated graph support score
        ranked_docs = sorted(
            doc_support.items(),
            key=lambda kv: (-float(kv[1]["score"]), kv[0]),
        )

        max_score = max((float(v["score"]) for _, v in ranked_docs), default=1.0)
        if max_score <= 0:
            max_score = 1.0

        evidence: List[EvidenceItem] = []
        for doc_id, info in ranked_docs[:k]:
            doc = self.document_store.get_document(doc_id)
            if doc is None:
                continue
            raw_s = float(info["score"])
            norm_s = round(min(1.0, raw_s / max_score), 4)
            evidence.append(
                EvidenceItem(
                    doc_id=doc.doc_id,
                    chunk_id=None,
                    title=doc.title,
                    source_system=doc.source_system,
                    text=select_relevant_excerpt(doc, query),
                    score=norm_s,
                    retrieval_channel="graph",
                    vector_score=None,
                    graph_score=norm_s,
                    matched_entities=sorted(info["matched_entities"]),  # type: ignore[arg-type]
                    supporting_paths=list(info["paths"]),  # type: ignore[arg-type]
                    created_at=doc.created_at,
                    metadata={"doc_type": doc.doc_type or doc.source_system},
                )
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        notes = [
            f"Matched {len(seeds)} seed entities and traversed {len(visited_entities)} nodes (depth <= {depth})."
        ]
        if not seeds:
            notes.append("No matching entities found in the knowledge graph for this query.")

        return RetrievalResult(
            architecture="graph_rag",
            query=query,
            evidence=evidence,
            matched_entities=visited_entities[:node_cap],
            graph_relationships=relationships,
            retrieval_time_ms=elapsed_ms,
            notes=notes,
        )
