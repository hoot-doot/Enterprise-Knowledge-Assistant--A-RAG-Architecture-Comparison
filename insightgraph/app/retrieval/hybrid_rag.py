"""System C: Hybrid GraphRAG combining semantic vector search with graph traversal."""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

from app.graph.traversal import match_entities_to_query, traverse_from_seeds
from app.models import EntityRecord, EvidenceItem, RetrievalResult
from app.retrieval.ranking import (
    rank_and_deduplicate_hybrid_evidence,
    select_relevant_excerpt,
)
from app.storage.document_store import DocumentStore
from app.storage.graph_store import GraphStore
from app.storage.vector_store import VectorStore


class HybridGraphRAGRetriever:
    """
    Primary recommended architecture combining Chroma vector search with
    bounded NetworkX graph traversal and weighted evidence fusion.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        graph_store: GraphStore,
        document_store: DocumentStore,
        default_top_k: int = 5,
        default_depth: int = 2,
        default_max_nodes: int = 25,
        vector_weight: float = 0.6,
        graph_weight: float = 0.4,
    ):
        self.vector_store = vector_store
        self.graph_store = graph_store
        self.document_store = document_store
        self.default_top_k = default_top_k
        self.default_depth = default_depth
        self.default_max_nodes = default_max_nodes
        self.vector_weight = vector_weight
        self.graph_weight = graph_weight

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

        # 1. Semantic vector retrieval (fetch broader pool for graph expansion + fusion)
        vector_pool_k = max(k * 2, 8)
        vector_hits = self.vector_store.query(query_text=query, top_k=vector_pool_k)

        vector_items: List[EvidenceItem] = [
            EvidenceItem(
                doc_id=h["doc_id"],
                chunk_id=h["chunk_id"],
                title=h["title"],
                source_system=h["source_system"],
                text=h["text"],
                score=h["score"],
                retrieval_channel="vector",
                vector_score=h["score"],
                created_at=h.get("created_at"),
                metadata=h.get("metadata") or {},
            )
            for h in vector_hits
        ]

        # 2. Identify entities from BOTH the query and top vector passages
        seed_map: Dict[str, Tuple[EntityRecord, float]] = {}

        for ent, score in match_entities_to_query(
            query=query,
            graph_store=self.graph_store,
            max_seed_entities=6,
            include_documents=False,
        ):
            seed_map[ent.entity_id] = (ent, score)

        # Anchor top vector-retrieved documents as Document seed nodes (top 3 vector docs)
        seen_vec_docs = []
        for item in vector_items:
            if item.doc_id not in seen_vec_docs:
                seen_vec_docs.append(item.doc_id)
            if len(seen_vec_docs) >= 3:
                break

        for rank_idx, doc_id in enumerate(seen_vec_docs):
            doc_node_id = f"document::{doc_id}"
            doc_ent = self.graph_store.get_entity(doc_node_id)
            if doc_ent is not None and doc_node_id not in seed_map:
                seed_map[doc_node_id] = (doc_ent, max(0.8, 1.8 - rank_idx * 0.3))

        # Also extract entities mentioned inside top vector chunks
        if vector_items:
            combined_passage_text = " ".join(v.text[:600] for v in vector_items[:3])
            for ent, score in match_entities_to_query(
                query=combined_passage_text,
                graph_store=self.graph_store,
                max_seed_entities=4,
                include_documents=False,
            ):
                if ent.entity_id not in seed_map:
                    seed_map[ent.entity_id] = (ent, score * 0.65)

        seeds = sorted(seed_map.values(), key=lambda x: -x[1])[:10]

        # 3. Traverse relevant graph relationships
        visited_entities, relationships, doc_support = traverse_from_seeds(
            graph_store=self.graph_store,
            seed_entities=seeds,
            max_depth=depth,
            max_nodes=node_cap,
        )

        # 4. Convert graph-discovered document support into EvidenceItems
        ranked_graph_docs = sorted(
            doc_support.items(),
            key=lambda kv: (-float(kv[1]["score"]), kv[0]),
        )[: max(k * 2, 10)]

        graph_items: List[EvidenceItem] = []
        for doc_id, info in ranked_graph_docs:
            doc = self.document_store.get_document(doc_id)
            if doc is None:
                continue
            graph_items.append(
                EvidenceItem(
                    doc_id=doc.doc_id,
                    chunk_id=None,
                    title=doc.title,
                    source_system=doc.source_system,
                    text=select_relevant_excerpt(doc, query),
                    score=float(info["score"]),
                    retrieval_channel="graph",
                    graph_score=float(info["score"]),
                    matched_entities=sorted(info["matched_entities"]),  # type: ignore[arg-type]
                    supporting_paths=list(info["paths"]),  # type: ignore[arg-type]
                    created_at=doc.created_at,
                    metadata={"doc_type": doc.doc_type or doc.source_system},
                )
            )

        # 5. Deduplicate and rank combined evidence
        fused_evidence = rank_and_deduplicate_hybrid_evidence(
            vector_items=vector_items,
            graph_items=graph_items,
            vector_weight=self.vector_weight,
            graph_weight=self.graph_weight,
            top_k=k,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        notes = [
            f"Fused {len(vector_items)} vector chunks with {len(graph_items)} graph-supported docs "
            f"(weights: vector={self.vector_weight:.2f}, graph={self.graph_weight:.2f})."
        ]

        return RetrievalResult(
            architecture="hybrid_graph_rag",
            query=query,
            evidence=fused_evidence,
            matched_entities=visited_entities[:node_cap],
            graph_relationships=relationships,
            retrieval_time_ms=elapsed_ms,
            notes=notes,
        )
