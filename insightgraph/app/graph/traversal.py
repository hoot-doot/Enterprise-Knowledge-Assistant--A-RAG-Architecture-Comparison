"""Bounded graph entity matching and neighborhood traversal."""

from __future__ import annotations

import math
import re
from collections import deque
from typing import Any, Dict, List, Set, Tuple

from app.models import EntityRecord, GraphPathSummary
from app.storage.graph_store import GraphStore


_STOPWORDS = {
    "what", "which", "when", "where", "who", "whom", "whose", "why", "how",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "could", "should", "can", "may",
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "about", "into", "through", "during", "between",
    "that", "this", "these", "those", "their", "there", "they", "it", "its",
    "new", "old", "using", "used", "across", "any", "all", "more", "most",
    "redwood", "inference", "document", "documents", "issue", "issues", "team",
}

_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{1,}")
_TICKET_RE = re.compile(r"\b(?:ENG|DES|SUP|INT|PM|RED|PROD|OPS|SEC|INFRA|DOCS|HB|CRM)-\d+\b", re.I)


def extract_query_terms(query: str) -> List[str]:
    """Extract informative query terms and ticket identifiers."""
    tickets = [t.lower() for t in _TICKET_RE.findall(query)]
    tokens = [t.lower() for t in _TOKEN_RE.findall(query)]
    filtered = [t for t in tokens if t not in _STOPWORDS and len(t) >= 3]
    seen: Set[str] = set()
    ordered: List[str] = []
    for t in tickets + filtered:
        if t not in seen:
            seen.add(t)
            ordered.append(t)
    return ordered


def match_entities_to_query(
    query: str,
    graph_store: GraphStore,
    max_seed_entities: int = 8,
    include_documents: bool = False,
) -> List[Tuple[EntityRecord, float]]:
    """
    Match natural-language query terms against knowledge graph nodes.

    Returns list of (EntityRecord, match_score) sorted descending.
    """
    query_lower = query.lower()
    terms = extract_query_terms(query)
    if not terms:
        return []

    term_set = set(terms)
    scored: List[Tuple[EntityRecord, float]] = []

    for node_id, data in graph_store.graph.nodes(data=True):
        etype = data.get("entity_type", "Entity")
        if not include_documents and etype == "Document":
            continue

        norm_name = str(data.get("normalized_name", "")).lower().strip()
        if not norm_name or len(norm_name) < 2:
            continue

        score = 0.0
        # Exact full entity name appearing in query gets strongest boost
        if len(norm_name) >= 4 and re.search(rf"\b{re.escape(norm_name)}\b", query_lower):
            score += 3.0 + min(2.0, len(norm_name.split()) * 0.6)
        else:
            name_tokens = {
                t for t in _TOKEN_RE.findall(norm_name) if t not in _STOPWORDS and len(t) >= 3
            }
            if not name_tokens:
                continue
            overlap = term_set & name_tokens
            if overlap:
                coverage = len(overlap) / len(name_tokens)
                # Require substantial overlap for multi-word names, or exact single-token match
                if len(overlap) >= 2 or coverage >= 0.5:
                    score += len(overlap) * 1.1 + coverage

        if score > 0:
            # Slight preference for higher-value entity types over generic topic tags
            type_weight = {
                "Issue": 1.35,
                "Customer": 1.3,
                "Person": 1.2,
                "Project": 1.2,
                "Product": 1.1,
                "Organization": 1.1,
                "Department": 1.0,
                "Communication": 1.0,
                "Topic": 0.75,
                "Document": 0.9,
            }.get(etype, 1.0)
            scored.append((graph_store.get_entity(node_id), round(score * type_weight, 4)))  # type: ignore[arg-type]

    scored.sort(key=lambda x: (-x[1], -len(x[0].source_doc_ids), x[0].entity_id))
    return scored[:max_seed_entities]


def traverse_from_seeds(
    graph_store: GraphStore,
    seed_entities: List[Tuple[EntityRecord, float]],
    max_depth: int = 2,
    max_nodes: int = 25,
) -> Tuple[List[EntityRecord], List[GraphPathSummary], Dict[str, Dict[str, object]]]:
    """
    Bounded BFS traversal over the knowledge graph starting from seed entities.

    Returns:
    - visited_entities: list of EntityRecord
    - relationships: list of GraphPathSummary
    - doc_scores: mapping doc_id -> {score, matched_entities, paths}
    """
    g = graph_store.graph
    if not seed_entities or g.number_of_nodes() == 0:
        return [], [], {}

    visited_depth: Dict[str, int] = {}
    queue: deque[Tuple[str, int, float]] = deque()
    seed_scores: Dict[str, float] = {}

    for ent, s in seed_entities:
        if g.has_node(ent.entity_id):
            visited_depth[ent.entity_id] = 0
            seed_scores[ent.entity_id] = s
            queue.append((ent.entity_id, 0, s))

    visited_entities: List[EntityRecord] = []
    relationships: List[GraphPathSummary] = []
    seen_rel_keys: Set[Tuple[str, str, str]] = set()
    doc_evidence: Dict[str, Dict[str, object]] = {}

    def record_doc_support(
        doc_id: str,
        weight: float,
        entity_name: str,
        path_desc: str,
    ) -> None:
        if doc_id not in doc_evidence:
            doc_evidence[doc_id] = {
                "score": 0.0,
                "matched_entities": set(),
                "paths": [],
            }
        entry = doc_evidence[doc_id]
        entry["score"] = float(entry["score"]) + weight
        entry["matched_entities"].add(entity_name)  # type: ignore[union-attr]
        paths: List[str] = entry["paths"]  # type: ignore[assignment]
        if path_desc and path_desc not in paths and len(paths) < 5:
            paths.append(path_desc)

    while queue and len(visited_entities) < max_nodes:
        curr_id, depth, curr_score = queue.popleft()
        ent = graph_store.get_entity(curr_id)
        if ent is None:
            continue
        visited_entities.append(ent)

        # Direct document support from non-document entities or document node itself
        decay = 1.0 / (1.0 + 0.65 * depth)
        doc_fanout_damp = 1.0 / math.log2(2.0 + len(ent.source_doc_ids))
        for doc_id in ent.source_doc_ids:
            record_doc_support(
                doc_id,
                weight=curr_score * decay * doc_fanout_damp * (1.5 if ent.entity_type != "Topic" else 0.65),
                entity_name=ent.name,
                path_desc=f"{ent.entity_type}:{ent.name} (depth {depth})",
            )

        if depth >= max_depth:
            continue

        # Inspect outgoing and incoming edges within degree cap
        neighbors: List[Tuple[str, str, str, Dict[str, Any]]] = []
        for _, v, _, edata in g.out_edges(curr_id, keys=True, data=True):
            neighbors.append((curr_id, v, "out", edata))
        for u, _, _, edata in g.in_edges(curr_id, keys=True, data=True):
            neighbors.append((u, curr_id, "in", edata))

        # Prioritize structured metadata edges over pattern-extracted edges
        neighbors.sort(
            key=lambda item: (
                0 if item[3].get("provenance") == "structured_metadata" else 1,
                -float(item[3].get("confidence", 0.5)),
            )
        )

        for src_id, tgt_id, direction, edata in neighbors[:12]:
            other_id = tgt_id if direction == "out" else src_id
            src_data = g.nodes[src_id]
            tgt_data = g.nodes[tgt_id]
            rel_type = edata.get("relationship_type", "RELATED_TO")
            prov = edata.get("provenance", "structured_metadata")

            rel_key = (src_id, rel_type, tgt_id)
            if rel_key not in seen_rel_keys:
                seen_rel_keys.add(rel_key)
                relationships.append(
                    GraphPathSummary(
                        source_id=src_id,
                        source_name=src_data.get("name", src_id),
                        source_type=src_data.get("entity_type", "Entity"),
                        relationship_type=rel_type,
                        target_id=tgt_id,
                        target_name=tgt_data.get("name", tgt_id),
                        target_type=tgt_data.get("entity_type", "Entity"),
                        provenance=prov,
                        source_doc_ids=list(edata.get("source_doc_ids", [])),
                    )
                )

            path_str = (
                f"{src_data.get('name', src_id)} -[{rel_type} ({prov})]-> "
                f"{tgt_data.get('name', tgt_id)}"
            )
            edge_weight = curr_score * decay * (0.9 if prov == "structured_metadata" else 0.65)
            for doc_id in edata.get("source_doc_ids", []):
                record_doc_support(
                    doc_id,
                    weight=edge_weight,
                    entity_name=src_data.get("name", src_id)
                    if direction == "in"
                    else tgt_data.get("name", tgt_id),
                    path_desc=path_str,
                )

            if other_id not in visited_depth and (len(visited_entities) + len(queue)) < max_nodes:
                visited_depth[other_id] = depth + 1
                queue.append((other_id, depth + 1, curr_score * 0.7))

    return visited_entities, relationships[:40], doc_evidence
