"""Knowledge graph construction and JSONL artifact persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from app.graph.extraction import build_employee_lookup, extract_from_document
from app.models import DocumentRecord, EntityRecord, RelationshipRecord
from app.storage.graph_store import GraphStore


def build_knowledge_graph(
    documents: List[DocumentRecord],
    graph_store: GraphStore,
    processed_dir: Path,
    employee_departments: Dict[str, List[Dict[str, Any]]] | None = None,
    force_rebuild: bool = True,
) -> Dict[str, Any]:
    """
    Build persistent knowledge graph from processed documents and export entities/relationships JSONL.
    """
    if force_rebuild:
        graph_store.clear()

    employee_lookup = build_employee_lookup(employee_departments or {})

    merged_entities: Dict[str, EntityRecord] = {}
    merged_rels: Dict[str, RelationshipRecord] = {}

    for doc in documents:
        ents, rels = extract_from_document(doc, employee_lookup)
        for ent in ents:
            graph_store.add_entity(ent)
            if ent.entity_id not in merged_entities:
                merged_entities[ent.entity_id] = ent.model_copy(deep=True)
            else:
                existing = merged_entities[ent.entity_id]
                existing.source_doc_ids = sorted(
                    set(existing.source_doc_ids) | set(ent.source_doc_ids)
                )
                existing.attributes.update(ent.attributes)
                if ent.provenance == "structured_metadata":
                    existing.provenance = "structured_metadata"

        for rel in rels:
            graph_store.add_relationship(rel)
            if rel.rel_id not in merged_rels:
                merged_rels[rel.rel_id] = rel.model_copy(deep=True)
            else:
                existing_rel = merged_rels[rel.rel_id]
                existing_rel.source_doc_ids = sorted(
                    set(existing_rel.source_doc_ids) | set(rel.source_doc_ids)
                )
                if rel.provenance == "structured_metadata":
                    existing_rel.provenance = "structured_metadata"

    graph_store.save()

    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    with open(processed_dir / "entities.jsonl", "w", encoding="utf-8") as f:
        for ent in sorted(merged_entities.values(), key=lambda e: e.entity_id):
            f.write(json.dumps(ent.model_dump(), ensure_ascii=False) + "\n")

    with open(processed_dir / "relationships.jsonl", "w", encoding="utf-8") as f:
        for rel in sorted(merged_rels.values(), key=lambda r: r.rel_id):
            f.write(json.dumps(rel.model_dump(), ensure_ascii=False) + "\n")

    stats = graph_store.stats()
    return stats
