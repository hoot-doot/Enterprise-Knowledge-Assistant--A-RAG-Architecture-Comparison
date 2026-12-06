"""Persistent NetworkX knowledge graph store with GraphML serialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import networkx as nx

from app.models import EntityRecord, RelationshipRecord


class GraphStore:
    """Manages loading, persisting, and querying the NetworkX knowledge graph."""

    def __init__(self, graph_path: Path):
        self.graph_path = Path(graph_path)
        self.graph_path.parent.mkdir(parents=True, exist_ok=True)
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()
        if self.graph_path.exists():
            self.load()

    def clear(self) -> None:
        self.graph = nx.MultiDiGraph()

    def add_entity(self, entity: EntityRecord) -> None:
        """Insert or merge entity node without duplicating node IDs."""
        if self.graph.has_node(entity.entity_id):
            node = self.graph.nodes[entity.entity_id]
            existing_docs = set(node.get("source_doc_ids", []))
            existing_docs.update(entity.source_doc_ids)
            node["source_doc_ids"] = sorted(existing_docs)
            attrs = dict(node.get("attributes", {}))
            attrs.update(entity.attributes)
            node["attributes"] = attrs
            # Upgrade provenance if structured metadata also confirms this entity
            if entity.provenance == "structured_metadata":
                node["provenance"] = "structured_metadata"
        else:
            self.graph.add_node(
                entity.entity_id,
                name=entity.name,
                normalized_name=entity.normalized_name,
                entity_type=entity.entity_type,
                provenance=entity.provenance,
                source_doc_ids=sorted(set(entity.source_doc_ids)),
                attributes=dict(entity.attributes),
            )

    def add_relationship(self, rel: RelationshipRecord) -> None:
        """Insert or merge relationship edge keyed by rel.rel_id."""
        if not self.graph.has_node(rel.source_entity_id) or not self.graph.has_node(
            rel.target_entity_id
        ):
            return

        if self.graph.has_edge(rel.source_entity_id, rel.target_entity_id, key=rel.rel_id):
            edge = self.graph[rel.source_entity_id][rel.target_entity_id][rel.rel_id]
            existing_docs = set(edge.get("source_doc_ids", []))
            existing_docs.update(rel.source_doc_ids)
            edge["source_doc_ids"] = sorted(existing_docs)
            if rel.provenance == "structured_metadata":
                edge["provenance"] = "structured_metadata"
                edge["confidence"] = max(float(edge.get("confidence", 0.5)), rel.confidence)
        else:
            self.graph.add_edge(
                rel.source_entity_id,
                rel.target_entity_id,
                key=rel.rel_id,
                rel_id=rel.rel_id,
                relationship_type=rel.relationship_type,
                provenance=rel.provenance,
                confidence=float(rel.confidence),
                source_doc_ids=sorted(set(rel.source_doc_ids)),
                attributes=dict(rel.attributes),
            )

    def save(self) -> None:
        """Persist graph to GraphML by JSON-serializing list/dict attributes."""
        export_g = nx.MultiDiGraph()
        for node_id, data in self.graph.nodes(data=True):
            export_g.add_node(
                str(node_id),
                name=str(data.get("name", "")),
                normalized_name=str(data.get("normalized_name", "")),
                entity_type=str(data.get("entity_type", "Entity")),
                provenance=str(data.get("provenance", "structured_metadata")),
                source_doc_ids_json=json.dumps(data.get("source_doc_ids", []), ensure_ascii=False),
                attributes_json=json.dumps(data.get("attributes", {}), ensure_ascii=False),
            )
        for u, v, key, data in self.graph.edges(keys=True, data=True):
            export_g.add_edge(
                str(u),
                str(v),
                key=str(key),
                rel_id=str(data.get("rel_id", key)),
                relationship_type=str(data.get("relationship_type", "RELATED_TO")),
                provenance=str(data.get("provenance", "structured_metadata")),
                confidence=float(data.get("confidence", 1.0)),
                source_doc_ids_json=json.dumps(data.get("source_doc_ids", []), ensure_ascii=False),
                attributes_json=json.dumps(data.get("attributes", {}), ensure_ascii=False),
            )
        nx.write_graphml(export_g, str(self.graph_path))

    def load(self) -> None:
        """Load GraphML and restore Python list/dict attributes."""
        if not self.graph_path.exists():
            self.graph = nx.MultiDiGraph()
            return
        raw_g = nx.read_graphml(str(self.graph_path))
        restored = nx.MultiDiGraph()
        for node_id, data in raw_g.nodes(data=True):
            restored.add_node(
                node_id,
                name=data.get("name", node_id),
                normalized_name=data.get("normalized_name", str(data.get("name", "")).lower()),
                entity_type=data.get("entity_type", "Entity"),
                provenance=data.get("provenance", "structured_metadata"),
                source_doc_ids=json.loads(data.get("source_doc_ids_json", "[]")),
                attributes=json.loads(data.get("attributes_json", "{}")),
            )
        for u, v, key, data in raw_g.edges(keys=True, data=True):
            restored.add_edge(
                u,
                v,
                key=data.get("rel_id", str(key)),
                rel_id=data.get("rel_id", str(key)),
                relationship_type=data.get("relationship_type", "RELATED_TO"),
                provenance=data.get("provenance", "structured_metadata"),
                confidence=float(data.get("confidence", 1.0)),
                source_doc_ids=json.loads(data.get("source_doc_ids_json", "[]")),
                attributes=json.loads(data.get("attributes_json", "{}")),
            )
        self.graph = restored

    def get_entity(self, entity_id: str) -> Optional[EntityRecord]:
        if not self.graph.has_node(entity_id):
            return None
        d = self.graph.nodes[entity_id]
        return EntityRecord(
            entity_id=entity_id,
            name=d.get("name", entity_id),
            normalized_name=d.get("normalized_name", ""),
            entity_type=d.get("entity_type", "Entity"),
            provenance=d.get("provenance", "structured_metadata"),
            source_doc_ids=list(d.get("source_doc_ids", [])),
            attributes=dict(d.get("attributes", {})),
        )

    def stats(self) -> Dict[str, Any]:
        node_types: Dict[str, int] = {}
        for _, data in self.graph.nodes(data=True):
            t = data.get("entity_type", "Unknown")
            node_types[t] = node_types.get(t, 0) + 1
        rel_types: Dict[str, int] = {}
        for _, _, _, data in self.graph.edges(keys=True, data=True):
            t = data.get("relationship_type", "Unknown")
            rel_types[t] = rel_types.get(t, 0) + 1
        return {
            "num_nodes": self.graph.number_of_nodes(),
            "num_edges": self.graph.number_of_edges(),
            "entity_types": node_types,
            "relationship_types": rel_types,
        }
