"""Tests for entity extraction, graph construction, traversal, and all 3 RAG retrievers."""

from __future__ import annotations

from pathlib import Path

from app.config import get_settings
from app.graph.builder import build_knowledge_graph
from app.graph.extraction import build_employee_lookup, extract_from_document, parse_person_identity
from app.graph.traversal import match_entities_to_query, traverse_from_seeds
from app.models import DocumentRecord
from app.services import get_service
from app.storage.graph_store import GraphStore


def test_entity_extraction_and_homonym_separation() -> None:
    emp_lookup = build_employee_lookup(
        {
            "Engineering": [
                {
                    "name": "Maya Chen",
                    "title": "Staff Engineer",
                    "email": "maya.chen@redwoodinference.com",
                }
            ]
        }
    )
    # Same name with external email must NOT merge with internal Redwood employee
    id_internal, _, _ = parse_person_identity("Maya Chen", "confluence", emp_lookup)
    id_external, _, _ = parse_person_identity(
        "Maya Chen <maya.chen@externalcorp.com>", "gmail", emp_lookup
    )
    assert id_internal != id_external

    doc = DocumentRecord(
        doc_id="dsid_graph_001",
        source_system="jira",
        relative_path="jira/SUP-999.json",
        title="High latency on LexiHealth dedicated pool",
        content="See related ticket ENG-4129 and Maya Chen notes.",
        doc_type="Support Request",
        created_at="2026-03-01",
        metadata={
            "key": "SUP-999",
            "reporter": "Maya Chen",
            "customer_company": "LexiHealth",
            "linked_issues": ["ENG-4129"],
            "components": ["kv-cache"],
        },
    )
    ents, rels = extract_from_document(doc, emp_lookup)
    ent_types = {e.entity_type for e in ents}
    assert {"Document", "Person", "Customer", "Issue", "Product"}.issubset(ent_types)
    provenances = {r.provenance for r in rels}
    assert "structured_metadata" in provenances
    assert "pattern_extracted" in provenances


def test_graph_construction_persistence_and_traversal(tmp_path: Path) -> None:
    docs = [
        DocumentRecord(
            doc_id="dsid_g1",
            source_system="jira",
            relative_path="jira/1.json",
            title="LexiHealth KV Cache Latency Incident",
            content="Tracked under SUP-101 and linked to ENG-202.",
            metadata={
                "key": "SUP-101",
                "customer_company": "LexiHealth",
                "linked_issues": ["ENG-202"],
            },
        ),
        DocumentRecord(
            doc_id="dsid_g2",
            source_system="github",
            relative_path="github/2.json",
            title="Fix KV cache prefetch regression",
            content="Addresses ENG-202 for LexiHealth latency.",
            metadata={
                "pr_number": "555",
                "linked_linear": ["ENG-202"],
                "author": "Priya Nair",
            },
        ),
    ]
    gpath = tmp_path / "test_graph.graphml"
    gs = GraphStore(gpath)
    stats = build_knowledge_graph(docs, gs, tmp_path / "proc", force_rebuild=True)
    assert stats["num_nodes"] > 0
    assert stats["num_edges"] > 0
    assert (tmp_path / "proc" / "entities.jsonl").exists()
    assert (tmp_path / "proc" / "relationships.jsonl").exists()

    # Reload persisted GraphML from disk
    gs_reloaded = GraphStore(gpath)
    assert gs_reloaded.graph.number_of_nodes() == stats["num_nodes"]

    seeds = match_entities_to_query("What happened with LexiHealth SUP-101?", gs_reloaded)
    assert len(seeds) >= 1
    visited, rels, doc_support = traverse_from_seeds(gs_reloaded, seeds, max_depth=2, max_nodes=20)
    assert len(visited) >= 1
    assert len(rels) >= 1
    assert "dsid_g1" in doc_support


def test_three_distinct_retrieval_architectures_and_multidoc() -> None:
    svc = get_service()
    questions = svc.document_store.load_questions()
    assert len(questions) > 0

    # Pick one single-doc basic question and one multi-doc project_related question
    basic_q = next(q for q in questions if q.question_type == "basic" and q.expected_doc_ids)
    multi_q = next(q for q in questions if q.question_type == "project_related" and len(q.expected_doc_ids) > 1)
    unans_q = next(q for q in questions if q.question_type == "info_not_found")

    for q in (basic_q, multi_q):
        vec = svc.vector_retriever.retrieve(q.question, top_k=5)
        grp = svc.graph_retriever.retrieve(q.question, top_k=5)
        hyb = svc.hybrid_retriever.retrieve(q.question, top_k=5)

        assert vec.architecture == "vector_rag"
        assert vec.graph_relationships == []
        assert grp.architecture == "graph_rag"
        assert hyb.architecture == "hybrid_graph_rag"
        assert len(vec.evidence) > 0
        assert len(hyb.evidence) > 0

    # Verify missing evidence / unanswerable handling
    res_unans = svc.ask(unans_q.question, architecture="hybrid_graph_rag", use_llm=False)
    assert res_unans.generation_mode == "retrieval_only_fallback"
    retrieved_ids = {e.doc_id for e in res_unans.evidence}
    for cit in res_unans.citations:
        assert cit.doc_id in retrieved_ids
