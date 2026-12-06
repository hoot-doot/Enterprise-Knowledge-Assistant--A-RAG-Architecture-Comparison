"""API endpoint integration tests via FastAPI TestClient."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_health_and_stats_endpoints() -> None:
    r_health = client.get("/health")
    assert r_health.status_code == 200
    data = r_health.json()
    assert data["status"] == "ok"
    assert data["vector_chunks_indexed"] > 0
    assert data["graph_nodes"] > 0

    r_stats = client.get("/stats")
    assert r_stats.status_code == 200
    stats = r_stats.json()
    assert stats["documents_count"] > 0
    assert stats["questions_count"] > 0
    assert stats["source_systems_count"] == 9


def test_ask_compare_document_and_graph_endpoints() -> None:
    # Ask without LLM to keep test deterministic and fast
    r_ask = client.post(
        "/ask",
        json={
            "question": "What are the default size limits for multipart file uploads?",
            "architecture": "hybrid_graph_rag",
            "top_k": 3,
            "use_llm": False,
        },
    )
    assert r_ask.status_code == 200
    ask_data = r_ask.json()
    assert ask_data["architecture"] == "hybrid_graph_rag"
    assert len(ask_data["citations"]) >= 1
    cited_doc_id = ask_data["citations"][0]["doc_id"]

    # Document endpoint
    r_doc = client.get(f"/documents/{cited_doc_id}")
    assert r_doc.status_code == 200
    assert r_doc.json()["doc_id"] == cited_doc_id

    # 404 on unknown doc
    assert client.get("/documents/dsid_does_not_exist").status_code == 404

    # Compare endpoint
    r_cmp = client.post(
        "/compare",
        json={
            "question": "What are the default size limits for multipart file uploads?",
            "top_k": 3,
            "use_llm": False,
        },
    )
    assert r_cmp.status_code == 200
    cmp_data = r_cmp.json()
    assert set(cmp_data["results"].keys()) == {"vector_rag", "graph_rag", "hybrid_graph_rag"}

    # Graph search & entity detail (query actual constructed graph)
    r_search = client.get("/graph/search", params={"entity_type": "Customer", "limit": 5})
    assert r_search.status_code == 200
    entities = r_search.json()["entities"]
    if not entities:
        r_search = client.get("/graph/search", params={"limit": 5})
        entities = r_search.json()["entities"]
    assert len(entities) >= 1
    eid = entities[0]["entity_id"]

    r_ent = client.get(f"/graph/entity/{eid}")
    assert r_ent.status_code == 200
    assert r_ent.json()["entity"]["entity_id"] == eid

    # Validation error on empty question
    r_bad = client.post("/ask", json={"question": "", "architecture": "vector_rag"})
    assert r_bad.status_code == 422


def test_evaluate_results_endpoint() -> None:
    r_eval = client.get("/evaluate/results")
    assert r_eval.status_code == 200
    assert "summary" in r_eval.json()
