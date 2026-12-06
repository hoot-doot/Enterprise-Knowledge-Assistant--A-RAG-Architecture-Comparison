"""FastAPI REST endpoints for InsightGraph."""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from app.models import AskRequest, CompareRequest, EvaluateRequest, IngestRequest
from app.services import get_service

logger = logging.getLogger("insightgraph.api")

router = APIRouter()


@router.get("/health")
def health_check():
    """Return application and service health status."""
    svc = get_service()
    return svc.get_health()


@router.get("/stats")
def get_stats():
    """Return indexing, sampling, and knowledge graph statistics."""
    svc = get_service()
    return svc.get_stats()


@router.post("/ingest")
def trigger_ingest(req: IngestRequest):
    """Start or update document sampling, vector indexing, and graph construction."""
    svc = get_service()
    try:
        return svc.ingest(
            sample_questions=req.sample_questions,
            extra_coverage_docs=req.extra_coverage_docs,
            seed=req.seed,
            force_rebuild=req.force_rebuild,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Ingestion failed")
        raise HTTPException(status_code=500, detail=f"Ingestion error: {exc}") from exc


@router.post("/ask")
def ask_question(req: AskRequest):
    """Submit a natural-language question to one selected retrieval architecture."""
    svc = get_service()
    if svc.vector_store.count() == 0 and svc.graph_store.graph.number_of_nodes() == 0:
        raise HTTPException(
            status_code=503,
            detail="Knowledge stores are empty. Run ingestion before querying.",
        )
    return svc.ask(
        question=req.question,
        architecture=req.architecture,
        top_k=req.top_k,
        traversal_depth=req.traversal_depth,
        use_llm=req.use_llm,
    )


@router.post("/compare")
def compare_architectures(req: CompareRequest):
    """Submit the same question to Vector RAG, GraphRAG, and Hybrid GraphRAG."""
    svc = get_service()
    if svc.vector_store.count() == 0 and svc.graph_store.graph.number_of_nodes() == 0:
        raise HTTPException(
            status_code=503,
            detail="Knowledge stores are empty. Run ingestion before querying.",
        )
    return svc.compare(
        question=req.question,
        top_k=req.top_k,
        traversal_depth=req.traversal_depth,
        use_llm=req.use_llm,
    )


@router.get("/graph/search")
def search_graph_entities(
    q: str = Query(default="", max_length=200),
    entity_type: Optional[str] = Query(default=None),
    limit: int = Query(default=40, ge=1, le=200),
):
    """Search knowledge graph entities by name or type."""
    svc = get_service()
    return {
        "entities": svc.search_graph_entities(query=q, entity_type=entity_type, limit=limit)
    }


@router.get("/graph/entity/{entity_id:path}")
def get_graph_entity(entity_id: str):
    """Return entity details, connected relationships, and linked source documents."""
    svc = get_service()
    detail = svc.get_graph_entity(entity_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Entity not found: {entity_id}")
    return detail


@router.get("/documents/{document_id}")
def get_document(document_id: str):
    """Return normalized document metadata and full text content."""
    svc = get_service()
    doc = svc.document_store.get_document(document_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document not found: {document_id}")
    return doc


@router.post("/evaluate")
def run_evaluation(req: EvaluateRequest):
    """Execute reproducible benchmark evaluation across architectures."""
    svc = get_service()
    if not svc.document_store.load_questions():
        raise HTTPException(
            status_code=503,
            detail="No benchmark questions loaded. Run ingestion first.",
        )
    return svc.run_evaluation(
        max_questions=req.max_questions,
        architectures=req.architectures,
        use_llm=req.use_llm,
        resume=req.resume,
        top_k=req.top_k,
    )


@router.get("/evaluate/results")
def get_evaluation_results(
    architecture: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
):
    """Return evaluation summary and filtered per-question metrics."""
    svc = get_service()
    return svc.get_evaluation_results(architecture=architecture, category=category)


@router.get("/evaluate/export")
def export_evaluation_csv():
    """Export evaluation results as CSV."""
    svc = get_service()
    csv_path = svc.get_evaluation_csv_path()
    if not csv_path.exists():
        raise HTTPException(
            status_code=404,
            detail="No evaluation results available to export yet.",
        )
    return FileResponse(
        path=str(csv_path),
        media_type="text/csv",
        filename="insightgraph_evaluation_results.csv",
    )
