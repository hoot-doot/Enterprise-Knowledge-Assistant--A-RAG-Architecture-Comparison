"""End-to-end ingestion pipeline: sampling, loading, chunking, vector indexing, and graph building."""

from __future__ import annotations

from typing import Any, Dict

from app.config import Settings
from app.graph.builder import build_knowledge_graph
from app.ingestion.chunking import chunk_documents
from app.ingestion.loader import RedwoodDatasetLoader
from app.ingestion.sampling import build_deterministic_sample
from app.storage.document_store import DocumentStore
from app.storage.graph_store import GraphStore
from app.storage.vector_store import VectorStore


def run_ingestion_pipeline(
    settings: Settings,
    sample_questions: int | None = None,
    extra_coverage_docs: int | None = None,
    seed: int | None = None,
    force_rebuild: bool = False,
) -> Dict[str, Any]:
    """Run sampling (if needed or forced), chunking, Chroma indexing, and GraphML building."""
    loader = RedwoodDatasetLoader(settings.dataset_dir)
    doc_store = DocumentStore(settings.processed_dir)

    should_resample = force_rebuild or not (
        doc_store.documents_path.exists()
        and doc_store.questions_path.exists()
        and doc_store.manifest_path.exists()
    )

    if should_resample:
        manifest = build_deterministic_sample(
            loader=loader,
            output_dir=settings.processed_dir,
            sample_questions=sample_questions or settings.sample_questions,
            extra_coverage_docs=(
                extra_coverage_docs
                if extra_coverage_docs is not None
                else settings.extra_coverage_docs
            ),
            seed=seed if seed is not None else settings.random_seed,
        )
        doc_store.invalidate_cache()
    else:
        manifest = doc_store.load_manifest()

    documents = doc_store.load_documents()
    chunks = chunk_documents(
        documents,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    vector_store = VectorStore(
        persist_dir=settings.vector_dir,
        embedding_model_name=settings.embedding_model,
        collection_name=settings.chroma_collection_name,
    )
    vector_stats = vector_store.index_chunks(chunks, force_rebuild=force_rebuild)

    employee_depts = loader.load_employee_directory()
    graph_store = GraphStore(settings.graph_file)
    graph_stats = build_knowledge_graph(
        documents=documents,
        graph_store=graph_store,
        processed_dir=settings.processed_dir,
        employee_departments=employee_depts,
        force_rebuild=True,
    )

    return {
        "resampled": should_resample,
        "documents_count": len(documents),
        "chunks_count": len(chunks),
        "questions_count": len(doc_store.load_questions()),
        "vector_index": vector_stats,
        "knowledge_graph": graph_stats,
        "manifest_summary": {
            "random_seed": manifest.get("random_seed"),
            "selected_question_count": manifest.get("selected_question_count"),
            "selected_document_count": manifest.get("selected_document_count"),
            "source_distribution": manifest.get("source_distribution", {}),
            "category_distribution": manifest.get("category_distribution", {}),
        },
    }
