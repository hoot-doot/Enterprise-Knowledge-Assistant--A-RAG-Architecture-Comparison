"""Shared application service container decoupling core logic from FastAPI/Streamlit."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import Settings, get_settings
from app.evaluation.reporting import build_evaluation_summary, export_results_csv
from app.evaluation.runner import load_existing_records, run_benchmark_evaluation, save_records
from app.generation.llm import AnswerGenerator
from app.ingestion.pipeline import run_ingestion_pipeline
from app.models import ArchitectureType, GenerationResponse
from app.retrieval.graph_rag import GraphRAGRetriever
from app.retrieval.hybrid_rag import HybridGraphRAGRetriever
from app.retrieval.vector_rag import VectorRAGRetriever
from app.storage.document_store import DocumentStore
from app.storage.graph_store import GraphStore
from app.storage.vector_store import VectorStore


class InsightGraphService:
    """Orchestrates storage, retrieval, generation, graph inspection, and evaluation."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.document_store = DocumentStore(self.settings.processed_dir)
        self.vector_store = VectorStore(
            persist_dir=self.settings.vector_dir,
            embedding_model_name=self.settings.embedding_model,
            collection_name=self.settings.chroma_collection_name,
        )
        self.graph_store = GraphStore(self.settings.graph_file)
        self.generator = AnswerGenerator(self.settings)

        self.vector_retriever = VectorRAGRetriever(
            vector_store=self.vector_store,
            default_top_k=self.settings.top_k,
        )
        self.graph_retriever = GraphRAGRetriever(
            graph_store=self.graph_store,
            document_store=self.document_store,
            default_top_k=self.settings.top_k,
            default_depth=self.settings.graph_traversal_depth,
            default_max_nodes=self.settings.graph_max_nodes,
        )
        self.hybrid_retriever = HybridGraphRAGRetriever(
            vector_store=self.vector_store,
            graph_store=self.graph_store,
            document_store=self.document_store,
            default_top_k=self.settings.top_k,
            default_depth=self.settings.graph_traversal_depth,
            default_max_nodes=self.settings.graph_max_nodes,
            vector_weight=self.settings.hybrid_vector_weight,
            graph_weight=self.settings.hybrid_graph_weight,
        )

    def reload_stores(self) -> None:
        """Refresh cached document and graph stores after ingestion."""
        self.document_store.invalidate_cache()
        self.graph_store.load()

    def get_health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "app_name": self.settings.app_name,
            "version": self.settings.app_version,
            "llm_configured": self.settings.has_llm_key,
            "llm_provider": self.settings.llm_provider,
            "llm_model": self.settings.llm_model,
            "vector_chunks_indexed": self.vector_store.count(),
            "graph_nodes": self.graph_store.graph.number_of_nodes(),
            "graph_edges": self.graph_store.graph.number_of_edges(),
        }

    def get_stats(self) -> Dict[str, Any]:
        docs = self.document_store.load_documents()
        questions = self.document_store.load_questions()
        manifest = self.document_store.load_manifest()
        graph_stats = self.graph_store.stats()
        source_systems = sorted({d.source_system for d in docs})
        indexed_chunks = self.vector_store.count()

        if docs and indexed_chunks > 0 and graph_stats["num_nodes"] > 0:
            indexing_status = "ready"
        elif docs or indexed_chunks > 0:
            indexing_status = "partial"
        else:
            indexing_status = "not_indexed"

        return {
            "indexing_status": indexing_status,
            "documents_count": len(docs),
            "chunks_count": indexed_chunks,
            "questions_count": len(questions),
            "entities_count": graph_stats["num_nodes"],
            "relationships_count": graph_stats["num_edges"],
            "source_systems_count": len(source_systems),
            "source_systems": source_systems,
            "entity_types": graph_stats["entity_types"],
            "relationship_types": graph_stats["relationship_types"],
            "architectures": ["vector_rag", "graph_rag", "hybrid_graph_rag"],
            "recommended_architecture": "hybrid_graph_rag",
            "llm_configured": self.settings.has_llm_key,
            "llm_model": self.settings.llm_model,
            "embedding_model": self.settings.embedding_model,
            "manifest": {
                "random_seed": manifest.get("random_seed"),
                "category_distribution": manifest.get("category_distribution", {}),
                "source_distribution": manifest.get("source_distribution", {}),
                "selected_question_evidence_status": manifest.get(
                    "selected_question_evidence_status", {}
                ),
            },
        }

    def ingest(
        self,
        sample_questions: Optional[int] = None,
        extra_coverage_docs: Optional[int] = None,
        seed: Optional[int] = None,
        force_rebuild: bool = False,
    ) -> Dict[str, Any]:
        res = run_ingestion_pipeline(
            settings=self.settings,
            sample_questions=sample_questions,
            extra_coverage_docs=extra_coverage_docs,
            seed=seed,
            force_rebuild=force_rebuild,
        )
        self.reload_stores()
        return res

    def ask(
        self,
        question: str,
        architecture: ArchitectureType = "hybrid_graph_rag",
        top_k: Optional[int] = None,
        traversal_depth: Optional[int] = None,
        use_llm: bool = True,
    ) -> GenerationResponse:
        if architecture == "vector_rag":
            ret = self.vector_retriever.retrieve(question, top_k=top_k)
        elif architecture == "graph_rag":
            ret = self.graph_retriever.retrieve(
                question, top_k=top_k, traversal_depth=traversal_depth
            )
        else:
            ret = self.hybrid_retriever.retrieve(
                question, top_k=top_k, traversal_depth=traversal_depth
            )
        return self.generator.generate(question, ret, use_llm=use_llm)

    def compare(
        self,
        question: str,
        top_k: Optional[int] = None,
        traversal_depth: Optional[int] = None,
        use_llm: bool = True,
    ) -> Dict[str, Any]:
        results: Dict[str, GenerationResponse] = {}
        for arch in ("vector_rag", "graph_rag", "hybrid_graph_rag"):
            results[arch] = self.ask(
                question=question,
                architecture=arch,  # type: ignore[arg-type]
                top_k=top_k,
                traversal_depth=traversal_depth,
                use_llm=use_llm,
            )

        # Check if question matches a benchmark question with a reference answer
        matched_q = None
        q_norm = question.strip().lower()
        for q in self.document_store.load_questions():
            if q.question.strip().lower() == q_norm:
                matched_q = q
                break

        comparison_metrics: Dict[str, Any] = {}
        all_doc_sets = {
            arch: {c.doc_id for c in resp.citations} for arch, resp in results.items()
        }
        union_docs = set().union(*all_doc_sets.values()) if all_doc_sets else set()

        for arch, resp in results.items():
            doc_ids = all_doc_sets[arch]
            entry: Dict[str, Any] = {
                "unique_documents_count": len(doc_ids),
                "retrieved_doc_ids": sorted(doc_ids),
                "retrieval_time_ms": resp.retrieval_time_ms,
                "generation_time_ms": resp.generation_time_ms,
                "total_time_ms": resp.total_time_ms,
                "evidence_coverage_vs_union": round(
                    len(doc_ids) / len(union_docs), 4
                )
                if union_docs
                else 0.0,
                "relationships_count": len(resp.graph_relationships),
                "generation_mode": resp.generation_mode,
            }
            if matched_q is not None:
                from app.evaluation.metrics import evaluate_single_response

                eval_row = evaluate_single_response(matched_q, resp)
                entry["automated_precision"] = eval_row["retrieval_precision"]
                entry["automated_recall"] = eval_row["retrieval_recall"]
                entry["automated_correctness"] = eval_row["answer_correctness"]
                entry["automated_faithfulness"] = eval_row["faithfulness"]
                entry["reference_answer"] = matched_q.gold_answer
            comparison_metrics[arch] = entry

        return {
            "question": question,
            "has_reference_answer": matched_q is not None,
            "reference_answer": matched_q.gold_answer if matched_q else None,
            "expected_doc_ids": matched_q.expected_doc_ids if matched_q else None,
            "results": results,
            "comparison_metrics": comparison_metrics,
        }

    def get_graph_entity(self, entity_id: str) -> Optional[Dict[str, Any]]:
        entity = self.graph_store.get_entity(entity_id)
        if entity is None:
            return None
        g = self.graph_store.graph
        connections: List[Dict[str, Any]] = []
        for _, target, _, data in g.out_edges(entity_id, keys=True, data=True):
            tdata = g.nodes[target]
            connections.append(
                {
                    "direction": "outgoing",
                    "relationship_type": data.get("relationship_type", "RELATED_TO"),
                    "provenance": data.get("provenance", "structured_metadata"),
                    "target_id": target,
                    "target_name": tdata.get("name", target),
                    "target_type": tdata.get("entity_type", "Entity"),
                    "source_doc_ids": list(data.get("source_doc_ids", [])),
                }
            )
        for src, _, _, data in g.in_edges(entity_id, keys=True, data=True):
            sdata = g.nodes[src]
            connections.append(
                {
                    "direction": "incoming",
                    "relationship_type": data.get("relationship_type", "RELATED_TO"),
                    "provenance": data.get("provenance", "structured_metadata"),
                    "target_id": src,
                    "target_name": sdata.get("name", src),
                    "target_type": sdata.get("entity_type", "Entity"),
                    "source_doc_ids": list(data.get("source_doc_ids", [])),
                }
            )

        linked_docs = [
            {
                "doc_id": d.doc_id,
                "title": d.title,
                "source_system": d.source_system,
                "created_at": d.created_at,
            }
            for d in self.document_store.get_documents_by_ids(entity.source_doc_ids)
        ]

        return {
            "entity": entity.model_dump(),
            "connections": connections,
            "linked_documents": linked_docs,
        }

    def search_graph_entities(
        self,
        query: str = "",
        entity_type: Optional[str] = None,
        limit: int = 40,
    ) -> List[Dict[str, Any]]:
        q_lower = query.strip().lower()
        matches: List[Dict[str, Any]] = []
        g = self.graph_store.graph
        for node_id, data in g.nodes(data=True):
            etype = data.get("entity_type", "Entity")
            if entity_type and etype != entity_type:
                continue
            name = str(data.get("name", node_id))
            if q_lower and q_lower not in name.lower() and q_lower not in node_id.lower():
                continue
            matches.append(
                {
                    "entity_id": node_id,
                    "name": name,
                    "entity_type": etype,
                    "provenance": data.get("provenance", "structured_metadata"),
                    "degree": g.degree(node_id),
                    "source_doc_count": len(data.get("source_doc_ids", [])),
                }
            )
        matches.sort(key=lambda x: (-x["degree"], x["name"]))
        return matches[:limit]

    def run_evaluation(
        self,
        max_questions: Optional[int] = None,
        architectures: Optional[List[ArchitectureType]] = None,
        use_llm: bool = True,
        resume: bool = True,
        top_k: Optional[int] = None,
        sleep_between_llm_calls: float = 0.0,
    ) -> Dict[str, Any]:
        return run_benchmark_evaluation(
            document_store=self.document_store,
            vector_retriever=self.vector_retriever,
            graph_retriever=self.graph_retriever,
            hybrid_retriever=self.hybrid_retriever,
            generator=self.generator,
            evaluation_dir=self.settings.evaluation_dir,
            architectures=architectures,
            max_questions=max_questions,
            use_llm=use_llm,
            resume=resume,
            top_k=top_k or self.settings.top_k,
            sleep_between_llm_calls=sleep_between_llm_calls,
        )

    def get_evaluation_results(
        self,
        architecture: Optional[str] = None,
        category: Optional[str] = None,
    ) -> Dict[str, Any]:
        results_jsonl = self.settings.evaluation_dir / "eval_results.jsonl"
        records = list(load_existing_records(results_jsonl).values())
        if architecture and architecture != "all":
            records = [r for r in records if r.get("architecture") == architecture]
        if category and category != "all":
            records = [r for r in records if r.get("question_category") == category]
        summary = build_evaluation_summary(records)
        return {
            "summary": summary,
            "records": records,
        }

    def update_human_review(
        self,
        question_id: str,
        architecture: str,
        human_review_score: float,
        human_review_notes: str = "",
    ) -> bool:
        results_jsonl = self.settings.evaluation_dir / "eval_results.jsonl"
        records = load_existing_records(results_jsonl)
        key = (question_id, architecture)
        if key not in records:
            return False
        records[key]["human_review_score"] = human_review_score
        records[key]["human_review_notes"] = human_review_notes
        save_records(results_jsonl, records)
        export_results_csv(
            list(records.values()),
            self.settings.evaluation_dir / "eval_results.csv",
        )
        return True

    def get_evaluation_csv_path(self) -> Path:
        results_jsonl = self.settings.evaluation_dir / "eval_results.jsonl"
        csv_path = self.settings.evaluation_dir / "eval_results.csv"
        if not csv_path.exists() and results_jsonl.exists():
            records = list(load_existing_records(results_jsonl).values())
            export_results_csv(records, csv_path)
        return csv_path


@lru_cache(maxsize=1)
def get_service() -> InsightGraphService:
    """Singleton service instance for API routes."""
    return InsightGraphService(get_settings())
