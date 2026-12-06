"""Shared Pydantic data models for InsightGraph."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


ArchitectureType = Literal["vector_rag", "graph_rag", "hybrid_graph_rag"]


class DocumentRecord(BaseModel):
    """Normalized enterprise document record."""

    doc_id: str
    source_system: str
    relative_path: str
    title: str
    content: str
    doc_type: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ChunkRecord(BaseModel):
    """Text chunk derived from a normalized document."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    total_chunks: int
    source_system: str
    title: str
    text: str
    token_count: int
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class QuestionRecord(BaseModel):
    """Benchmark question record."""

    question_id: str
    question_type: str
    source_types: List[str] = Field(default_factory=list)
    question: str
    expected_doc_ids: List[str] = Field(default_factory=list)
    gold_answer: str = ""
    answer_facts: List[str] = Field(default_factory=list)
    evidence_status: str = "unknown"


class EntityRecord(BaseModel):
    """Normalized knowledge graph entity."""

    entity_id: str
    name: str
    normalized_name: str
    entity_type: str
    provenance: str = "structured_metadata"
    source_doc_ids: List[str] = Field(default_factory=list)
    attributes: Dict[str, Any] = Field(default_factory=dict)


class RelationshipRecord(BaseModel):
    """Normalized knowledge graph relationship."""

    rel_id: str
    source_entity_id: str
    target_entity_id: str
    relationship_type: str
    provenance: str = "structured_metadata"
    confidence: float = 1.0
    source_doc_ids: List[str] = Field(default_factory=list)
    attributes: Dict[str, Any] = Field(default_factory=dict)


class EvidenceItem(BaseModel):
    """Retrieved evidence unit returned by a retrieval pipeline."""

    doc_id: str
    chunk_id: Optional[str] = None
    title: str
    source_system: str
    text: str
    score: float
    retrieval_channel: Literal["vector", "graph", "hybrid"]
    vector_score: Optional[float] = None
    graph_score: Optional[float] = None
    matched_entities: List[str] = Field(default_factory=list)
    supporting_paths: List[str] = Field(default_factory=list)
    created_at: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class CitationItem(BaseModel):
    """Verified citation referencing a retrieved source document."""

    doc_id: str
    title: str
    source_system: str
    chunk_id: Optional[str] = None
    score: float


class GraphPathSummary(BaseModel):
    """Human-readable summary of a graph relationship."""

    source_id: str
    source_name: str
    source_type: str
    relationship_type: str
    target_id: str
    target_name: str
    target_type: str
    provenance: str
    source_doc_ids: List[str] = Field(default_factory=list)


class RetrievalResult(BaseModel):
    """Output from a retrieval architecture before or with generation."""

    architecture: ArchitectureType
    query: str
    evidence: List[EvidenceItem] = Field(default_factory=list)
    matched_entities: List[EntityRecord] = Field(default_factory=list)
    graph_relationships: List[GraphPathSummary] = Field(default_factory=list)
    retrieval_time_ms: float = 0.0
    notes: List[str] = Field(default_factory=list)


class GenerationResponse(BaseModel):
    """Full response returned by /ask or generation pipeline."""

    architecture: ArchitectureType
    question: str
    answer: str
    generation_mode: Literal["llm", "retrieval_only_fallback"]
    llm_model: Optional[str] = None
    insufficient_evidence: bool = False
    error: Optional[str] = None
    citations: List[CitationItem] = Field(default_factory=list)
    evidence: List[EvidenceItem] = Field(default_factory=list)
    matched_entities: List[EntityRecord] = Field(default_factory=list)
    graph_relationships: List[GraphPathSummary] = Field(default_factory=list)
    retrieval_time_ms: float = 0.0
    generation_time_ms: float = 0.0
    total_time_ms: float = 0.0
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    estimated_cost_usd: Optional[float] = None


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    architecture: ArchitectureType = "hybrid_graph_rag"
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    traversal_depth: Optional[int] = Field(default=None, ge=1, le=4)
    use_llm: bool = True


class CompareRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    traversal_depth: Optional[int] = Field(default=None, ge=1, le=4)
    use_llm: bool = True


class IngestRequest(BaseModel):
    sample_questions: Optional[int] = Field(default=None, ge=1, le=500)
    extra_coverage_docs: Optional[int] = Field(default=None, ge=0, le=500)
    seed: Optional[int] = None
    force_rebuild: bool = False


class EvaluateRequest(BaseModel):
    max_questions: Optional[int] = Field(default=None, ge=1, le=500)
    architectures: Optional[List[ArchitectureType]] = None
    use_llm: bool = True
    resume: bool = True
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
