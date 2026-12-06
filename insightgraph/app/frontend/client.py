"""Frontend service adapter supporting direct service calls or FastAPI HTTP."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import requests
import streamlit as st

from app.config import get_settings
from app.models import ArchitectureType
from app.services import InsightGraphService, get_service


USE_HTTP_BACKEND = os.getenv("INSIGHTGRAPH_USE_HTTP", "0").lower() in {"1", "true", "yes"}


@st.cache_resource
def get_local_service() -> InsightGraphService:
    """Cached local InsightGraphService for single-process Streamlit runs."""
    return get_service()


class FrontendClient:
    """Unified client for Streamlit pages (HTTP API or in-process service)."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.use_http = USE_HTTP_BACKEND
        self.base_url = os.getenv("API_BASE_URL", self.settings.api_base_url).rstrip("/")

    def get_stats(self) -> Dict[str, Any]:
        if self.use_http:
            r = requests.get(f"{self.base_url}/stats", timeout=15)
            r.raise_for_status()
            return r.json()
        return get_local_service().get_stats()

    def ask(
        self,
        question: str,
        architecture: ArchitectureType,
        top_k: int = 5,
        traversal_depth: int = 2,
        use_llm: bool = True,
    ) -> Dict[str, Any]:
        if self.use_http:
            r = requests.post(
                f"{self.base_url}/ask",
                json={
                    "question": question,
                    "architecture": architecture,
                    "top_k": top_k,
                    "traversal_depth": traversal_depth,
                    "use_llm": use_llm,
                },
                timeout=90,
            )
            r.raise_for_status()
            return r.json()
        return (
            get_local_service()
            .ask(
                question=question,
                architecture=architecture,
                top_k=top_k,
                traversal_depth=traversal_depth,
                use_llm=use_llm,
            )
            .model_dump()
        )

    def compare(
        self,
        question: str,
        top_k: int = 5,
        traversal_depth: int = 2,
        use_llm: bool = True,
    ) -> Dict[str, Any]:
        if self.use_http:
            r = requests.post(
                f"{self.base_url}/compare",
                json={
                    "question": question,
                    "top_k": top_k,
                    "traversal_depth": traversal_depth,
                    "use_llm": use_llm,
                },
                timeout=120,
            )
            r.raise_for_status()
            return r.json()
        raw = get_local_service().compare(
            question=question,
            top_k=top_k,
            traversal_depth=traversal_depth,
            use_llm=use_llm,
        )
        raw["results"] = {k: v.model_dump() for k, v in raw["results"].items()}
        return raw

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        if self.use_http:
            r = requests.get(f"{self.base_url}/documents/{doc_id}", timeout=15)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
        doc = get_local_service().document_store.get_document(doc_id)
        return doc.model_dump() if doc else None

    def search_entities(
        self,
        query: str = "",
        entity_type: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        if self.use_http:
            params: Dict[str, Any] = {"q": query, "limit": limit}
            if entity_type:
                params["entity_type"] = entity_type
            r = requests.get(f"{self.base_url}/graph/search", params=params, timeout=15)
            r.raise_for_status()
            return r.json().get("entities", [])
        return get_local_service().search_graph_entities(
            query=query, entity_type=entity_type, limit=limit
        )

    def get_entity_detail(self, entity_id: str) -> Optional[Dict[str, Any]]:
        if self.use_http:
            r = requests.get(f"{self.base_url}/graph/entity/{entity_id}", timeout=15)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
        return get_local_service().get_graph_entity(entity_id)

    def load_questions(self) -> List[Dict[str, Any]]:
        return [q.model_dump() for q in get_local_service().document_store.load_questions()]

    def run_evaluation(
        self,
        max_questions: Optional[int] = None,
        use_llm: bool = True,
        resume: bool = True,
    ) -> Dict[str, Any]:
        if self.use_http:
            r = requests.post(
                f"{self.base_url}/evaluate",
                json={"max_questions": max_questions, "use_llm": use_llm, "resume": resume},
                timeout=600,
            )
            r.raise_for_status()
            return r.json()
        return get_local_service().run_evaluation(
            max_questions=max_questions,
            use_llm=use_llm,
            resume=resume,
        )

    def get_evaluation_results(
        self,
        architecture: Optional[str] = None,
        category: Optional[str] = None,
    ) -> Dict[str, Any]:
        if self.use_http:
            params: Dict[str, str] = {}
            if architecture:
                params["architecture"] = architecture
            if category:
                params["category"] = category
            r = requests.get(f"{self.base_url}/evaluate/results", params=params, timeout=30)
            r.raise_for_status()
            return r.json()
        return get_local_service().get_evaluation_results(
            architecture=architecture, category=category
        )

    def update_human_review(
        self,
        question_id: str,
        architecture: str,
        score: float,
        notes: str,
    ) -> bool:
        return get_local_service().update_human_review(
            question_id=question_id,
            architecture=architecture,
            human_review_score=score,
            human_review_notes=notes,
        )

    def get_evaluation_csv_bytes(self) -> Optional[bytes]:
        csv_path = get_local_service().get_evaluation_csv_path()
        if csv_path.exists():
            return csv_path.read_bytes()
        return None
