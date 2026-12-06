"""Persistent local store for processed documents, questions, and sampling manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.models import DocumentRecord, QuestionRecord


class DocumentStore:
    """Manages processed JSONL documents, benchmark questions, and sampling manifest."""

    def __init__(self, processed_dir: Path):
        self.processed_dir = Path(processed_dir)
        self.documents_path = self.processed_dir / "documents.jsonl"
        self.questions_path = self.processed_dir / "questions.jsonl"
        self.manifest_path = self.processed_dir / "sampling_manifest.json"
        self._docs_cache: Optional[Dict[str, DocumentRecord]] = None
        self._questions_cache: Optional[List[QuestionRecord]] = None

    def invalidate_cache(self) -> None:
        self._docs_cache = None
        self._questions_cache = None

    def load_documents(self) -> List[DocumentRecord]:
        """Load all processed documents."""
        if self._docs_cache is None:
            docs: Dict[str, DocumentRecord] = {}
            if self.documents_path.exists():
                with open(self.documents_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        rec = DocumentRecord.model_validate_json(line)
                        docs[rec.doc_id] = rec
            self._docs_cache = docs
        return list(self._docs_cache.values())

    def get_document(self, doc_id: str) -> Optional[DocumentRecord]:
        """Fetch a single processed document by ID."""
        if self._docs_cache is None:
            self.load_documents()
        assert self._docs_cache is not None
        return self._docs_cache.get(doc_id)

    def get_documents_by_ids(self, doc_ids: List[str]) -> List[DocumentRecord]:
        """Fetch documents preserving requested ID order where available."""
        if self._docs_cache is None:
            self.load_documents()
        assert self._docs_cache is not None
        return [self._docs_cache[d] for d in doc_ids if d in self._docs_cache]

    def load_questions(self) -> List[QuestionRecord]:
        """Load sampled benchmark questions."""
        if self._questions_cache is None:
            qs: List[QuestionRecord] = []
            if self.questions_path.exists():
                with open(self.questions_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        qs.append(QuestionRecord.model_validate_json(line))
            self._questions_cache = qs
        return list(self._questions_cache)

    def load_manifest(self) -> Dict[str, Any]:
        """Load sampling_manifest.json if present."""
        if not self.manifest_path.exists():
            return {}
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)
