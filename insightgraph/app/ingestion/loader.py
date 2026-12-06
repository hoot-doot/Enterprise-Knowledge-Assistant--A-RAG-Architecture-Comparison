"""Flexible dataset loader for EnterpriseRAG-Bench (Redwood Inference)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from app.ingestion.preprocessing import (
    extract_doc_type,
    extract_metadata,
    extract_timestamps,
    extract_title_and_content,
)
from app.models import DocumentRecord, QuestionRecord


class RedwoodDatasetLoader:
    """Loads benchmark questions, UUID index, and source documents from Redwood Inference."""

    def __init__(self, dataset_dir: Path):
        self.dataset_dir = Path(dataset_dir)
        self.generated_dir = self.dataset_dir / "generated_data"
        self.sources_dir = self.generated_dir / "sources"
        self.uuid_index_path = self.generated_dir / "uuid_index.json"
        self.questions_path = self.dataset_dir / "questions.jsonl"
        self.extra_questions_path = self.dataset_dir / "extra_questions.jsonl"
        self.employee_directory_path = self.generated_dir / "employee_directory.yaml"
        self._uuid_index: Optional[Dict[str, str]] = None

    def validate_dataset_exists(self) -> None:
        if not self.dataset_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.dataset_dir}")
        if not self.questions_path.exists():
            raise FileNotFoundError(f"Questions file not found: {self.questions_path}")
        if not self.uuid_index_path.exists():
            raise FileNotFoundError(f"UUID index not found: {self.uuid_index_path}")

    def load_uuid_index(self) -> Dict[str, str]:
        """Load mapping from dataset_doc_uuid -> relative source path."""
        if self._uuid_index is None:
            with open(self.uuid_index_path, "r", encoding="utf-8") as f:
                self._uuid_index = json.load(f)
        return self._uuid_index

    def load_questions(self, include_extra: bool = False) -> List[QuestionRecord]:
        """Load benchmark questions from questions.jsonl (and optionally extra_questions.jsonl)."""
        questions: List[QuestionRecord] = []
        paths = [self.questions_path]
        if include_extra and self.extra_questions_path.exists():
            paths.append(self.extra_questions_path)

        for path in paths:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    raw = json.loads(line)
                    questions.append(
                        QuestionRecord(
                            question_id=raw["question_id"],
                            question_type=raw.get("question_type", "unknown"),
                            source_types=raw.get("source_types") or [],
                            question=raw["question"],
                            expected_doc_ids=raw.get("expected_doc_ids") or [],
                            gold_answer=raw.get("gold_answer") or "",
                            answer_facts=raw.get("answer_facts") or [],
                        )
                    )
        return questions

    def load_employee_directory(self) -> Dict[str, List[Dict[str, Any]]]:
        """Load Redwood employee directory YAML if present."""
        if not self.employee_directory_path.exists():
            return {}
        with open(self.employee_directory_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return data.get("departments", {})

    def load_document_by_id(self, doc_id: str) -> Optional[DocumentRecord]:
        """Load and normalize a single document by its UUID."""
        uidx = self.load_uuid_index()
        rel_path = uidx.get(doc_id)
        if not rel_path:
            return None
        file_path = self.sources_dir / rel_path
        if not file_path.exists():
            return None
        return self.load_document_file(file_path, rel_path=rel_path, doc_id_override=doc_id)

    def load_document_file(
        self,
        file_path: Path,
        rel_path: Optional[str] = None,
        doc_id_override: Optional[str] = None,
    ) -> DocumentRecord:
        """Load and normalize a single JSON or text document file."""
        if rel_path is None:
            try:
                rel_path = str(file_path.relative_to(self.sources_dir))
            except ValueError:
                rel_path = file_path.name

        source_system = rel_path.split("/")[0] if "/" in rel_path else "unknown"

        if file_path.suffix.lower() == ".json":
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                raw_doc = json.load(f)
            doc_id = str(raw_doc.get("dataset_doc_uuid") or doc_id_override or rel_path)
            title, content = extract_title_and_content(raw_doc, fallback_title=file_path.stem)
            created_at, updated_at = extract_timestamps(raw_doc)
            doc_type = extract_doc_type(raw_doc, source_system)
            metadata = extract_metadata(raw_doc)
        else:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
            doc_id = str(doc_id_override or rel_path)
            title = file_path.stem
            content = text.strip()
            created_at, updated_at = None, None
            doc_type = file_path.suffix.lstrip(".") or "text"
            metadata = {}

        return DocumentRecord(
            doc_id=doc_id,
            source_system=source_system,
            relative_path=rel_path,
            title=title,
            content=content,
            doc_type=doc_type,
            created_at=created_at,
            updated_at=updated_at,
            metadata=metadata,
        )
