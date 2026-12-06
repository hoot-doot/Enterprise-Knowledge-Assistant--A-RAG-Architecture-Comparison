"""Persistent ChromaDB vector store with SentenceTransformer embeddings."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from app.models import ChunkRecord


class VectorStore:
    """Manages local embeddings and persistent ChromaDB storage."""

    def __init__(
        self,
        persist_dir: Path,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        collection_name: str = "insightgraph_chunks",
    ):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_model_name = embedding_model_name
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._model: Optional[SentenceTransformer] = None
        self._collection = self._get_or_create_collection()

    def _get_or_create_collection(self):
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            try:
                self._model = SentenceTransformer(
                    self.embedding_model_name, local_files_only=True
                )
            except Exception:
                self._model = SentenceTransformer(self.embedding_model_name)
        return self._model

    def count(self) -> int:
        return self._collection.count()

    def reset(self) -> None:
        """Delete and recreate the Chroma collection."""
        try:
            self._client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self._collection = self._get_or_create_collection()

    def index_chunks(
        self,
        chunks: List[ChunkRecord],
        force_rebuild: bool = False,
        batch_size: int = 64,
    ) -> Dict[str, int]:
        """
        Embed and store chunks in ChromaDB idempotently.

        If force_rebuild is False, already-indexed chunk_ids are skipped so
        re-running ingestion does not create duplicate records.
        """
        if force_rebuild:
            self.reset()

        existing_ids: set[str] = set()
        if not force_rebuild and self._collection.count() > 0:
            existing = self._collection.get(include=[])
            existing_ids = set(existing.get("ids") or [])

        to_index = [c for c in chunks if c.chunk_id not in existing_ids]
        skipped = len(chunks) - len(to_index)

        if not to_index:
            return {"indexed": 0, "skipped": skipped, "total": self._collection.count()}

        for start in range(0, len(to_index), batch_size):
            batch = to_index[start : start + batch_size]
            texts = [c.text for c in batch]
            embeddings = self.model.encode(
                texts,
                show_progress_bar=False,
                normalize_embeddings=True,
            ).tolist()
            ids = [c.chunk_id for c in batch]
            metadatas = [
                {
                    "doc_id": c.doc_id,
                    "chunk_index": c.chunk_index,
                    "total_chunks": c.total_chunks,
                    "source_system": c.source_system,
                    "title": c.title[:300],
                    "created_at": c.created_at or "",
                    "updated_at": c.updated_at or "",
                    "doc_type": str(c.metadata.get("doc_type") or ""),
                }
                for c in batch
            ]
            self._collection.upsert(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
            )

        return {
            "indexed": len(to_index),
            "skipped": skipped,
            "total": self._collection.count(),
        }

    def query(
        self,
        query_text: str,
        top_k: int = 5,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Perform cosine similarity search over stored chunk embeddings."""
        total = self._collection.count()
        if total == 0:
            return []

        n_results = min(top_k, total)
        q_emb = self.model.encode(
            [query_text],
            show_progress_bar=False,
            normalize_embeddings=True,
        ).tolist()

        kwargs: Dict[str, Any] = {
            "query_embeddings": q_emb,
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        res = self._collection.query(**kwargs)
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        hits: List[Dict[str, Any]] = []
        for chunk_id, text, meta, dist in zip(ids, docs, metas, dists):
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            hits.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": meta.get("doc_id", ""),
                    "title": meta.get("title", ""),
                    "source_system": meta.get("source_system", ""),
                    "created_at": meta.get("created_at") or None,
                    "text": text,
                    "score": round(similarity, 4),
                    "metadata": meta,
                }
            )
        return hits
