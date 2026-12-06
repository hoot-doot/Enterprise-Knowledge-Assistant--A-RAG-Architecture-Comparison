"""Token-aware, boundary-preserving document chunking."""

from __future__ import annotations

import re
from typing import List

from app.models import ChunkRecord, DocumentRecord


_TOKEN_SPAN_RE = re.compile(r"\S+\s*")


def count_tokens_approx(text: str) -> int:
    """Approximate token count deterministically using whitespace-delimited units."""
    if not text:
        return 0
    return len(_TOKEN_SPAN_RE.findall(text))


def chunk_document(
    doc: DocumentRecord,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> List[ChunkRecord]:
    """
    Split a normalized document into overlapping chunks with full source traceability.

    Preserves title/source header context in every chunk so isolated chunks remain
    interpretable during retrieval and LLM generation.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    body = (doc.content or "").strip()
    if not body:
        body = doc.title

    spans = list(_TOKEN_SPAN_RE.finditer(body))
    if not spans:
        spans = []

    raw_chunks: List[str] = []
    if len(spans) <= chunk_size:
        raw_chunks.append(body)
    else:
        step = max(1, chunk_size - chunk_overlap)
        start_idx = 0
        while start_idx < len(spans):
            end_idx = min(len(spans), start_idx + chunk_size)
            char_start = spans[start_idx].start()
            char_end = spans[end_idx - 1].end()
            piece = body[char_start:char_end].strip()
            if piece:
                raw_chunks.append(piece)
            if end_idx >= len(spans):
                break
            start_idx += step

    total_chunks = len(raw_chunks)
    header = f"[Source: {doc.source_system} | DocID: {doc.doc_id} | Title: {doc.title}]"

    chunks: List[ChunkRecord] = []
    for idx, piece in enumerate(raw_chunks):
        chunk_text = f"{header}\n{piece}"
        chunks.append(
            ChunkRecord(
                chunk_id=f"{doc.doc_id}__chunk_{idx:04d}",
                doc_id=doc.doc_id,
                chunk_index=idx,
                total_chunks=total_chunks,
                source_system=doc.source_system,
                title=doc.title,
                text=chunk_text,
                token_count=count_tokens_approx(chunk_text),
                created_at=doc.created_at,
                updated_at=doc.updated_at,
                metadata={
                    "doc_type": doc.doc_type or doc.source_system,
                    "relative_path": doc.relative_path,
                },
            )
        )
    return chunks


def chunk_documents(
    docs: List[DocumentRecord],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> List[ChunkRecord]:
    """Chunk a collection of documents."""
    all_chunks: List[ChunkRecord] = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
    return all_chunks
