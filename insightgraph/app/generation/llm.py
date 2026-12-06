"""Shared grounded answer generator with Gemini API and retrieval-only fallback."""

from __future__ import annotations

import time
from typing import List, Optional, Tuple

from google import genai
from google.genai import types

from app.config import Settings
from app.generation.prompts import SYSTEM_PROMPT, build_rag_prompt
from app.models import CitationItem, EvidenceItem, GenerationResponse, RetrievalResult


_INSUFFICIENT_PHRASES = (
    "insufficient evidence",
    "not enough information",
    "does not contain information",
    "no retrieved evidence",
    "cannot be answered from the retrieved",
    "evidence does not specify",
    "not mentioned in the retrieved",
)


def build_verified_citations(evidence: List[EvidenceItem]) -> List[CitationItem]:
    """Create deduplicated citations strictly from retrieved evidence documents."""
    seen: set[str] = set()
    citations: List[CitationItem] = []
    for item in evidence:
        if not item.doc_id or item.doc_id in seen:
            continue
        seen.add(item.doc_id)
        citations.append(
            CitationItem(
                doc_id=item.doc_id,
                title=item.title,
                source_system=item.source_system,
                chunk_id=item.chunk_id,
                score=item.score,
            )
        )
    return citations


def build_retrieval_only_answer(
    retrieval: RetrievalResult,
    reason: str,
) -> str:
    """Produce a structured retrieval-only response when LLM generation is unavailable."""
    if not retrieval.evidence:
        return (
            f"**Notice**: Answer generation is unavailable ({reason}), and no matching evidence "
            f"documents were retrieved for this query.\n\n"
            f"**Uncertainty / Missing Information**: No supporting documents found in the indexed corpus."
        )

    lines = [
        f"**Notice**: Answer generation is unavailable ({reason}). "
        f"Showing top {len(retrieval.evidence)} retrieved evidence documents for manual inspection.\n",
        "**Top Retrieved Evidence**:",
    ]
    for idx, item in enumerate(retrieval.evidence, start=1):
        snippet = item.text.replace("\n", " ")[:360].strip()
        lines.append(
            f"{idx}. **[{item.doc_id} | {item.source_system}]** *{item.title}* "
            f"(score={item.score:.3f}): {snippet}..."
        )

    if retrieval.graph_relationships:
        lines.append("\n**Relevant Entity Relationships**:")
        for rel in retrieval.graph_relationships[:8]:
            lines.append(
                f"- {rel.source_name} ({rel.source_type}) -[{rel.relationship_type} | {rel.provenance}]-> "
                f"{rel.target_name} ({rel.target_type})"
            )

    return "\n".join(lines)


class AnswerGenerator:
    """Shared generation service across Vector RAG, GraphRAG, and Hybrid GraphRAG."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._client: Optional[genai.Client] = None
        if settings.has_llm_key and settings.llm_provider.lower() == "gemini":
            self._client = genai.Client(api_key=settings.llm_api_key)

    def _call_gemini(self, prompt: str) -> Tuple[str, Optional[int], Optional[int]]:
        assert self._client is not None
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            try:
                response = self._client.models.generate_content(
                    model=self.settings.llm_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=self.settings.llm_temperature,
                        max_output_tokens=self.settings.llm_max_output_tokens,
                    ),
                )
                text = (response.text or "").strip()
                input_tokens = None
                output_tokens = None
                usage = getattr(response, "usage_metadata", None)
                if usage is not None:
                    input_tokens = getattr(usage, "prompt_token_count", None)
                    output_tokens = getattr(usage, "candidates_token_count", None)
                return text, input_tokens, output_tokens
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                if ("429" in msg or "resource_exhausted" in msg or "503" in msg) and attempt < 2:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise
        raise last_exc  # type: ignore[misc]

    def generate(
        self,
        question: str,
        retrieval: RetrievalResult,
        use_llm: bool = True,
    ) -> GenerationResponse:
        """Generate an evidence-grounded answer or fall back cleanly to retrieval-only output."""
        t0 = time.perf_counter()
        citations = build_verified_citations(retrieval.evidence)

        if not retrieval.evidence:
            # Handle zero retrieved evidence explicitly without hallucinating
            if use_llm and self._client is not None:
                answer = (
                    "**Direct Answer**: Insufficient evidence. No matching documents or graph "
                    "entities were retrieved from the indexed corpus for this question.\n\n"
                    "**Supporting Evidence**: None retrieved.\n\n"
                    "**Uncertainty / Missing Information**: Supporting documents are either absent "
                    "from the dataset or outside the indexed sample."
                )
                mode = "llm"
            else:
                answer = build_retrieval_only_answer(
                    retrieval, reason="LLM disabled or API key not configured"
                )
                mode = "retrieval_only_fallback"

            gen_ms = round((time.perf_counter() - t0) * 1000, 2)
            return GenerationResponse(
                architecture=retrieval.architecture,
                question=question,
                answer=answer,
                generation_mode=mode,
                llm_model=self.settings.llm_model if mode == "llm" else None,
                insufficient_evidence=True,
                citations=[],
                evidence=[],
                matched_entities=retrieval.matched_entities,
                graph_relationships=retrieval.graph_relationships,
                retrieval_time_ms=retrieval.retrieval_time_ms,
                generation_time_ms=gen_ms,
                total_time_ms=round(retrieval.retrieval_time_ms + gen_ms, 2),
            )

        if not use_llm or self._client is None:
            reason = (
                "LLM generation disabled for request"
                if not use_llm
                else "No LLM API key configured"
            )
            answer = build_retrieval_only_answer(retrieval, reason=reason)
            gen_ms = round((time.perf_counter() - t0) * 1000, 2)
            return GenerationResponse(
                architecture=retrieval.architecture,
                question=question,
                answer=answer,
                generation_mode="retrieval_only_fallback",
                llm_model=None,
                insufficient_evidence=False,
                citations=citations,
                evidence=retrieval.evidence,
                matched_entities=retrieval.matched_entities,
                graph_relationships=retrieval.graph_relationships,
                retrieval_time_ms=retrieval.retrieval_time_ms,
                generation_time_ms=gen_ms,
                total_time_ms=round(retrieval.retrieval_time_ms + gen_ms, 2),
            )

        prompt = build_rag_prompt(
            question=question,
            evidence=retrieval.evidence,
            graph_relationships=retrieval.graph_relationships,
        )

        error_msg: Optional[str] = None
        input_tokens: Optional[int] = None
        output_tokens: Optional[int] = None
        mode = "llm"

        try:
            answer, input_tokens, output_tokens = self._call_gemini(prompt)
            if not answer:
                raise RuntimeError("Empty response from Gemini API")
        except Exception as exc:
            error_msg = f"LLM API call failed: {type(exc).__name__}: {exc}"
            answer = build_retrieval_only_answer(retrieval, reason=error_msg)
            mode = "retrieval_only_fallback"

        gen_ms = round((time.perf_counter() - t0) * 1000, 2)
        lower_ans = answer.lower()
        insufficient = any(p in lower_ans for p in _INSUFFICIENT_PHRASES)

        return GenerationResponse(
            architecture=retrieval.architecture,
            question=question,
            answer=answer,
            generation_mode=mode,  # type: ignore[arg-type]
            llm_model=self.settings.llm_model if mode == "llm" else None,
            insufficient_evidence=insufficient,
            error=error_msg,
            citations=citations,
            evidence=retrieval.evidence,
            matched_entities=retrieval.matched_entities,
            graph_relationships=retrieval.graph_relationships,
            retrieval_time_ms=retrieval.retrieval_time_ms,
            generation_time_ms=gen_ms,
            total_time_ms=round(retrieval.retrieval_time_ms + gen_ms, 2),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            # Cost left None unless deterministic per-token billing tier is configured
            estimated_cost_usd=None,
        )
