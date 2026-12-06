"""Prompt templates for grounded enterprise RAG generation."""

from __future__ import annotations

from typing import List

from app.models import EvidenceItem, GraphPathSummary


SYSTEM_PROMPT = """You are InsightGraph, an evidence-grounded enterprise knowledge assistant.

STRICT RULES:
1. Answer ONLY using the retrieved evidence documents and graph relationships provided below.
2. Do NOT invent, assume, or extrapolate facts not present in the retrieved evidence.
3. Clearly distinguish documented facts (and structured metadata) from pattern-extracted links or interpretation.
4. If retrieved documents contain conflicting or contradictory information, explicitly highlight the conflict and cite both sources.
5. If the retrieved evidence is insufficient or does not answer the question, explicitly state that the available evidence is insufficient and explain what is missing.
6. Cite actual Document IDs (e.g., [dsid_...]) and source system names (e.g., confluence, jira, slack) inline and in your References section. NEVER invent or alter document IDs.
7. Keep the response concise, structured, and easy to verify.

Required Output Structure:
- **Direct Answer**: Clear answer grounded in the retrieved evidence (or explicit statement of insufficient evidence).
- **Supporting Evidence**: Bullet points summarizing key facts with inline citations like `[dsid_xxxx | source_system]`.
- **Relevant Entity Relationships**: Key relationships from the knowledge graph if applicable (distinguish `structured_metadata` from `pattern_extracted`).
- **Uncertainty / Missing Information**: Note any gaps, ambiguities, or conflicting statements if present (otherwise state "None identified in retrieved evidence.").
"""


def build_rag_prompt(
    question: str,
    evidence: List[EvidenceItem],
    graph_relationships: List[GraphPathSummary],
) -> str:
    """Format retrieved evidence and graph paths into a structured user prompt."""
    sections: List[str] = [f"USER QUESTION:\n{question}\n"]

    if not evidence:
        sections.append("RETRIEVED EVIDENCE:\nNone. No matching documents were retrieved.\n")
    else:
        ev_lines = ["RETRIEVED EVIDENCE:"]
        for idx, item in enumerate(evidence, start=1):
            meta_bits = [f"DocID={item.doc_id}", f"Source={item.source_system}"]
            if item.created_at:
                meta_bits.append(f"Date={item.created_at}")
            meta_bits.append(f"Channel={item.retrieval_channel}")
            meta_bits.append(f"Score={item.score:.3f}")
            if item.matched_entities:
                meta_bits.append(f"Entities={', '.join(item.matched_entities[:5])}")
            ev_lines.append(
                f"\n--- Evidence {idx} ({' | '.join(meta_bits)}) ---\n"
                f"Title: {item.title}\n"
                f"{item.text[:2200]}"
            )
        sections.append("\n".join(ev_lines) + "\n")

    if graph_relationships:
        rel_lines = ["KNOWLEDGE GRAPH RELATIONSHIPS:"]
        for rel in graph_relationships[:20]:
            doc_refs = ", ".join(rel.source_doc_ids[:3]) if rel.source_doc_ids else "none"
            rel_lines.append(
                f"- ({rel.source_type}: {rel.source_name}) -[{rel.relationship_type} | provenance={rel.provenance}]-> "
                f"({rel.target_type}: {rel.target_name}) [docs: {doc_refs}]"
            )
        sections.append("\n".join(rel_lines) + "\n")
    else:
        sections.append("KNOWLEDGE GRAPH RELATIONSHIPS:\nNone used for this retrieval path.\n")

    sections.append(
        "Respond using ONLY the evidence and relationships above. "
        "Include exact DocIDs from the retrieved evidence."
    )
    return "\n".join(sections)
