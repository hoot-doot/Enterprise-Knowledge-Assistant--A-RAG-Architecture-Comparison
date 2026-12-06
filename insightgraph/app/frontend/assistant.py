"""Page 2: Knowledge Assistant with Foodmandu illustrative scenarios."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.frontend.client import FrontendClient


FOODMANDU_SCENARIOS = {
    "Select an illustrative scenario...": "",
    "Scenario 1 (Delivery / Latency Issues): Shared issues across delayed/high-latency records & customer complaints": (
        "What issues are shared between high latency or performance degradation incidents and customer support tickets?"
    ),
    "Scenario 2 (Partner / Customer Account): Recurring operational issues for a customer account (e.g., Cascade Financial Group or Northbridge Bank)": (
        "What recurring operational issues, escalation requests, or blockers are associated with Cascade Financial Group or Northbridge Bank?"
    ),
    "Scenario 3 (Cross-System Knowledge Discovery): Information across docs on a reported operational issue": (
        "What information is available across different source systems about KV cache or quantization latency issues and rollback procedures?"
    ),
}

ARCH_LABELS = {
    "Hybrid GraphRAG (Recommended)": "hybrid_graph_rag",
    "Vector RAG": "vector_rag",
    "GraphRAG": "graph_rag",
}


def render_assistant(client: FrontendClient) -> None:
    st.header("Knowledge Assistant")
    st.caption(
        "Ask natural-language questions and inspect grounded answers, source citations, and graph relationships."
    )

    with st.expander("Foodmandu Illustrative Business Scenarios (queried on simulated Redwood corpus)", expanded=False):
        st.markdown(
            "These three scenarios illustrate how InsightGraph supports **Foodmandu** operations "
            "(delivery delays, restaurant partner issues, cross-team customer support) using analogous "
            "records in the simulated **Redwood Inference** enterprise dataset."
        )
        scenario_choice = st.selectbox(
            "Load an illustrative scenario or choose a benchmark question:",
            list(FOODMANDU_SCENARIOS.keys()),
        )
        if scenario_choice != "Select an illustrative scenario..." and FOODMANDU_SCENARIOS[scenario_choice]:
            st.session_state["assistant_question_input"] = FOODMANDU_SCENARIOS[scenario_choice]

    questions = client.load_questions()
    if questions:
        with st.expander("Or pick a Redwood Benchmark Question (with ground-truth check)", expanded=False):
            q_options = {
                f"[{q['question_id']} | {q['question_type']}] {q['question'][:95]}": q["question"]
                for q in questions[:40]
            }
            picked = st.selectbox("Sample benchmark questions:", ["(None)"] + list(q_options.keys()))
            if picked != "(None)":
                st.session_state["assistant_question_input"] = q_options[picked]

    question = st.text_area(
        "Enterprise Knowledge Question",
        key="assistant_question_input",
        height=90,
        placeholder="Ask about incidents, customer accounts, engineering PRs, policies, or projects...",
    )

    col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
    with col1:
        arch_label = st.selectbox("Retrieval Architecture", list(ARCH_LABELS.keys()))
    with col2:
        top_k = st.number_input("Top-K Evidence", min_value=1, max_value=15, value=5)
    with col3:
        depth = st.number_input("Graph Depth", min_value=1, max_value=3, value=2)
    with col4:
        use_llm = st.checkbox("Use LLM Generation", value=True)

    if st.button("Ask InsightGraph", type="primary"):
        if not question.strip():
            st.warning("Please enter a question.")
            return

        with st.spinner("Retrieving evidence and generating grounded response..."):
            res = client.ask(
                question=question.strip(),
                architecture=ARCH_LABELS[arch_label],  # type: ignore[arg-type]
                top_k=int(top_k),
                traversal_depth=int(depth),
                use_llm=use_llm,
            )

        # Latency & Status Metrics
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Retrieval Time", f"{res['retrieval_time_ms']:.1f} ms")
        m2.metric("Generation Time", f"{res['generation_time_ms']:.1f} ms")
        m3.metric("Total Time", f"{res['total_time_ms']:.1f} ms")
        m4.metric("Cited Documents", len(res.get("citations", [])))

        if res.get("error"):
            st.warning(f"Generation notice: {res['error']}")
        if res.get("insufficient_evidence"):
            st.warning("Insufficient Evidence Indicator: The system detected missing or insufficient supporting evidence.")
        if res.get("generation_mode") == "retrieval_only_fallback":
            st.info("Mode: Retrieval-Only Fallback (showing verified retrieved passages without LLM synthesis).")

        st.subheader("Generated Answer")
        st.markdown(res["answer"])

        # Citations
        st.subheader("Document Citations")
        citations = res.get("citations", [])
        if citations:
            df_cites = pd.DataFrame(citations)[["doc_id", "source_system", "title", "score"]]
            st.dataframe(df_cites, use_container_width=True, hide_index=True)
        else:
            st.info("No source documents cited.")

        # Graph Relationships
        rels = res.get("graph_relationships", [])
        if rels:
            st.subheader("Entity & Relationship Evidence")
            df_rels = pd.DataFrame(rels)[
                ["source_name", "source_type", "relationship_type", "target_name", "target_type", "provenance"]
            ]
            st.dataframe(df_rels, use_container_width=True, hide_index=True)

        # Expandable Evidence & Full Document Inspector
        st.subheader("Retrieved Evidence Passages & Source Inspector")
        for idx, ev in enumerate(res.get("evidence", []), start=1):
            label = (
                f"[{idx}] {ev['doc_id']} | {ev['source_system']} | {ev['title']} "
                f"(score={ev['score']:.3f}, channel={ev['retrieval_channel']})"
            )
            with st.expander(label, expanded=(idx == 1)):
                if ev.get("matched_entities"):
                    st.markdown(f"**Matched Graph Entities:** {', '.join(ev['matched_entities'])}")
                if ev.get("supporting_paths"):
                    st.markdown("**Supporting Graph Paths:**")
                    for p in ev["supporting_paths"]:
                        st.markdown(f"- `{p}`")
                st.markdown("**Retrieved Passage:**")
                st.text(ev["text"])

                full_doc = client.get_document(ev["doc_id"])
                if full_doc:
                    with st.popover("View Full Source Document"):
                        st.markdown(f"**Title:** {full_doc['title']}")
                        st.markdown(
                            f"**Source:** `{full_doc['source_system']}` | "
                            f"**Type:** `{full_doc.get('doc_type')}` | "
                            f"**Created:** `{full_doc.get('created_at')}`"
                        )
                        st.json(full_doc.get("metadata", {}))
                        st.text(full_doc.get("content", ""))
