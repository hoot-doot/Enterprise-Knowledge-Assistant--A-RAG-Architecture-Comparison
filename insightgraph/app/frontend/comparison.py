"""Page 4: Side-by-side Architecture Comparison."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from app.frontend.client import FrontendClient


ARCH_NAMES = {
    "vector_rag": "A. Vector RAG",
    "graph_rag": "B. GraphRAG",
    "hybrid_graph_rag": "C. Hybrid GraphRAG",
}


def render_comparison(client: FrontendClient) -> None:
    st.header("Architecture Comparison")
    st.caption(
        "Submit the same question to Vector RAG, GraphRAG, and Hybrid GraphRAG to compare evidence coverage, latency, and answer quality."
    )

    questions = client.load_questions()
    if questions:
        with st.expander("Load a Benchmark Question (includes automated correctness & precision/recall vs reference)", expanded=False):
            q_map = {
                f"[{q['question_id']} | {q['question_type']}] {q['question'][:95]}": q["question"]
                for q in questions
            }
            selected_q = st.selectbox("Benchmark Question:", ["(Custom Question)"] + list(q_map.keys()))
            if selected_q != "(Custom Question)":
                st.session_state["compare_question_input"] = q_map[selected_q]

    question = st.text_area(
        "Comparison Question",
        key="compare_question_input",
        height=85,
        placeholder="Enter any enterprise question or pick a benchmark question above...",
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        top_k = st.number_input("Top-K per Architecture", min_value=1, max_value=15, value=5)
    with c2:
        depth = st.number_input("Graph Traversal Depth", min_value=1, max_value=3, value=2)
    with c3:
        use_llm = st.checkbox("Use LLM Generation", value=True, key="cmp_use_llm")

    if st.button("Compare All Three Architectures", type="primary"):
        if not question.strip():
            st.warning("Please enter a question to compare.")
            return

        with st.spinner("Running Vector RAG, GraphRAG, and Hybrid GraphRAG..."):
            cmp = client.compare(
                question=question.strip(),
                top_k=int(top_k),
                traversal_depth=int(depth),
                use_llm=use_llm,
            )

        st.info(
            "**Measurement Transparency:** Latency, unique document counts, evidence coverage, "
            "retrieval precision/recall, and TF-IDF/fact-overlap scores below are **automated measurements**. "
            "Qualitative answer nuance, contradiction handling, and completeness require **human assessment**."
        )

        if cmp.get("has_reference_answer"):
            with st.expander("Benchmark Reference Answer & Expected Documents", expanded=True):
                st.markdown(f"**Reference Answer:** {cmp.get('reference_answer')}")
                st.markdown(f"**Expected Document IDs:** `{', '.join(cmp.get('expected_doc_ids') or [])}`")

        # Build Comparison Table
        rows = []
        for arch_key in ("vector_rag", "graph_rag", "hybrid_graph_rag"):
            m = cmp["comparison_metrics"][arch_key]
            row = {
                "Architecture": ARCH_NAMES[arch_key],
                "Unique Docs": m["unique_documents_count"],
                "Graph Links": m["relationships_count"],
                "Coverage vs Union": m["evidence_coverage_vs_union"],
                "Retrieval (ms)": m["retrieval_time_ms"],
                "Total Time (ms)": m["total_time_ms"],
            }
            if "automated_recall" in m:
                row["Auto Precision"] = m["automated_precision"]
                row["Auto Recall"] = m["automated_recall"]
                row["Auto Correctness"] = m["automated_correctness"]
                row["Auto Faithfulness"] = m["automated_faithfulness"]
            rows.append(row)

        df_cmp = pd.DataFrame(rows)
        st.subheader("Automated Comparison Metrics")
        st.dataframe(df_cmp, use_container_width=True, hide_index=True)

        fig = px.bar(
            df_cmp,
            x="Architecture",
            y=["Retrieval (ms)", "Total Time (ms)"],
            barmode="group",
            title="Latency Comparison (ms)",
        )
        fig.update_layout(height=280, margin=dict(l=10, r=10, t=35, b=10))
        st.plotly_chart(fig, use_container_width=True)

        # Side-by-side Answers
        st.subheader("Side-by-Side Answers & Citations")
        cols = st.columns(3)
        for col, arch_key in zip(cols, ("vector_rag", "graph_rag", "hybrid_graph_rag")):
            resp = cmp["results"][arch_key]
            with col:
                st.markdown(f"### {ARCH_NAMES[arch_key]}")
                st.caption(
                    f"Mode: `{resp['generation_mode']}` | "
                    f"Retrieval: `{resp['retrieval_time_ms']:.1f} ms` | "
                    f"Total: `{resp['total_time_ms']:.1f} ms`"
                )
                if resp.get("insufficient_evidence"):
                    st.warning("Insufficient evidence signaled")
                st.markdown(resp["answer"])
                st.markdown("**Cited Documents:**")
                if resp.get("citations"):
                    for cit in resp["citations"]:
                        st.markdown(f"- `{cit['doc_id']}` ({cit['source_system']}) — {cit['title'][:55]}")
                else:
                    st.markdown("_None_")
