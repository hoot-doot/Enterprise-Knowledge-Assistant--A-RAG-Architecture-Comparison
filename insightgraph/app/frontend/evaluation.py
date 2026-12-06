"""Page 5: Evaluation Dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from app.frontend.client import FrontendClient


def render_evaluation(client: FrontendClient) -> None:
    st.header("Evaluation Dashboard")
    st.caption(
        "Quantitative comparison across the Redwood Inference benchmark using transparent, deterministic metrics."
    )

    with st.expander("Run or Resume Benchmark Evaluation", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            max_q = st.number_input("Max Questions (150 = full sample)", min_value=5, max_value=150, value=30)
        with c2:
            use_llm = st.checkbox("Use Gemini LLM Generation", value=True, key="eval_use_llm")
        with c3:
            resume = st.checkbox("Resume Existing Results", value=True)
        if st.button("Execute Evaluation"):
            with st.spinner("Running benchmark evaluation across all three architectures..."):
                summary = client.run_evaluation(
                    max_questions=int(max_q),
                    use_llm=use_llm,
                    resume=resume,
                )
            st.success(
                f"Evaluation completed. Total records: {summary.get('total_records', 0)} "
                f"(newly evaluated: {summary.get('newly_evaluated', 0)})."
            )
            st.rerun()

    col_f1, col_f2, col_exp = st.columns([1, 1, 1])
    with col_f1:
        arch_filter = st.selectbox(
            "Filter Architecture",
            ["all", "vector_rag", "graph_rag", "hybrid_graph_rag"],
        )
    # Load unfiltered once to discover categories
    all_payload = client.get_evaluation_results()
    all_records = all_payload.get("records", [])
    categories = ["all"] + sorted({r["question_category"] for r in all_records})

    with col_f2:
        cat_filter = st.selectbox("Filter Question Category", categories)

    payload = client.get_evaluation_results(architecture=arch_filter, category=cat_filter)
    summary = payload.get("summary", {})
    records = payload.get("records", [])

    with col_exp:
        csv_bytes = client.get_evaluation_csv_bytes()
        if csv_bytes:
            st.download_button(
                "Export Evaluation CSV",
                data=csv_bytes,
                file_name="insightgraph_evaluation_results.csv",
                mime="text/csv",
            )

    if summary.get("status") == "pending" or not records:
        st.warning(
            "Evaluation results are currently **pending**. No benchmark run has been executed yet "
            "(or no records match the selected filter). Run evaluation above or via `scripts/run_evaluation.py`."
        )
        return

    if summary.get("recommended_architecture"):
        st.success(
            f"Top Composite Architecture on Current Scope: **{summary['recommended_architecture']}** "
            "(based on deterministic retrieval recall, correctness, and faithfulness)."
        )

    # Summary Table by Architecture
    by_arch = summary.get("by_architecture", {})
    if by_arch:
        st.subheader("Architecture Performance Summary")
        summary_rows = []
        for arch, m in by_arch.items():
            summary_rows.append(
                {
                    "Architecture": arch,
                    "Questions": m.get("count"),
                    "LLM Runs": m.get("llm_generated_count"),
                    "Precision": m.get("retrieval_precision"),
                    "Recall": m.get("retrieval_recall"),
                    "Correctness": m.get("answer_correctness"),
                    "Faithfulness": m.get("faithfulness"),
                    "Multi-Doc": m.get("multi_document_reasoning"),
                    "Traceability": m.get("source_traceability"),
                    "Retrieval (ms)": m.get("retrieval_latency_ms"),
                    "Total (ms)": m.get("total_latency_ms"),
                    "Input Tokens": m.get("total_input_tokens"),
                    "Output Tokens": m.get("total_output_tokens"),
                    "API Cost (USD)": "Unavailable (free-tier / unconfigured)",
                }
            )
        df_sum = pd.DataFrame(summary_rows)
        st.dataframe(df_sum, use_container_width=True, hide_index=True)

        # Quality Metrics Chart
        metric_cols = ["Precision", "Recall", "Correctness", "Faithfulness", "Multi-Doc", "Traceability"]
        melted = df_sum.melt(
            id_vars=["Architecture"],
            value_vars=[c for c in metric_cols if df_sum[c].notna().any()],
            var_name="Metric",
            value_name="Score",
        )
        col_ch1, col_ch2 = st.columns(2)
        with col_ch1:
            fig_q = px.bar(
                melted,
                x="Metric",
                y="Score",
                color="Architecture",
                barmode="group",
                title="Retrieval & Grounding Quality Metrics",
            )
            fig_q.update_layout(yaxis_range=[0, 1.05], height=340)
            st.plotly_chart(fig_q, use_container_width=True)
        with col_ch2:
            fig_lat = px.bar(
                df_sum,
                x="Architecture",
                y=["Retrieval (ms)", "Total (ms)"],
                barmode="group",
                title="Mean Retrieval & Total Latency (ms)",
            )
            fig_lat.update_layout(height=340)
            st.plotly_chart(fig_lat, use_container_width=True)

    # Category Breakdown
    cat_rows = summary.get("by_category_and_architecture", [])
    if cat_rows:
        st.subheader("Performance by Question Category")
        df_cat = pd.DataFrame(cat_rows)
        fig_cat = px.bar(
            df_cat,
            x="question_category",
            y="retrieval_recall",
            color="architecture",
            barmode="group",
            title="Retrieval Recall by Question Category",
        )
        fig_cat.update_layout(yaxis_range=[0, 1.05], height=340)
        st.plotly_chart(fig_cat, use_container_width=True)

    # Detailed Per-Question Results + Human Review Mechanism
    st.subheader("Per-Question Evaluation Records")
    df_records = pd.DataFrame(records)
    display_cols = [
        "question_id",
        "question_category",
        "architecture",
        "generation_mode",
        "retrieval_precision",
        "retrieval_recall",
        "answer_correctness",
        "faithfulness",
        "multi_document_reasoning",
        "source_traceability",
        "retrieval_latency_ms",
        "total_latency_ms",
        "needs_human_review",
        "human_review_score",
    ]
    st.dataframe(
        df_records[[c for c in display_cols if c in df_records.columns]],
        use_container_width=True,
        hide_index=True,
    )

    flagged = [r for r in records if r.get("needs_human_review")]
    if flagged:
        with st.expander(f"Human Review Queue ({len(flagged)} flagged ambiguous/multi-doc records)", expanded=False):
            pick_map = {
                f"{r['question_id']} | {r['architecture']} | {r['question_category']} (auto_corr={r['answer_correctness']})": r
                for r in flagged[:50]
            }
            chosen = st.selectbox("Select record to review:", list(pick_map.keys()))
            rec = pick_map[chosen]
            st.markdown(f"**Question:** {rec['question_text']}")
            st.markdown(f"**Reference Answer:** {rec['reference_answer']}")
            st.markdown(f"**Generated Answer:** {rec['generated_answer']}")
            hr_score = st.slider(
                "Human Correctness Score",
                min_value=0.0,
                max_value=1.0,
                step=0.25,
                value=float(rec["human_review_score"]) if rec.get("human_review_score") is not None else 0.5,
            )
            hr_notes = st.text_input("Reviewer Notes", value=rec.get("human_review_notes") or "")
            if st.button("Save Human Review"):
                ok = client.update_human_review(
                    question_id=rec["question_id"],
                    architecture=rec["architecture"],
                    score=hr_score,
                    notes=hr_notes,
                )
                if ok:
                    st.success("Human review saved.")
                    st.rerun()
