"""Page 1: Overview Dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from app.frontend.client import FrontendClient


def render_dashboard(client: FrontendClient) -> None:
    st.header("Overview Dashboard")
    st.caption(
        "Enterprise Knowledge Assistant prototype comparing Vector RAG, GraphRAG, and Hybrid GraphRAG."
    )

    st.info(
        "**Case Study Note (Foodmandu vs. Redwood Inference):** InsightGraph is proposed as an internal "
        "enterprise knowledge assistant for **Foodmandu (Nepal)**. All indexed documents, entities, "
        "and benchmark questions in this MVP come from the synthetic **Redwood Inference** dataset "
        "(*EnterpriseRAG-Bench*). Redwood employees, customers, and events are simulated experimental data "
        "— never actual Foodmandu operational records."
    )

    stats = client.get_stats()

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Indexed Documents", stats.get("documents_count", 0))
    c2.metric("Benchmark Questions", stats.get("questions_count", 0))
    c3.metric("Graph Entities", stats.get("entities_count", 0))
    c4.metric("Graph Relationships", stats.get("relationships_count", 0))
    c5.metric("Source Systems", stats.get("source_systems_count", 0))
    c6.metric("Indexing Status", str(stats.get("indexing_status", "unknown")).replace("_", " ").title())

    st.divider()

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Supported Retrieval Architectures")
        arch_df = pd.DataFrame(
            [
                {
                    "Architecture": "A. Vector RAG",
                    "Mechanism": "ChromaDB cosine similarity on 800-token chunks",
                    "Graph Traversal": "No",
                    "Role": "Baseline",
                },
                {
                    "Architecture": "B. GraphRAG",
                    "Mechanism": "Entity matching + bounded BFS over NetworkX GraphML",
                    "Graph Traversal": "Yes (depth <= 2)",
                    "Role": "Graph-Only Comparison",
                },
                {
                    "Architecture": "C. Hybrid GraphRAG",
                    "Mechanism": "Semantic vector search + entity-seeded graph expansion + weighted fusion",
                    "Graph Traversal": "Yes (depth <= 2)",
                    "Role": "Primary Recommended",
                },
            ]
        )
        st.dataframe(arch_df, use_container_width=True, hide_index=True)

        st.markdown(
            f"**Embedding Model:** `{stats.get('embedding_model')}` | "
            f"**LLM Configured:** `{stats.get('llm_configured')}` (`{stats.get('llm_model')}`) | "
            f"**Vector Chunks:** `{stats.get('chunks_count')}`"
        )

    with col_right:
        st.subheader("Indexed Documents by Source System")
        src_dist = stats.get("manifest", {}).get("source_distribution", {})
        if src_dist:
            df_src = pd.DataFrame(
                [{"Source System": k, "Documents": v} for k, v in sorted(src_dist.items())]
            )
            fig = px.bar(
                df_src,
                x="Source System",
                y="Documents",
                color_discrete_sequence=["#2E4057"],
            )
            fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No source distribution available yet.")

    st.subheader("Sampled Benchmark Questions & Knowledge Graph Breakdown")
    col_a, col_b = st.columns(2)
    with col_a:
        cat_dist = stats.get("manifest", {}).get("category_distribution", {})
        if cat_dist:
            df_cat = pd.DataFrame(
                [{"Category": k, "Questions": v} for k, v in sorted(cat_dist.items())]
            )
            fig_cat = px.bar(
                df_cat,
                x="Questions",
                y="Category",
                orientation="h",
                color_discrete_sequence=["#4A6FA5"],
            )
            fig_cat.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_cat, use_container_width=True)
    with col_b:
        ent_types = stats.get("entity_types", {})
        if ent_types:
            df_ent = pd.DataFrame(
                [{"Entity Type": k, "Count": v} for k, v in sorted(ent_types.items(), key=lambda x: -x[1])]
            )
            fig_ent = px.bar(
                df_ent,
                x="Entity Type",
                y="Count",
                color_discrete_sequence=["#5C7A67"],
            )
            fig_ent.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_ent, use_container_width=True)
