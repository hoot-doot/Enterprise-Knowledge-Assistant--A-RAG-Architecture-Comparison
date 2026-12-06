"""Page 3: Interactive Knowledge Graph Explorer."""

from __future__ import annotations

import math
from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.frontend.client import FrontendClient


TYPE_COLORS = {
    "Person": "#2B6CB0",
    "Customer": "#C05621",
    "Organization": "#9B2C2C",
    "Issue": "#B7791F",
    "Project": "#2F855A",
    "Product": "#6B46C1",
    "Department": "#2C7A7B",
    "Communication": "#4A5568",
    "Topic": "#718096",
    "Document": "#1A202C",
}


def _build_ego_plotly(detail: Dict[str, Any], max_edges: int = 35) -> go.Figure:
    center = detail["entity"]
    conns: List[Dict[str, Any]] = detail["connections"][:max_edges]

    # Place center at (0, 0) and neighbors around a circle
    nodes: Dict[str, Dict[str, Any]] = {
        center["entity_id"]: {
            "name": center["name"],
            "type": center["entity_type"],
            "x": 0.0,
            "y": 0.0,
            "size": 24,
        }
    }
    unique_neighbors: List[Dict[str, Any]] = []
    seen = {center["entity_id"]}
    for c in conns:
        nid = c["target_id"]
        if nid not in seen:
            seen.add(nid)
            unique_neighbors.append(c)

    n = max(1, len(unique_neighbors))
    for idx, c in enumerate(unique_neighbors):
        angle = (2 * math.pi * idx) / n
        radius = 1.0 + (0.25 if idx % 2 else 0.0)
        nodes[c["target_id"]] = {
            "name": c["target_name"],
            "type": c["target_type"],
            "x": radius * math.cos(angle),
            "y": radius * math.sin(angle),
            "size": 15,
        }

    edge_x, edge_y = [], []
    hover_x, hover_y, hover_text = [], [], []
    for c in conns:
        tgt = nodes.get(c["target_id"])
        if not tgt:
            continue
        edge_x.extend([0.0, tgt["x"], None])
        edge_y.extend([0.0, tgt["y"], None])
        hover_x.append(tgt["x"] * 0.5)
        hover_y.append(tgt["y"] * 0.5)
        hover_text.append(f"{c['relationship_type']} ({c['provenance']})")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            line=dict(width=1.2, color="#A0AEC0"),
            hoverinfo="none",
            mode="lines",
            showlegend=False,
        )
    )
    if hover_x:
        fig.add_trace(
            go.Scatter(
                x=hover_x,
                y=hover_y,
                mode="markers",
                marker=dict(size=6, color="#CBD5E0", opacity=0.4),
                text=hover_text,
                hoverinfo="text",
                showlegend=False,
            )
        )

    # Group nodes by entity_type for clean legend
    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for nd in nodes.values():
        by_type.setdefault(nd["type"], []).append(nd)

    for etype, items in sorted(by_type.items()):
        fig.add_trace(
            go.Scatter(
                x=[i["x"] for i in items],
                y=[i["y"] for i in items],
                mode="markers+text",
                name=etype,
                text=[i["name"][:28] for i in items],
                textposition="top center",
                hovertext=[f"{i['name']} ({i['type']})" for i in items],
                hoverinfo="text",
                marker=dict(
                    size=[i["size"] for i in items],
                    color=TYPE_COLORS.get(etype, "#4A5568"),
                    line=dict(width=1.5, color="#FFFFFF"),
                ),
            )
        )

    fig.update_layout(
        height=480,
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor="#F8FAFC",
        legend=dict(orientation="h", yanchor="bottom", y=1.01),
    )
    return fig


def render_graph_explorer(client: FrontendClient) -> None:
    st.header("Knowledge Graph Explorer")
    st.caption(
        "Explore actual entities, relationships, provenance, and linked source documents in the persisted NetworkX graph."
    )

    col_s, col_t = st.columns([2, 1])
    with col_s:
        search_q = st.text_input("Search Entity Name", placeholder="e.g., Cascade Financial Group, Sean Gallagher, ENG-4829, kv-cache...")
    with col_t:
        etype_filter = st.selectbox(
            "Filter Entity Type",
            ["All", "Person", "Customer", "Issue", "Project", "Product", "Department", "Organization", "Communication", "Topic", "Document"],
        )

    selected_type = None if etype_filter == "All" else etype_filter
    entities = client.search_entities(query=search_q, entity_type=selected_type, limit=60)

    if not entities:
        st.info("No matching entities found in the constructed knowledge graph.")
        return

    options = {
        f"{e['name']} [{e['entity_type']}] (degree={e['degree']}, docs={e['source_doc_count']})": e["entity_id"]
        for e in entities
    }
    chosen_label = st.selectbox("Select Entity Node", list(options.keys()))
    entity_id = options[chosen_label]

    detail = client.get_entity_detail(entity_id)
    if not detail:
        st.error("Unable to load entity details.")
        return

    ent = detail["entity"]
    st.subheader(f"{ent['name']} ({ent['entity_type']})")
    st.markdown(
        f"**Entity ID:** `{ent['entity_id']}` | **Provenance:** `{ent['provenance']}` | "
        f"**Connected Edges:** `{len(detail['connections'])}` | **Source Docs:** `{len(detail['linked_documents'])}`"
    )
    if ent.get("attributes"):
        with st.expander("Entity Attributes"):
            st.json(ent["attributes"])

    st.plotly_chart(_build_ego_plotly(detail), use_container_width=True)

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Connected Entities & Relationships")
        if detail["connections"]:
            df_conn = pd.DataFrame(detail["connections"])[
                ["direction", "relationship_type", "target_name", "target_type", "provenance"]
            ]
            st.dataframe(df_conn, use_container_width=True, hide_index=True)
        else:
            st.info("No connected relationships.")

    with col_right:
        st.subheader("Linked Source Documents")
        linked = detail["linked_documents"]
        if linked:
            for d in linked:
                with st.expander(f"{d['doc_id']} | {d['source_system']} | {d['title']}"):
                    full_doc = client.get_document(d["doc_id"])
                    if full_doc:
                        st.text(full_doc.get("content", "")[:2500])
        else:
            st.info("No linked source documents.")
