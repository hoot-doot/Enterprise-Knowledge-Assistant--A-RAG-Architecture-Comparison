"""Main Streamlit application entry point for InsightGraph."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st

from app.frontend.assistant import render_assistant
from app.frontend.client import FrontendClient
from app.frontend.comparison import render_comparison
from app.frontend.dashboard import render_dashboard
from app.frontend.evaluation import render_evaluation
from app.frontend.graph_explorer import render_graph_explorer


st.set_page_config(
    page_title="InsightGraph — Enterprise Knowledge Assistant",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean, minimal enterprise styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    [data-testid="stMetricValue"] { font-size: 1.5rem; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)


def main() -> None:
    client = FrontendClient()

    with st.sidebar:
        st.title("InsightGraph")
        st.caption("Hybrid GraphRAG Enterprise Assistant")
        st.divider()
        page = st.radio(
            "Navigation",
            [
                "Overview Dashboard",
                "Knowledge Assistant",
                "Knowledge Graph Explorer",
                "Architecture Comparison",
                "Evaluation Dashboard",
            ],
        )
        st.divider()
        st.caption(
            "Simulated Dataset: Redwood Inference (EnterpriseRAG-Bench)\n"
            "Proposed Client Case Study: Foodmandu (Nepal)"
        )

    if page == "Overview Dashboard":
        render_dashboard(client)
    elif page == "Knowledge Assistant":
        render_assistant(client)
    elif page == "Knowledge Graph Explorer":
        render_graph_explorer(client)
    elif page == "Architecture Comparison":
        render_comparison(client)
    elif page == "Evaluation Dashboard":
        render_evaluation(client)


if __name__ == "__main__":
    main()
