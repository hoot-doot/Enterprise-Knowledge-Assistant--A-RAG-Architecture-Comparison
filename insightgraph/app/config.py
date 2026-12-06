"""Configuration management for InsightGraph."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


INSIGHTGRAPH_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = INSIGHTGRAPH_ROOT.parent

# Load insightgraph/.env first if present, then fallback to parent workspace .env
if (INSIGHTGRAPH_ROOT / ".env").exists():
    load_dotenv(INSIGHTGRAPH_ROOT / ".env", override=False)
if (WORKSPACE_ROOT / ".env").exists():
    load_dotenv(WORKSPACE_ROOT / ".env", override=False)


def _resolve_api_key() -> Optional[str]:
    """Read LLM API key from supported environment variable names."""
    for env_name in (
        "LLM_API_KEY",
        "GEMINI_API_KEY",
        "Gemini_API_Key",
        "GOOGLE_API_KEY",
    ):
        val = os.getenv(env_name)
        if val and val.strip():
            return val.strip()
    return None


class Settings(BaseSettings):
    """Application settings loaded from environment variables with sensible defaults."""

    model_config = SettingsConfigDict(extra="ignore")

    # Application
    app_name: str = "InsightGraph"
    app_version: str = "0.1.0"

    # LLM settings
    llm_provider: str = Field(default="gemini")
    llm_api_key: Optional[str] = Field(default_factory=_resolve_api_key)
    llm_model: str = Field(default="gemini-3.5-flash-lite")
    llm_temperature: float = Field(default=0.1)
    llm_max_output_tokens: int = Field(default=1024)
    llm_timeout_seconds: float = Field(default=45.0)
    enable_llm_graph_extraction: bool = Field(default=False)

    # Embeddings & Vector DB
    embedding_model: str = Field(default="all-MiniLM-L6-v2")
    vector_db_path: str = Field(
        default=str(INSIGHTGRAPH_ROOT / "storage" / "chroma_db")
    )
    chroma_collection_name: str = Field(default="insightgraph_chunks")

    # Knowledge Graph
    graph_db_path: str = Field(
        default=str(INSIGHTGRAPH_ROOT / "storage" / "knowledge_graph.graphml")
    )

    # Dataset & Data paths
    dataset_path: str = Field(
        default=str(WORKSPACE_ROOT / "EnterpriseRAG-Bench-main")
    )
    processed_data_dir: str = Field(
        default=str(INSIGHTGRAPH_ROOT / "data" / "processed")
    )
    evaluation_data_dir: str = Field(
        default=str(INSIGHTGRAPH_ROOT / "data" / "evaluation")
    )

    # Chunking & Retrieval defaults
    top_k: int = Field(default=5, ge=1, le=50)
    chunk_size: int = Field(default=800, ge=100, le=4000)
    chunk_overlap: int = Field(default=120, ge=0, le=1000)
    graph_traversal_depth: int = Field(default=2, ge=1, le=4)
    graph_max_nodes: int = Field(default=25, ge=5, le=200)
    hybrid_vector_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    hybrid_graph_weight: float = Field(default=0.4, ge=0.0, le=1.0)

    # Sampling defaults
    sample_questions: int = Field(default=150, ge=1, le=500)
    extra_coverage_docs: int = Field(default=50, ge=0, le=1000)
    random_seed: int = Field(default=42)

    # API settings
    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000)
    api_base_url: str = Field(default="http://127.0.0.1:8000")

    def resolve_path(self, path_str: str) -> Path:
        """Resolve relative paths against INSIGHTGRAPH_ROOT."""
        p = Path(path_str)
        if p.is_absolute():
            return p
        return (INSIGHTGRAPH_ROOT / p).resolve()

    @property
    def dataset_dir(self) -> Path:
        return self.resolve_path(self.dataset_path)

    @property
    def processed_dir(self) -> Path:
        return self.resolve_path(self.processed_data_dir)

    @property
    def evaluation_dir(self) -> Path:
        return self.resolve_path(self.evaluation_data_dir)

    @property
    def vector_dir(self) -> Path:
        return self.resolve_path(self.vector_db_path)

    @property
    def graph_file(self) -> Path:
        return self.resolve_path(self.graph_db_path)

    @property
    def has_llm_key(self) -> bool:
        return bool(self.llm_api_key and self.llm_api_key.strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
