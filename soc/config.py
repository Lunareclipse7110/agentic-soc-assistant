"""Central, environment-driven configuration for the Agentic SOC Assistant.

Every setting can be overridden from the process environment or from a local
``.env`` file (see ``.env.example``). Nothing in this project needs an API key
or internet access at runtime.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Strictly-local guarantee: disable ChromaDB's anonymous telemetry *before*
# chromadb is ever imported anywhere in the project.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _env(name: str, default: str) -> str:
    """Return a stripped environment value, or ``default`` if unset/blank."""
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


class Settings(BaseModel):
    """Validated runtime settings (Pydantic v2)."""

    seed: int = 42

    # --- LLM backend -------------------------------------------------------
    # "ollama"     -> real local LLM (results are tagged engine="ollama:<model>")
    # "rule_based" -> deterministic offline fallback (NOT an LLM; tagged as such)
    llm_provider: Literal["ollama", "rule_based"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_timeout_seconds: float = Field(default=180.0, gt=0)
    llm_max_output_tokens: int = Field(default=450, gt=0)

    # --- RAG ---------------------------------------------------------------
    # "onnx_minilm" -> locally cached all-MiniLM-L6-v2 (ONNX, no torch)
    # "hash"        -> built-in hashing embedder, zero downloads (lower quality)
    embedding_backend: Literal["onnx_minilm", "hash"] = "onnx_minilm"
    rag_top_k: int = Field(default=4, ge=1, le=20)

    # --- Storage -----------------------------------------------------------
    data_dir: Path = PROJECT_ROOT / "data"

    @property
    def mitre_dir(self) -> Path:
        return self.data_dir / "mitre"

    @property
    def benchmark_dir(self) -> Path:
        return self.data_dir / "benchmark"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def audit_dir(self) -> Path:
        return self.data_dir / "audit"

    @property
    def results_dir(self) -> Path:
        return self.data_dir / "results"

    def ensure_dirs(self) -> None:
        """Create every local data directory (idempotent)."""
        for directory in (
            self.mitre_dir,
            self.benchmark_dir,
            self.chroma_dir,
            self.audit_dir,
            self.results_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> "Settings":
        """Build settings from environment variables (strings are coerced)."""
        return cls(
            seed=_env("BENCHMARK_SEED", "42"),
            llm_provider=_env("LLM_PROVIDER", "ollama").lower(),
            ollama_base_url=_env("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
            ollama_model=_env("OLLAMA_MODEL", "qwen2.5:3b"),
            llm_temperature=_env("LLM_TEMPERATURE", "0"),
            llm_timeout_seconds=_env("LLM_TIMEOUT_SECONDS", "180"),
            llm_max_output_tokens=_env("LLM_MAX_OUTPUT_TOKENS", "450"),
            embedding_backend=_env("EMBEDDING_BACKEND", "onnx_minilm").lower(),
            rag_top_k=_env("RAG_TOP_K", "4"),
            data_dir=Path(_env("SOC_DATA_DIR", str(PROJECT_ROOT / "data"))),
        )


settings: Settings = Settings.from_env()