"""Centralized settings loaded from .env (decision_log §4 / development_guide §1.3).

Keeping all paths/keys in one Pydantic model so the rest of the codebase never
touches `os.getenv` directly — easier to swap models for ablation later.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ----- LLM API keys / endpoints (OpenAI-compatible) -----
    deepseek_api_key: str = Field(default="sk-replace-me", alias="DEEPSEEK_API_KEY")
    deepseek_base_url: str = Field(
        default="https://api.deepseek.com", alias="DEEPSEEK_BASE_URL"
    )
    dashscope_api_key: str = Field(default="sk-replace-me", alias="DASHSCOPE_API_KEY")
    dashscope_base_url: str = Field(
        default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        alias="DASHSCOPE_BASE_URL",
    )
    zhipu_api_key: str = Field(default="replace-me", alias="ZHIPU_API_KEY")
    zhipu_base_url: str = Field(
        default="https://open.bigmodel.cn/api/paas/v4", alias="ZHIPU_BASE_URL"
    )

    # ----- Model name pinning -----
    model_deepseek: str = Field(default="deepseek-chat", alias="MODEL_DEEPSEEK")
    model_qwen: str = Field(default="qwen3.6-max-preview", alias="MODEL_QWEN")
    model_qwen_fallback: str = Field(default="qwen-max", alias="MODEL_QWEN_FALLBACK")
    model_glm: str = Field(default="glm-5.1", alias="MODEL_GLM")

    # ----- Embedding -----
    embedding_model: str = Field(
        default="Qwen/Qwen3-Embedding-4B", alias="EMBEDDING_MODEL"
    )
    baseline_embedding: str = Field(default="BAAI/bge-m3", alias="BASELINE_EMBEDDING")

    # ----- Vector store -----
    chroma_dir: str = Field(default=str(DATA_DIR / "chroma_store"), alias="CHROMA_DIR")
    chroma_collection_fingerprint: str = Field(
        default="fingerprints", alias="CHROMA_COLLECTION_FINGERPRINT"
    )

    # ----- Langfuse -----
    langfuse_host: str = Field(default="http://localhost:3000", alias="LANGFUSE_HOST")
    langfuse_public_key: str = Field(default="", alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: str = Field(default="", alias="LANGFUSE_SECRET_KEY")

    # ----- Backend -----
    backend_host: str = Field(default="0.0.0.0", alias="BACKEND_HOST")
    backend_port: int = Field(default=8000, alias="BACKEND_PORT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # ----- Data files -----
    @property
    def scenarios_dir(self) -> Path:
        return DATA_DIR / "scenarios"

    @property
    def fingerprints_path(self) -> Path:
        return DATA_DIR / "fingerprints.jsonl"

    @property
    def personas_dir(self) -> Path:
        return DATA_DIR / "personas"

    @property
    def stranger_scripts_path(self) -> Path:
        return DATA_DIR / "stranger_scripts.jsonl"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
