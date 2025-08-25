"""
Configurações e utilidades globais do projeto RAG.

- Defaults ajustáveis via variáveis de ambiente.
- Utilidades de path/persistência (opcional).
- Logger simples e consistente entre módulos.
"""

from __future__ import annotations

import os
import sys
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any


# =========================
# Logger
# =========================
def get_logger(name: str = "rag", level: Optional[int] = None) -> logging.Logger:
    """
    Retorna um logger configurado uma única vez.
    Nível padrão: INFO (ou definido pela env RAG_LOG_LEVEL).
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        log_level_name = os.getenv("RAG_LOG_LEVEL", "").upper()
        resolved_level = (
            getattr(logging, log_level_name, None)
            if log_level_name in {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"}
            else None
        )
        level_to_use = level if level is not None else (resolved_level or logging.INFO)
        logger.setLevel(level_to_use)

        handler = logging.StreamHandler(stream=sys.stdout)
        fmt = logging.Formatter(
            "[%(asctime)s] %(levelname)s - %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.propagate = False
    return logger


log = get_logger()


# =========================
# Helpers de ENV
# =========================
def env_str(key: str, default: str) -> str:
    val = os.getenv(key)
    return val if val is not None and val.strip() != "" else default


def env_int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, "").strip())
    except Exception:
        return default


def env_float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, "").strip())
    except Exception:
        return default


def env_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


# =========================
# Paths / Persistência (opcional)
# =========================
@dataclass(frozen=True)
class Paths:
    """
    Locais padrão para cache/índices.
    Por padrão tudo fica em ~/.rag_lab, mas você pode
    sobrescrever via variáveis de ambiente.
    """
    base_dir: Path
    index_dir: Path
    cache_dir: Path

    @staticmethod
    def default() -> "Paths":
        base = Path(env_str("RAG_BASE_DIR", str(Path.home() / ".rag_lab"))).expanduser()
        return Paths(
            base_dir=base,
            index_dir=Path(env_str("RAG_INDEX_DIR", str(base / "index"))),
            cache_dir=Path(env_str("RAG_CACHE_DIR", str(base / "cache"))),
        )

    def ensure(self) -> "Paths":
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return self


PATHS = Paths.default().ensure()


# =========================
# Defaults de Aplicação
# =========================
@dataclass(frozen=True)
class AppDefaults:
    """
    Valores padrão usados pela UI e módulos.
    Podem ser sobrescritos por variáveis de ambiente.
    """
    # Modelos
    LLM_MODEL: str = env_str("RAG_LLM_MODEL", "llama3.1:8b")
    EMBEDDING_MODEL: str = env_str("RAG_EMBEDDING_MODEL", "nomic-embed-text")

    # Geração
    TEMPERATURE: float = env_float("RAG_TEMPERATURE", 0.2)

    # Chunking
    CHUNK_SIZE: int = env_int("RAG_CHUNK_SIZE", 1000)
    CHUNK_OVERLAP: int = env_int("RAG_CHUNK_OVERLAP", 150)

    # Busca
    TOP_K: int = env_int("RAG_TOP_K", 4)
    SCORE_THRESHOLD: float = env_float("RAG_SCORE_THRESHOLD", 0.0)  # 0.0 = sem filtro

    # Similaridade/Index
    SIMILARITY_METRIC: str = env_str("RAG_SIMILARITY", "cosine")  # "cosine" ou "l2"
    FAISS_NORMALIZE_L2: bool = env_bool("RAG_FAISS_NORMALIZE_L2", True)

    # Ollama
    OLLAMA_BASE_URL: str = env_str("OLLAMA_BASE_URL", "http://localhost:11434")

    # Outros
    MAX_FILE_SIZE_MB: int = env_int("RAG_MAX_FILE_SIZE_MB", 50)


def get_ollama_base_url() -> str:
    """
    Retorna o endpoint do Ollama.
    """
    url = AppDefaults.OLLAMA_BASE_URL
    if not url.startswith("http"):
        # Permite usar apenas host:porta
        url = f"http://{url}"
    return url.rstrip("/")


# =========================
# Utilidades diversas
# =========================
def human_bytes(num_bytes: int) -> str:
    """Formata bytes em string legível (KB, MB, GB)."""
    step_unit = 1024.0
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(num_bytes)
    unit_idx = 0
    while size >= step_unit and unit_idx < len(units) - 1:
        unit_idx += 1
        size /= step_unit
    return f"{size:.2f} {units[unit_idx]}"


def dump_debug_info(extra: Optional[Dict[str, Any]] = None) -> str:
    """
    Retorna uma string JSON com informações úteis de debug.
    Pode ser exibida em um expander no Streamlit, se desejar.
    """
    payload = {
        "python": sys.version.split()[0],
        "paths": {
            "base_dir": str(PATHS.base_dir),
            "index_dir": str(PATHS.index_dir),
            "cache_dir": str(PATHS.cache_dir),
        },
        "defaults": {
            "llm_model": AppDefaults.LLM_MODEL,
            "embedding_model": AppDefaults.EMBEDDING_MODEL,
            "temperature": AppDefaults.TEMPERATURE,
            "chunk_size": AppDefaults.CHUNK_SIZE,
            "chunk_overlap": AppDefaults.CHUNK_OVERLAP,
            "top_k": AppDefaults.TOP_K,
            "score_threshold": AppDefaults.SCORE_THRESHOLD,
            "similarity_metric": AppDefaults.SIMILARITY_METRIC,
            "faiss_normalize_l2": AppDefaults.FAISS_NORMALIZE_L2,
            "ollama_base_url": AppDefaults.OLLAMA_BASE_URL,
        },
    }
    if extra:
        payload["extra"] = extra
    try:
        return json.dumps(payload, ensure_ascii=False, indent=2)
    except Exception:
        return str(payload)


__all__ = [
    "get_logger",
    "log",
    "env_str",
    "env_int",
    "env_float",
    "env_bool",
    "Paths",
    "PATHS",
    "AppDefaults",
    "get_ollama_base_url",
    "human_bytes",
    "dump_debug_info",
]
