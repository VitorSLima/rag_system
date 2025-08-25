"""
Módulo de embeddings — conecta ao Ollama para gerar vetores.
Suporta múltiplos modelos de embedding, configuráveis pela interface.
"""

from __future__ import annotations

from typing import Callable, List

from langchain_community.embeddings import OllamaEmbeddings

from .config import log, AppDefaults, get_ollama_base_url


# Lista básica de modelos de embedding conhecidos no Ollama.
# O usuário pode instalar/puxar outros via `ollama pull <model>`.
SUPPORTED_OLLAMA_EMBEDDINGS = [
    "nomic-embed-text",   # rápido, otimizado para textos gerais
    "mxbai-embed-large",  # embedding maior, mais robusto
    "bge-m3",             # forte para busca semântica multilingue
]


def list_supported_ollama_embeddings(default_first: bool = False) -> List[str]:
    """
    Retorna lista de embeddings suportados.
    """
    if default_first and AppDefaults.EMBEDDING_MODEL not in SUPPORTED_OLLAMA_EMBEDDINGS:
        return [AppDefaults.EMBEDDING_MODEL] + SUPPORTED_OLLAMA_EMBEDDINGS
    return SUPPORTED_OLLAMA_EMBEDDINGS


def get_embedding_fn(model: str = AppDefaults.EMBEDDING_MODEL) -> Callable[[str], List[float]]:
    """
    Retorna uma função de embedding para o modelo escolhido.
    """
    log.info(f"Inicializando embeddings: {model} (Ollama @ {get_ollama_base_url()})")
    emb = OllamaEmbeddings(
        model=model,
        base_url=get_ollama_base_url(),
    )
    return emb.embed_query
