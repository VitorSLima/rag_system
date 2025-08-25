"""
Reranker opcional para RAG.

- Usa FlagEmbedding (BGE Reranker) se estiver disponível.
- Fallback: mantém a ordem original quando não está disponível.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

try:
    # precisa instalar: pip install FlagEmbedding torch
    from FlagEmbedding import FlagReranker  # type: ignore
    _HAS_FLAG = True
except Exception as e:
    FlagReranker = None  # type: ignore
    _HAS_FLAG = False
    import warnings
    warnings.warn(f"FlagEmbedding not available: {e}. Reranker will be disabled.", UserWarning)

from langchain_core.documents import Document

DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
ALT_RERANKERS = [
    "BAAI/bge-reranker-base",
    "BAAI/bge-reranker-large",
]


@dataclass
class RerankerHandle:
    name: str
    impl: object  # FlagReranker ou None
    available: bool


def load_reranker(name: str = DEFAULT_RERANKER_MODEL, use_fp16: bool = True) -> RerankerHandle:
    """
    Carrega o reranker.
    Retorna um handle indisponível se FlagEmbedding não estiver instalado.
    """
    if not _HAS_FLAG:
        return RerankerHandle(name=name, impl=None, available=False)

    try:
        # Try loading with safer defaults to avoid segfaults
        rr = FlagReranker(name, use_fp16=use_fp16, device='cpu')  # Force CPU to avoid GPU issues
        return RerankerHandle(name=name, impl=rr, available=True)
    except Exception as e:
        import warnings
        warnings.warn(f"Failed to load reranker '{name}': {e}. Continuing without reranker.", UserWarning)
        return RerankerHandle(name=name, impl=None, available=False)


def rerank(
    handle: RerankerHandle,
    query: str,
    docs: List[Document],
    top_k: int,
) -> List[Tuple[Document, float]]:
    """
    Aplica reranqueamento com cross-encoder.

    Retorna lista de pares (Document, score).
    Se indisponível, retorna a ordem original com scores artificiais.
    """
    if not docs:
        return []

    if not handle.available or handle.impl is None:
        # fallback: ordem original
        base = [(d, 1.0 - (i * 1e-3)) for i, d in enumerate(docs)]
        return base[:top_k]

    # cria pares (query, passage)
    pairs = [(query, d.page_content) for d in docs]
    # compute_score retorna lista de floats (maior = mais relevante)
    scores = handle.impl.compute_score(pairs, normalize=True)
    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]
