"""
Vector store com:
- Backend FAISS (preferencial) + persistência em disco
- Fallback NumPy (brute-force) quando FAISS não está disponível
- Métricas: "cosine" (via normalização L2) e "l2"
- Scores normalizados em [0,1]
- Marca de posição por chunk (__pos) para expansão de vizinhos
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from langchain_core.documents import Document

from .config import log, AppDefaults, PATHS

# =========================
# Tentativa de importar FAISS
# =========================
_FAISS_AVAILABLE = True
try:
    import faiss  # type: ignore
except Exception:
    _FAISS_AVAILABLE = False
    faiss = None  # type: ignore


# =========================
# Utilidades NumPy
# =========================
def _as_numpy(x: Sequence[float]) -> np.ndarray:
    arr = np.asarray(x, dtype="float32")
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    return mat / norms


def _score_from_ip(ip_values: np.ndarray) -> np.ndarray:
    return (ip_values + 1.0) / 2.0


def _score_from_l2(distances: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + distances)


# =========================
# Handle comum
# =========================
@dataclass
class VectorStoreHandle:
    backend: str                 # "faiss" | "numpy"
    index: object                # faiss.Index | None
    docs: List[Document]
    dim: int
    metric: str                  # "cosine" | "l2"
    normalized: bool
    added: int = 0
    matrix: Optional[np.ndarray] = None  # só para backend "numpy"

    def __len__(self) -> int:
        return len(self.docs)


# =========================
# Embedding de documentos
# =========================
def _embed_documents(chunks: Iterable[Document], embed_fn: Callable[[str], List[float]]) -> Tuple[List[Document], np.ndarray]:
    docs_list: List[Document] = []
    vecs: List[Sequence[float]] = []
    for d in chunks:
        v = embed_fn(d.page_content)
        docs_list.append(d)
        vecs.append(v)
    mat = _as_numpy(np.array(vecs))
    return docs_list, mat


# =========================
# Backend FAISS
# =========================
def _faiss_build_index(dim: int, metric: str):
    metric = metric.lower().strip()
    if metric == "cosine":
        index = faiss.IndexFlatIP(dim)
        must_normalize = True
    elif metric == "l2":
        index = faiss.IndexFlatL2(dim)
        must_normalize = False
    else:
        raise ValueError(f"Métrica não suportada: {metric}")
    return index, must_normalize


def _faiss_add(index, mat: np.ndarray) -> None:
    index.add(mat)


def _faiss_search(index, q: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    return index.search(q, k)


# =========================
# Backend NumPy (fallback)
# =========================
def _numpy_search(matrix: np.ndarray, q: np.ndarray, metric: str, k: int) -> Tuple[np.ndarray, np.ndarray]:
    if metric == "cosine":
        vals = matrix @ q.T
        vals = vals.reshape(-1)
        idxs = np.argsort(-vals)[:k]
        return vals[idxs].reshape(1, -1), idxs.reshape(1, -1)
    else:
        dif = matrix - q
        dists = np.sqrt(np.sum(dif * dif, axis=1))
        idxs = np.argsort(dists)[:k]
        return dists[idxs].reshape(1, -1), idxs.reshape(1, -1)


# =========================
# Construção / Atualização
# =========================
def build_or_update_vectorstore(
    chunks: Sequence[Document],
    embeddings: Callable[[str], List[float]],
    existing: Optional[VectorStoreHandle] = None,
    similarity_metric: str = AppDefaults.SIMILARITY_METRIC,
    normalize_l2: bool = AppDefaults.FAISS_NORMALIZE_L2,
) -> VectorStoreHandle:
    if not chunks:
        raise ValueError("Nenhum chunk fornecido para indexação.")

    # marca posição sequencial no metadata de cada chunk novo
    start_pos = 0 if existing is None else len(existing.docs)
    enriched: List[Document] = []
    for i, d in enumerate(chunks):
        md = dict(d.metadata or {})
        md.setdefault("source", md.get("source") or md.get("file_path") or md.get("filename") or "desconhecido")
        md["__pos"] = start_pos + i
        enriched.append(Document(page_content=d.page_content, metadata=md))

    docs_batch, mat = _embed_documents(enriched, embeddings)
    dim = int(mat.shape[1])
    metric = similarity_metric.lower().strip()
    backend = "faiss" if _FAISS_AVAILABLE else "numpy"

    if existing is None:
        if backend == "faiss":
            index, must_norm = _faiss_build_index(dim, metric)
            if must_norm and normalize_l2:
                mat = _l2_normalize(mat)
            _faiss_add(index, mat)
            handle = VectorStoreHandle(
                backend="faiss",
                index=index,
                docs=list(docs_batch),
                dim=dim,
                metric=metric,
                normalized=(must_norm and normalize_l2),
                added=len(docs_batch),
            )
            log.info(f"FAISS criado: metric={metric}, dim={dim}, n={len(handle)}")
            return handle
        else:
            if metric == "cosine":
                mat = _l2_normalize(mat)
                normalized = True
            else:
                normalized = False
            handle = VectorStoreHandle(
                backend="numpy",
                index=None,
                docs=list(docs_batch),
                dim=dim,
                metric=metric,
                normalized=normalized,
                added=len(docs_batch),
                matrix=mat,
            )
            log.info(f"VectorStore NumPy criado: metric={metric}, dim={dim}, n={len(handle)}")
            return handle

    # Atualizar existente
    if existing.dim != dim:
        raise ValueError(f"Incompatibilidade de dimensão: existente={existing.dim}, novo={dim}")
    if existing.metric != metric:
        raise ValueError(f"Métrica diferente: existente={existing.metric}, novo={metric}")

    if existing.backend == "faiss":
        if existing.normalized:
            mat = _l2_normalize(mat)
        _faiss_add(existing.index, mat)
        existing.docs.extend(docs_batch)
        existing.added += len(docs_batch)
        log.info(f"FAISS atualizado: n={len(existing)} (+{len(docs_batch)})")
        return existing
    else:
        if existing.normalized:
            mat = _l2_normalize(mat)
        existing.matrix = np.vstack([existing.matrix, mat]) if existing.matrix is not None else mat
        existing.docs.extend(docs_batch)
        existing.added += len(docs_batch)
        log.info(f"NumPy store atualizado: n={len(existing)} (+{len(docs_batch)})")
        return existing


# =========================
# Busca
# =========================
def search_with_scores(
    handle: VectorStoreHandle,
    query: str,
    top_k: int = AppDefaults.TOP_K,
    score_threshold: float = AppDefaults.SCORE_THRESHOLD,
    embed_fn: Optional[Callable[[str], List[float]]] = None,
) -> List[Tuple[Document, float]]:
    if embed_fn is None:
        raise ValueError("`embed_fn` é obrigatório para embeddar a consulta.")
    if len(handle) == 0:
        return []

    q = _as_numpy(embed_fn(query))
    if handle.metric == "cosine" and handle.normalized:
        q = _l2_normalize(q)

    if handle.backend == "faiss":
        vals, idxs = _faiss_search(handle.index, q, top_k)
    else:
        vals, idxs = _numpy_search(handle.matrix, q, handle.metric, top_k)

    vals = vals[0]
    ids = idxs[0]

    results: List[Tuple[Document, float]] = []
    for i, raw in zip(ids, vals):
        if i == -1:
            continue
        doc = handle.docs[int(i)]
        if handle.metric == "cosine":
            score = float(_score_from_ip(np.array([raw]))[0])
        else:
            score = float(_score_from_l2(np.array([raw]))[0])
        if score_threshold > 0.0 and score < score_threshold:
            continue
        results.append((doc, score))

    results.sort(key=lambda x: x[1], reverse=True)
    return results


# =========================
# Persistência
# =========================
def save_vectorstore(handle: VectorStoreHandle, name: str = "default") -> str:
    PATHS.index_dir.mkdir(parents=True, exist_ok=True)
    base = os.path.join(str(PATHS.index_dir), name)

    docs_path = f"{base}.docs.pkl"
    with open(docs_path, "wb") as f:
        pickle.dump(handle.docs, f)
    meta = {
        "backend": handle.backend,
        "dim": handle.dim,
        "metric": handle.metric,
        "normalized": handle.normalized,
    }
    meta_path = f"{base}.meta.pkl"
    with open(meta_path, "wb") as f:
        pickle.dump(meta, f)

    if handle.backend == "faiss":
        if not _FAISS_AVAILABLE:
            raise RuntimeError("FAISS não disponível no runtime para salvar índice FAISS.")
        faiss_path = f"{base}.faiss"
        faiss.write_index(handle.index, faiss_path)
        log.info(f"FAISS salvo em {faiss_path} e docs em {docs_path}")
    else:
        if handle.matrix is None:
            raise RuntimeError("Matrix ausente no backend NumPy.")
        npy_path = f"{base}.npz"
        np.savez_compressed(npy_path, matrix=handle.matrix)
        log.info(f"NumPy store salvo em {npy_path}; docs/meta em {docs_path}, {meta_path}")

    return base


def load_vectorstore(name: str = "default") -> Optional[VectorStoreHandle]:
    base = os.path.join(str(PATHS.index_dir), name)
    docs_path = f"{base}.docs.pkl"
    meta_path = f"{base}.meta.pkl"

    if not (os.path.exists(docs_path) and os.path.exists(meta_path)):
        return None

    with open(docs_path, "rb") as f:
        docs: List[Document] = pickle.load(f)
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)

    backend = meta.get("backend", "faiss")
    dim = int(meta["dim"])
    metric = meta["metric"]
    normalized = bool(meta["normalized"])

    if backend == "faiss":
        if not _FAISS_AVAILABLE:
            raise RuntimeError("Tentativa de carregar FAISS sem faiss-cpu instalado.")
        faiss_path = f"{base}.faiss"
        if not os.path.exists(faiss_path):
            return None
        index = faiss.read_index(faiss_path)
        handle = VectorStoreHandle(
            backend="faiss",
            index=index,
            docs=docs,
            dim=dim,
            metric=metric,
            normalized=normalized,
            added=len(docs),
        )
        log.info(f"FAISS carregado de {faiss_path} (n={len(handle)})")
        return handle
    else:
        npy_path = f"{base}.npz"
        if not os.path.exists(npy_path):
            return None
        data = np.load(npy_path)
        matrix = data["matrix"]
        handle = VectorStoreHandle(
            backend="numpy",
            index=None,
            docs=docs,
            dim=dim,
            metric=metric,
            normalized=normalized,
            added=len(docs),
            matrix=matrix,
        )
        log.info(f"NumPy store carregado de {npy_path} (n={len(handle)})")
        return handle
