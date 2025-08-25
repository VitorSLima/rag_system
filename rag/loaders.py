"""
Módulo de loaders — responsável por carregar arquivos PDF e Excel
em objetos Document do LangChain.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import List, Tuple

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader

import pandas as pd

from .config import log, human_bytes, AppDefaults


def load_pdf(file_name: str, file_bytes: bytes) -> List[Document]:
    """
    Carrega um PDF em lista de Documents.
    """
    tmp_path = Path(f"/tmp/{file_name}")
    tmp_path.write_bytes(file_bytes)

    loader = PyPDFLoader(str(tmp_path))
    docs = loader.load()

    # Adiciona metadados extras
    for d in docs:
        d.metadata["source"] = file_name
    log.info(f"PDF carregado: {file_name} ({len(docs)} páginas)")
    return docs


def load_excel(file_name: str, file_bytes: bytes) -> List[Document]:
    """
    Carrega uma planilha Excel (.xlsx ou .xls) em lista de Documents.
    Cada aba vira um Document, com conteúdo em formato tabular simples.
    """
    docs: List[Document] = []
    file_size = len(file_bytes)
    if file_size > AppDefaults.MAX_FILE_SIZE_MB * 1024 * 1024:
        log.warning(f"Arquivo {file_name} ignorado: excede {AppDefaults.MAX_FILE_SIZE_MB} MB.")
        return docs

    xls = pd.ExcelFile(io.BytesIO(file_bytes))
    for sheet in xls.sheet_names:
        df = xls.parse(sheet)
        text = df.to_csv(index=False)  # representação em CSV
        docs.append(
            Document(
                page_content=text,
                metadata={"source": file_name, "sheet": sheet, "rows": len(df), "cols": len(df.columns)},
            )
        )
    log.info(f"Excel carregado: {file_name} ({len(docs)} abas)")
    return docs


def load_documents_from_uploads(files: List[Tuple[str, bytes]]) -> List[Document]:
    """
    Recebe uma lista de (nome, bytes) e retorna todos os Documents.
    """
    all_docs: List[Document] = []
    for fname, fbytes in files:
        ext = Path(fname).suffix.lower()
        try:
            if ext == ".pdf":
                all_docs.extend(load_pdf(fname, fbytes))
            elif ext in {".xlsx", ".xls"}:
                all_docs.extend(load_excel(fname, fbytes))
            else:
                log.warning(f"Extensão não suportada: {fname}")
        except Exception as e:
            log.error(f"Falha ao carregar {fname}: {e}", exc_info=True)
    log.info(f"Total de documentos carregados: {len(all_docs)}")
    return all_docs
