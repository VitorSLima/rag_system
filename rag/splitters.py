"""
Módulo responsável por criar e configurar o Text Splitter.
Divide os documentos em chunks de tamanho ajustável.
"""

from __future__ import annotations

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from typing import List

from .config import log, AppDefaults


def build_text_splitter(chunk_size: int = AppDefaults.CHUNK_SIZE,
                        chunk_overlap: int = AppDefaults.CHUNK_OVERLAP) -> RecursiveCharacterTextSplitter:
    """
    Cria um splitter configurado.
    Usa RecursiveCharacterTextSplitter (bom para PDFs e textos mistos).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )
    log.info(f"TextSplitter criado (chunk={chunk_size}, overlap={chunk_overlap})")
    return splitter


def split_documents(docs: List[Document],
                    chunk_size: int = AppDefaults.CHUNK_SIZE,
                    chunk_overlap: int = AppDefaults.CHUNK_OVERLAP) -> List[Document]:
    """
    Divide uma lista de documentos em chunks menores.
    """
    splitter = build_text_splitter(chunk_size, chunk_overlap)
    chunks = splitter.split_documents(docs)
    log.info(f"Divididos {len(docs)} docs em {len(chunks)} chunks")
    return chunks
