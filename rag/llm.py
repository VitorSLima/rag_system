"""
Módulo responsável por inicializar LLMs de chat via Ollama.
"""

from __future__ import annotations

from langchain_community.chat_models import ChatOllama
from langchain_core.language_models.chat_models import BaseChatModel

from .config import log, AppDefaults, get_ollama_base_url


def get_chat_llm(
    model: str = AppDefaults.LLM_MODEL,
    temperature: float = AppDefaults.TEMPERATURE,
    base_url: str = get_ollama_base_url(),
) -> BaseChatModel:
    """
    Retorna um ChatOllama configurado.
    """
    log.info(f"Inicializando ChatOllama: model={model}, temp={temperature}, base_url={base_url}")
    llm = ChatOllama(
        model=model,
        temperature=temperature,
        base_url=base_url,
    )
    return llm
