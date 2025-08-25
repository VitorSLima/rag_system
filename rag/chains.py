"""
Módulo de construção de cadeias RAG.
Agora com suporte a templates selecionáveis e template customizado.

Uso típico:
    llm = get_chat_llm(...)
    chain = build_rag_chain(llm, template_key="qa_citations")
    answer = chain.invoke({"question": query, "context": context_text})

Ou com template customizado:
    custom = "Use APENAS o contexto...\n\n{context}\n\nPergunta: {question}\n..."
    chain = build_rag_chain(llm, custom_template=custom)
"""

from __future__ import annotations

from typing import Optional

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_core.language_models.chat_models import BaseChatModel

from .templates import get_template_body, list_templates


def _make_prompt_from_template_body(template_body: str) -> ChatPromptTemplate:
    """
    Constrói um ChatPromptTemplate a partir de uma string que contenha
    os placeholders {context} e {question}.
    """
    # Valida placeholders essenciais
    missing = []
    if "{context}" not in template_body:
        missing.append("{context}")
    if "{question}" not in template_body:
        missing.append("{question}")
    if missing:
        raise ValueError(
            f"Template inválido: faltando placeholder(s) {', '.join(missing)}."
        )

    return ChatPromptTemplate.from_template(template_body)


def build_rag_chain(
    llm: BaseChatModel,
    *,
    template_key: Optional[str] = None,
    custom_template: Optional[str] = None,
) -> RunnableSequence:
    """
    Constrói a cadeia RAG (prompt -> LLM).
    - Se `custom_template` for fornecido, ele tem prioridade.
    - Caso contrário, se `template_key` for fornecido, usa o corpo cadastrado em `rag/templates.py`.
    - Se nenhum for fornecido, usa o template 'qa_brief' (default).

    Parâmetros esperados em `invoke`:
      - question: str
      - context: str
    """
    if custom_template:
        prompt = _make_prompt_from_template_body(custom_template)
    else:
        key = template_key or "qa_brief"
        try:
            body = get_template_body(key)
        except KeyError as e:
            available = ", ".join(list_templates())
            raise ValueError(
                f"Template '{key}' não encontrado. Templates disponíveis: {available}"
            ) from e
        prompt = _make_prompt_from_template_body(body)

    # Cadeia simples: {context, question} → prompt → llm
    chain: RunnableSequence = prompt | llm
    return chain
