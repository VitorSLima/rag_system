"""
Ferramentas de histórico para RAG conversacional.

- condense_question: reescreve a pergunta do usuário de forma autossuficiente usando o histórico
- compact_history: reduz o histórico às últimas N trocas
- format_history_for_prompt: utilitário (se quiser injetar {history} em prompts no futuro)
"""

from __future__ import annotations

from typing import List, Dict, Any

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models.chat_models import BaseChatModel


CONDENSER_TEMPLATE_PT = """Você receberá um histórico curto de conversa (usuário e assistente) e a última pergunta do usuário.
Reescreva a pergunta em uma forma COMPLETA e AUTOSSUFICIENTE, preservando o idioma original (português).
Não inclua referências ao "histórico" na pergunta final. Não adicione informações novas.
Se houver pedido de "agora em tabela" ou "formate assim", mantenha essa instrução no texto.

=== HISTÓRICO (mais recente por último) ===
{history}

=== PERGUNTA ATUAL ===
{question}

=== SAÍDA ESPERADA ===
Uma ÚNICA linha com a pergunta reescrita e autossuficiente.
"""


def _history_to_text(history: List[Dict[str, Any]], max_chars: int = 2000) -> str:
    """
    Converte o histórico (lista de dicts {"role": "user"/"assistant", "content": str})
    em texto compacto "User: ...\nAssistant: ...". Limita tamanho total.
    """
    lines: List[str] = []
    acc = 0
    for msg in history:
        role = msg.get("role", "assistant")
        content = (msg.get("content") or "").strip()
        prefix = "Usuário" if role == "user" else "Assistente"
        line = f"{prefix}: {content}"
        if acc + len(line) > max_chars:
            break
        lines.append(line)
        acc += len(line)
    return "\n".join(lines)


def compact_history(history: List[Dict[str, Any]], turns: int = 4) -> List[Dict[str, Any]]:
    """
    Mantém apenas as últimas `turns` mensagens do usuário E as últimas `turns` do assistente,
    preservando a ordem. Simples e eficiente para condensação.
    """
    if not history:
        return []
    # Pega a cauda do histórico (até 2*turns mensagens aproximadamente)
    tail = history[-(2 * turns) :]
    return tail


def format_history_for_prompt(history: List[Dict[str, Any]], max_chars: int = 2000) -> str:
    """
    Retorna o histórico em texto compacto, pronto para prompt (se desejar injetar {history}).
    """
    return _history_to_text(history, max_chars=max_chars)


def condense_question(llm: BaseChatModel, history: List[Dict[str, Any]], question: str) -> str:
    """
    Usa um LLM barato/rápido para reescrever a pergunta com base no histórico.
    Retorna uma pergunta autossuficiente.
    """
    hist_text = _history_to_text(history)
    prompt = ChatPromptTemplate.from_template(CONDENSER_TEMPLATE_PT)
    chain = prompt | llm
    out = chain.invoke({"history": hist_text, "question": question})
    # `out` pode ser um Message com `.content` ou uma string
    return out.content if hasattr(out, "content") else str(out)
