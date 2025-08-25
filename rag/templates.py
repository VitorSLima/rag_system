"""
Catálogo de templates de prompt para RAG.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class TemplateInfo:
    key: str
    name: str
    description: str
    body: str


TEMPLATES: Dict[str, TemplateInfo] = {
    "qa_brief": TemplateInfo(
        key="qa_brief",
        name="Q&A Objetivo (PT-BR)",
        description="Respostas diretas e curtas, citando quando não houver evidência no contexto.",
        body=(
            "Você é um(a) assistente especializado(a) em leitura de documentos. "
            "Responda à pergunta do usuário com base APENAS no contexto abaixo. "
            "Se a resposta não estiver clara no contexto, diga explicitamente: "
            "\"Não encontrei essa informação no contexto fornecido.\".\n\n"
            "=== CONTEXTO ===\n{context}\n\n"
            "=== PERGUNTA ===\n{question}\n\n"
            "=== INSTRUÇÕES ===\n"
            "- Seja conciso e direto (3–6 linhas quando possível).\n"
            "- Não invente dados.\n"
            "- Se houver números, unidades e datas, preserve-os conforme o texto.\n"
        ),
    ),
    "qa_citations": TemplateInfo(
        key="qa_citations",
        name="Q&A com Citações (PT-BR)",
        description="Acrescenta referências numéricas [1], [2], … mapeadas na ordem dos trechos do contexto.",
        body=(
            "Você é um(a) assistente para leitura de documentos. Responda usando SOMENTE o contexto. "
            "Inclua citações entre colchetes [1], [2], ... correspondendo à ordem dos trechos apresentados.\n\n"
            "=== CONTEXTO (cada bloco corresponde a uma fonte na ordem) ===\n{context}\n\n"
            "=== PERGUNTA ===\n{question}\n\n"
            "=== INSTRUÇÕES ===\n"
            "- Use [1], [2], ... para indicar os trechos mais relevantes.\n"
            "- Não invente referências.\n"
            "- Se não houver evidência, diga: \"Não encontrei essa informação no contexto fornecido.\".\n"
        ),
    ),
    "extractive": TemplateInfo(
        key="extractive",
        name="Resposta Estritamente Extractive (PT-BR)",
        description="Respostas somente com trechos literais do contexto, sem reescrita.",
        body=(
            "Abaixo há um contexto proveniente de documentos. EXTRAIA a resposta EXCLUSIVAMENTE com "
            "frases literais contidas no contexto (sem parafrasear ou completar). Se a informação "
            "não estiver presente, responda: \"Não encontrei essa informação no contexto fornecido.\".\n\n"
            "=== CONTEXTO ===\n{context}\n\n"
            "=== PERGUNTA ===\n{question}\n\n"
            "=== INSTRUÇÕES ===\n"
            "- Devolva apenas trechos literais do contexto, entre aspas.\n"
            "- Se houver múltiplos pontos, liste-os em bullets mantendo o texto original.\n"
            "- Não inclua nada que não esteja literalmente no contexto.\n"
        ),
    ),
    "structured": TemplateInfo(
        key="structured",
        name="Resposta Estruturada (PT-BR)",
        description="Formato com seções: Resumo, Detalhes, Limitações e Próximos Passos.",
        body=(
            "A seguir há um contexto. Responda APENAS com base nele, no formato estruturado abaixo.\n\n"
            "=== CONTEXTO ===\n{context}\n\n"
            "=== PERGUNTA ===\n{question}\n\n"
            "=== FORMATO DE SAÍDA ===\n"
            "## Resumo\n"
            "- (2–4 bullets)\n\n"
            "## Detalhes\n"
            "- (Bullets com fatos, números e datas exatas do contexto)\n\n"
            "## Limitações\n"
            "- (O que não pôde ser respondido com o contexto)\n\n"
            "## Próximos passos\n"
            "- (Sugestões objetivas, se aplicável)\n"
        ),
    ),
    "compliance": TemplateInfo(
        key="compliance",
        name="Checagem de Conformidade (PT-BR)",
        description="Determina se os itens da pergunta estão cobertos no contexto e lista evidências.",
        body=(
            "Você é um(a) revisor(a) de conformidade. Com base SOMENTE no contexto, responda se os "
            "critérios da pergunta estão ATENDIDOS ou NÃO ATENDIDOS e forneça evidências mínimas.\n\n"
            "=== CONTEXTO ===\n{context}\n\n"
            "=== PERGUNTA (critérios) ===\n{question}\n\n"
            "=== SAÍDA ===\n"
            "- **Status geral**: Atendido / Parcialmente atendido / Não atendido\n"
            "- **Evidências**: liste citações curtas entre aspas\n"
            "- **Observações**: riscos, lacunas e itens ambíguos\n"
        ),
    ),
    "table_pt": TemplateInfo(
        key="table_pt",
        name="Tabela Markdown (PT-BR)",
        description="Força saída em tabela Markdown | col1 | col2 | … | baseada apenas no contexto.",
        body=(
            "Você é um(a) assistente de extração. Responda APENAS com base no contexto abaixo.\n\n"
            "=== CONTEXTO ===\n{context}\n\n"
            "=== PERGUNTA ===\n{question}\n\n"
            "=== INSTRUÇÕES DE FORMATO ===\n"
            "- Retorne uma TABELA MARKDOWN (começando com cabeçalho). Ex.:\n"
            "| Coluna 1 | Coluna 2 |\n"
            "|---|---|\n"
            "| valor | valor |\n"
            "- Se a informação não estiver presente, responda: \"Não encontrei essa informação no contexto fornecido.\".\n"
            "- Preserve números, unidades e datas conforme o texto.\n"
        ),
    ),
}


def list_templates() -> List[str]:
    order = ["qa_brief", "qa_citations", "table_pt", "structured", "extractive", "compliance"]
    return [k for k in order if k in TEMPLATES] + [k for k in TEMPLATES.keys() if k not in order]


def get_template_body(key: str) -> str:
    return TEMPLATES[key].body


def get_template_info(key: str) -> TemplateInfo:
    return TEMPLATES[key]
