# 🧩 RAG com Ollama + LangChain + Streamlit

Projeto de exemplo em **Python** para processamento de documentos (**PDF / Excel**) com **RAG** (Retrieval-Augmented Generation), utilizando:

- [LangChain](https://python.langchain.com/)
- [Ollama](https://ollama.com/) (LLMs e embeddings)
- [Streamlit](https://streamlit.io/) (interface web)
- [FAISS](https://github.com/facebookresearch/faiss) (vetorstore em memória)

---

## 🚀 Funcionalidades

- Upload de **PDFs** e **planilhas Excel (.xls / .xlsx)**  
- Controle dinâmico de parâmetros:
  - **Chunk size** e **Overlap**
  - **Top-K** (número de chunks recuperados)
  - **Score threshold** (limiar de relevância)
  - **Temperatura** do LLM
  - **Modelo de embeddings** (Ollama)
- Indexação em memória com **FAISS**
- Consulta em linguagem natural com **cadeia RAG**
- Exibição das **fontes recuperadas** com score de similaridade

---

## 📦 Requisitos

- **Python 3.10+**
- **[Ollama](https://ollama.com/)** instalado e rodando localmente  
  (por padrão em `http://localhost:11434`)
- Dependências listadas em `requirements.txt`

---

## ⚙️ Instalação e Setup

Clone o repositório e entre na pasta:

```bash
git clone https://github.com/seuusuario/rag-ollama-streamlit.git
cd rag-ollama-streamlit
