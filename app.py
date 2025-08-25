import json
import time
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

import requests
import streamlit as st
from langchain_core.documents import Document

# Módulos locais
from rag.config import AppDefaults, get_ollama_base_url, PATHS
from rag.loaders import load_documents_from_uploads
from rag.splitters import build_text_splitter
from rag.embeddings import get_embedding_fn, list_supported_ollama_embeddings
from rag.vectorstore import (
    build_or_update_vectorstore,
    search_with_scores,
    VectorStoreHandle,
    save_vectorstore,
    load_vectorstore,
)
from rag.llm import get_chat_llm
from rag.chains import build_rag_chain
from rag.templates import list_templates, get_template_info
from rag.history import condense_question, compact_history
from rag.reranker import load_reranker, rerank, DEFAULT_RERANKER_MODEL, ALT_RERANKERS

st.set_page_config(
    page_title="RAG com Ollama (PDF + Excel)",
    page_icon="🧩",
    layout="wide",
)

# =========================
# Estado
# =========================
def _init_session_state():
    if "vs_handle" not in st.session_state:
        st.session_state.vs_handle: Optional[VectorStoreHandle] = None
    if "docs_count" not in st.session_state:
        st.session_state.docs_count: int = 0
    if "last_build_params" not in st.session_state:
        st.session_state.last_build_params: dict = {}
    if "embed_fn" not in st.session_state:
        st.session_state.embed_fn = None
    if "uploads" not in st.session_state:
        st.session_state.uploads: List[Dict[str, Any]] = []
    if "chat_history" not in st.session_state:
        st.session_state.chat_history: List[Dict[str, Any]] = []
    if "template_selection" not in st.session_state:
        st.session_state.template_selection: Dict[str, Any] = {"key": "qa_brief", "custom": None}
    if "ollama_models_cache" not in st.session_state:
        st.session_state.ollama_models_cache: Dict[str, Any] = {"time": 0, "names": []}
    if "index_name" not in st.session_state:
        st.session_state.index_name = "default"
    if "last_context_docs" not in st.session_state:
        st.session_state.last_context_docs: List[Document] = []
    if "reranker" not in st.session_state:
        st.session_state.reranker = None  # cache do handle do reranker

# =========================
# Ollama helpers
# =========================
def _ollama_list_models() -> List[str]:
    base = get_ollama_base_url()
    try:
        resp = requests.get(f"{base}/api/tags", timeout=10)
        resp.raise_for_status()
        data = resp.json()
        names = [m.get("name") for m in data.get("models", []) if m.get("name")]
        return sorted(set(names))
    except Exception:
        return []

def _ollama_pull_model(name: str) -> bool:
    if not name or not name.strip():
        st.sidebar.warning("Informe um nome de modelo para baixar (ex.: `nomic-embed-text` ou `qwen2.5:7b-instruct`).")
        return False
    base = get_ollama_base_url()
    url = f"{base}/api/pull"
    payload = {"name": name.strip()}

    st.sidebar.info(f"Iniciando download de `{name}`...")
    progress = st.sidebar.progress(0)
    status_box = st.sidebar.empty()

    try:
        with requests.post(url, json=payload, stream=True, timeout=None) as r:
            r.raise_for_status()
            for line in r.iter_lines(decode_unicode=True):
                if not line:
                    continue
                try:
                    evt = json.loads(line)
                except Exception:
                    continue
                if "error" in evt:
                    status_box.error(f"Erro: {evt['error']}")
                    progress.progress(0)
                    return False
                if "status" in evt:
                    status_box.write(evt["status"])
                completed = evt.get("completed")
                total = evt.get("total")
                if isinstance(completed, int) and isinstance(total, int) and total > 0:
                    progress.progress(max(0, min(1, completed / total)))
            progress.progress(1.0)
            status_box.success(f"Modelo `{name}` baixado com sucesso.")
            return True
    except Exception as e:
        st.sidebar.error(f"Falha ao baixar modelo: {e}")
    progress.progress(0)
    return False

def _embedding_candidates_from_names(names: List[str]) -> List[str]:
    heuristics = ("embed", "bge", "e5", "mxbai")
    cands = [n for n in names if any(h in n.lower() for h in heuristics)]
    for sug in list_supported_ollama_embeddings(default_first=True):
        if sug not in cands:
            cands.append(sug)
    base_sugs = set(list_supported_ollama_embeddings())
    return sorted(set(cands), key=lambda x: (0 if any(x.startswith(s) for s in base_sugs) else 1, x))

def _is_model_not_found_error(err: Exception) -> Optional[str]:
    text = str(err)
    if "not found" in text and "model" in text:
        import re
        m = re.search(r'model\s+[\"\'“”]?([^\s\"\'“”]+)[\"\'“”]?\s+not found', text, flags=re.IGNORECASE)
        if m:
            return m.group(1)
        return ""
    return None

def _ollama_status_box():
    base = get_ollama_base_url()
    st.sidebar.subheader("Ollama")
    col1, col2 = st.sidebar.columns([1, 1])
    try:
        ver = requests.get(f"{base}/api/version", timeout=5).json().get("version", "desconhecida")
        col1.success(f"Versão: {ver}")
    except Exception:
        col1.error("Sem resposta")
    try:
        tags = _ollama_list_models()
        col2.info(f"Modelos: {len(tags)}")
    except Exception:
        col2.warning("Modelos: ?")
    st.sidebar.caption(f"Endpoint: {base}")

# =========================
# UI helpers
# =========================
def _header():
    st.title("🧩 RAG com Ollama — PDFs & Excel")
    st.caption(
        "Carregue documentos, selecione quais indexar, ajuste chunking/embeddings e converse no chat. "
        "Agora com RAG conversacional, reranker e expansão por vizinhos."
    )

def _sidebar_settings() -> dict:
    st.sidebar.header("⚙️ Configurações")
    _ollama_status_box()

    # ----- Modelos (Ollama)
    st.sidebar.subheader("Modelos (Ollama)")
    col_m1, col_m2 = st.sidebar.columns([1, 1], gap="small")
    refresh_models = col_m1.button("🔄 Atualizar lista")
    with col_m2:
        with st.expander("⬇️ Baixar modelo"):
            model_to_pull = st.text_input(
                "Nome do modelo a baixar",
                value="",
                placeholder="ex.: qwen2.5:7b-instruct, nomic-embed-text",
                key="pull_input",
            )
            if st.button("Baixar"):
                if _ollama_pull_model(model_to_pull):
                    st.session_state.ollama_models_cache = {"time": 0, "names": []}

    now = time.time()
    if refresh_models or (now - st.session_state.ollama_models_cache["time"] > 15):
        names = _ollama_list_models()
        st.session_state.ollama_models_cache = {"time": now, "names": names}
    else:
        names = st.session_state.ollama_models_cache["names"]

    llm_default = AppDefaults.LLM_MODEL
    emb_default = AppDefaults.EMBEDDING_MODEL
    llm_options = sorted(set(names + ([llm_default] if llm_default not in names else [])))
    emb_options = _embedding_candidates_from_names(names)
    if emb_default not in emb_options:
        emb_options = [emb_default] + emb_options

    llm_model = st.sidebar.selectbox(
        "Modelo de chat (LLM)",
        options=llm_options if llm_options else [llm_default],
        index=llm_options.index(llm_default) if llm_default in llm_options else 0,
        help="Modelos disponíveis no Ollama para chat.",
    )

    embedding_model = st.sidebar.selectbox(
        "Modelo de embedding",
        options=emb_options if emb_options else list_supported_ollama_embeddings(default_first=True),
        index=0,
        help="Selecione um modelo de embeddings (ex.: nomic-embed-text, bge-m3).",
    )

    # Temperatura
    temperature = st.sidebar.slider(
        "Temperatura",
        min_value=0.0, max_value=1.0, value=AppDefaults.TEMPERATURE, step=0.05,
        help="Valores baixos = respostas mais determinísticas."
    )

    # Chunking
    st.sidebar.subheader("Chunking")
    chunk_size = st.sidebar.slider(
        "Tamanho do chunk", min_value=200, max_value=4000,
        value=AppDefaults.CHUNK_SIZE, step=50,
        help="Número aproximado de caracteres por chunk.",
    )
    chunk_overlap = st.sidebar.slider(
        "Sobreposição (overlap)", min_value=0, max_value=1000,
        value=AppDefaults.CHUNK_OVERLAP, step=25,
        help="Caracteres repetidos entre chunks consecutivos.",
    )

    # Busca
    st.sidebar.subheader("Busca")
    top_k = st.sidebar.slider(
        "Top-K (nº de chunks a recuperar)", min_value=1, max_value=50,
        value=AppDefaults.TOP_K, step=1,
    )
    score_threshold = st.sidebar.slider(
        "Limiar de relevância (0.0 = sem filtro)", min_value=0.0, max_value=1.0,
        value=AppDefaults.SCORE_THRESHOLD, step=0.01,
        help="Descarta resultados com similaridade abaixo do limiar.",
    )

    # Reranker
    st.sidebar.subheader("Reranker")
    use_reranker = st.sidebar.checkbox("Usar reranker (experimental)", value=False, help="Desabilitado por padrão devido a problemas de compatibilidade. Habilite apenas se FlagEmbedding estiver instalado corretamente.")
    reranker_model = st.sidebar.selectbox(
        "Modelo do reranker",
        options=[DEFAULT_RERANKER_MODEL] + ALT_RERANKERS,
        index=0,
        help="Requer FlagEmbedding/PyTorch. Se indisponível, o app continua sem rerank.",
    )
    pool_factor = st.sidebar.slider(
        "Candidate pool (x Top-K)",
        min_value=1, max_value=10, value=3, step=1,
        help="Nº de candidatos que vêm do vetor-store antes do rerank. Pool = Top-K * fator.",
    )

    # Expansão de vizinhos (continuação de tabela entre páginas)
    st.sidebar.subheader("Expansão por vizinhos")
    neighbor_window = st.sidebar.slider(
        "Janela de vizinhos (±N)", min_value=0, max_value=3, value=1, step=1,
        help="Inclui automaticamente os N vizinhos anteriores e posteriores do mesmo arquivo.",
    )
    neighbor_max_total = st.sidebar.slider(
        "Limite do contexto expandido", min_value=4, max_value=30, value= max(8, top_k + 4), step=1,
        help="Número máximo de chunks no contexto após a expansão por vizinhos.",
    )

    # Persistência
    st.sidebar.subheader("Persistência do índice")
    st.session_state.index_name = st.sidebar.text_input("Nome do índice", value=st.session_state.index_name)
    col_p1, col_p2 = st.sidebar.columns([1, 1])
    if col_p1.button("💾 Salvar índice"):
        if st.session_state.vs_handle is None or len(st.session_state.vs_handle) == 0:
            st.sidebar.warning("Nenhum índice para salvar.")
        else:
            base = save_vectorstore(st.session_state.vs_handle, name=st.session_state.index_name)
            st.sidebar.success(f"Índice salvo como '{Path(base).name}'.")
    if col_p2.button("📂 Carregar índice"):
        handle = load_vectorstore(name=st.session_state.index_name)
        if handle is None:
            st.sidebar.error("Índice não encontrado.")
        else:
            st.session_state.vs_handle = handle
            st.session_state.docs_count = len(handle)
            st.sidebar.success(f"Índice '{st.session_state.index_name}' carregado (n={len(handle)}).")

    # Carrega/atualiza cache do reranker
    if use_reranker:
        try:
            rr = load_reranker(reranker_model)
            st.session_state.reranker = rr
            if not rr.available:
                st.sidebar.warning(
                    "⚠️ Reranker indisponível (FlagEmbedding/PyTorch não instalado ou falha ao carregar). "
                    "Seguindo sem rerank. Para instalar: pip install FlagEmbedding torch"
                )
        except Exception as e:
            st.sidebar.error(f"Erro ao carregar reranker: {e}")
            st.session_state.reranker = None
    else:
        st.session_state.reranker = None

    return {
        "llm_model": llm_model.strip(),
        "temperature": float(temperature),
        "embedding_model": embedding_model.strip(),
        "chunk_size": int(chunk_size),
        "chunk_overlap": int(chunk_overlap),
        "top_k": int(top_k),
        "score_threshold": float(score_threshold),
        "use_reranker": bool(use_reranker),
        "reranker_model": reranker_model,
        "pool_factor": int(pool_factor),
        "neighbor_window": int(neighbor_window),
        "neighbor_max_total": int(neighbor_max_total),
    }

# =========================
# Upload & Index
# =========================
def _uploader_area() -> None:
    st.markdown("### 📥 Upload de arquivos")
    uploads = st.file_uploader(
        "Envie PDFs e/ou planilhas Excel",
        type=["pdf", "xlsx", "xls"],
        accept_multiple_files=True,
        help="Arquivos suportados: .pdf, .xlsx, .xls",
    )
    if uploads:
        existing_names = {u["name"] for u in st.session_state.uploads}
        for up in uploads:
            if up.name not in existing_names:
                st.session_state.uploads.append(
                    {"name": up.name, "bytes": up.read(), "selected": True}
                )
    if not st.session_state.uploads:
        st.info("Nenhum arquivo enviado ainda.")
        return

    st.markdown("#### Arquivos enviados")
    cols = st.columns([0.1, 0.6, 0.3])
    cols[0].markdown("**Use**")
    cols[1].markdown("**Nome**")
    cols[2].markdown("**Ações**")

    to_delete: List[int] = []
    for idx, item in enumerate(st.session_state.uploads):
        c0, c1, c2 = st.columns([0.1, 0.6, 0.3])
        item["selected"] = c0.checkbox("", value=item.get("selected", True), key=f"sel_{idx}")
        c1.write(item["name"])
        if c2.button("Remover", key=f"rm_{idx}"):
            to_delete.append(idx)
    for i in reversed(to_delete):
        del st.session_state.uploads[i]

    if st.session_state.uploads:
        col_a, col_b, col_c = st.columns([1, 1, 1])
        if col_a.button("Selecionar todos"):
            for item in st.session_state.uploads:
                item["selected"] = True
        if col_b.button("Desmarcar todos"):
            for item in st.session_state.uploads:
                item["selected"] = False
        if col_c.button("Limpar lista"):
            st.session_state.uploads = []

def _build_index_area(settings: dict):
    st.markdown("### 🧱 Indexação")
    col_a, col_b = st.columns([1, 1])
    with col_a:
        do_rebuild = st.button("🔁 (Re)indexar documentos", type="primary", use_container_width=True)
    with col_b:
        do_clear = st.button("🧹 Limpar índice", use_container_width=True)

    if do_clear:
        st.session_state.vs_handle = None
        st.session_state.docs_count = 0
        st.session_state.last_build_params = {}
        st.session_state.embed_fn = None
        st.session_state.last_context_docs = []
        st.success("Índice limpo!")

    if do_rebuild:
        selected_files: List[Tuple[str, bytes]] = [
            (item["name"], item["bytes"]) for item in st.session_state.uploads if item.get("selected", False)
        ]
        if not selected_files:
            st.warning("Selecione ao menos um arquivo para indexar.")
            return

        with st.spinner("Processando e indexando documentos..."):
            # 1) Carregar
            docs: List[Document] = load_documents_from_uploads(selected_files)

            # 2) Splitter
            splitter = build_text_splitter(settings["chunk_size"], settings["chunk_overlap"])
            chunks = splitter.split_documents(docs)

            # 3) Embeddings (auto-pull se necessário)
            try:
                embed_fn = get_embedding_fn(model=settings["embedding_model"])
                _ = embed_fn("ping")
                st.session_state.embed_fn = embed_fn
            except Exception as e:
                missing = _is_model_not_found_error(e)
                if missing is not None:
                    model_to_pull = settings["embedding_model"] if missing == "" else missing
                    st.warning(f"Modelo de embedding ausente: `{model_to_pull}`. Baixando automaticamente…")
                    if _ollama_pull_model(model_to_pull):
                        embed_fn = get_embedding_fn(model=settings["embedding_model"])
                        _ = embed_fn("ping")
                        st.session_state.embed_fn = embed_fn
                        st.session_state.ollama_models_cache = {"time": 0, "names": []}
                    else:
                        st.error("Não foi possível baixar o modelo de embedding automaticamente.")
                        return
                else:
                    st.error(f"Falha ao inicializar embedding: {e}")
                    return

            # 4) Vector store
            vs_handle = build_or_update_vectorstore(
                chunks=chunks,
                embeddings=st.session_state.embed_fn,
                existing=st.session_state.vs_handle,
            )

            st.session_state.vs_handle = vs_handle
            st.session_state.docs_count = len(chunks)
            st.session_state.last_build_params = {
                k: v for k, v in settings.items() if k in {"embedding_model", "chunk_size", "chunk_overlap"}
            }
            st.session_state.last_context_docs = []

        st.success(
            f"Indexação concluída! {st.session_state.docs_count} chunks no índice "
            f"(embedding='{settings['embedding_model']}', chunk={settings['chunk_size']}, overlap={settings['chunk_overlap']})."
        )

# =========================
# Templates / Chat
# =========================
def _template_selector() -> Tuple[Optional[str], Optional[str], bool]:
    st.markdown("#### 🎛️ Resposta")
    col_t1, col_t2 = st.columns([2, 1])
    avail = list_templates()
    display_options = [f"{k} — {get_template_info(k).name}" for k in avail] + ["custom — Template personalizado"]

    current_key = st.session_state.template_selection.get("key", "qa_brief")
    try:
        default_idx = display_options.index(f"{current_key} — {get_template_info(current_key).name}")
    except Exception:
        default_idx = 0

    sel = col_t1.selectbox("Template", options=display_options, index=default_idx)
    force_table = col_t2.checkbox("🧾 Forçar saída em tabela", value=False, help="Ignora o template e força tabela Markdown")

    template_key: Optional[str] = None
    custom_template: Optional[str] = None

    if force_table:
        st.info("Saída em tabela Markdown será forçada neste turno.")
        st.session_state.template_selection = {"key": "table_pt", "custom": None}
        return "table_pt", None, True

    if sel.startswith("custom"):
        st.info("Edite seu template abaixo. É obrigatório conter {context} e {question}.")
        custom_template = st.text_area(
            "Template personalizado",
            value=(
                st.session_state.template_selection.get("custom")
                or "Você responderá APENAS com base no contexto.\n\n"
                   "=== CONTEXTO ===\n{context}\n\n"
                   "=== PERGUNTA ===\n{question}\n\n"
                   "Responda de forma clara e objetiva. Se não houver informação suficiente, diga isso."
            ),
            height=220,
        )
        st.session_state.template_selection = {"key": "custom", "custom": custom_template}
        return None, custom_template, False
    else:
        template_key = sel.split(" — ", 1)[0]
        st.session_state.template_selection = {"key": template_key, "custom": None}
        with st.expander("ℹ️ Descrição do template selecionado"):
            info = get_template_info(template_key)
            st.markdown(f"**{info.name}**\n\n{info.description}")
        return template_key, None, False

def _render_chat_history():
    for msg in st.session_state.chat_history:
        role = msg.get("role", "assistant")
        content = msg.get("content", "")
        with st.chat_message("user" if role == "user" else "assistant"):
            st.markdown(content)

def _merge_context_docs(current_docs: List[Document], prev_docs: List[Document], max_prev: int = 3) -> List[Document]:
    def _key(d: Document) -> tuple:
        return (
            d.metadata.get("source"),
            d.metadata.get("sheet"),
            d.page_content[:120],
        )
    seen = set(_key(d) for d in current_docs)
    merged = list(current_docs)
    added = 0
    for d in prev_docs:
        k = _key(d)
        if k in seen:
            continue
        merged.append(d)
        seen.add(k)
        added += 1
        if added >= max_prev:
            break
    return merged

# ---- Expansão por vizinhos (resolve tabelas que continuam em outra página)
def _expand_with_neighbors(
    handle: VectorStoreHandle,
    base_docs: List[Document],
    window: int = 1,
    max_total: int = 12,
) -> List[Document]:
    """
    Para cada doc recuperado, inclui vizinhos por posição (__pos) do MESMO arquivo.
    Ex.: window=1 => inclui ±1; window=2 => ±1 e ±2. Limita o total a max_total.
    """
    if not base_docs:
        return []

    # Índice pos -> doc
    pos_to_doc = {}
    for d in handle.docs:
        pos = d.metadata.get("__pos")
        if isinstance(pos, int):
            pos_to_doc[pos] = d

    seen = set()
    out: List[Document] = []

    def _add(d: Document):
        pos = d.metadata.get("__pos")
        src = d.metadata.get("source")
        key = (src, pos)
        if isinstance(pos, int) and key not in seen:
            out.append(d)
            seen.add(key)

    # adiciona base
    for d in base_docs:
        _add(d)

    # vizinhos
    for d in list(out):
        if len(out) >= max_total:
            break
        src = d.metadata.get("source")
        pos = d.metadata.get("__pos")
        if not isinstance(pos, int):
            continue
        for off in range(1, window + 1):
            for neigh_pos in (pos - off, pos + off):
                nd = pos_to_doc.get(neigh_pos)
                if nd and nd.metadata.get("source") == src:
                    _add(nd)
                    if len(out) >= max_total:
                        break
            if len(out) >= max_total:
                break

    return out[:max_total]

def _chat_area(settings: dict):
    st.markdown("### 💬 Chat RAG")

    col_h1, col_h2 = st.columns([1, 1])
    if col_h1.button("🧽 Limpar chat"):
        st.session_state.chat_history = []
        st.experimental_rerun()
    if col_h2.button("🧹 Limpar índice"):
        st.session_state.vs_handle = None
        st.session_state.docs_count = 0
        st.session_state.last_build_params = {}
        st.session_state.embed_fn = None
        st.session_state.last_context_docs = []
        st.experimental_rerun()

    template_key, custom_template, force_table = _template_selector()
    if force_table:
        template_key = "table_pt"; custom_template = None
    if not template_key and not custom_template:
        template_key = "qa_brief"

    _render_chat_history()

    query = st.chat_input(placeholder="Digite sua pergunta…")
    if not query:
        return

    st.session_state.chat_history.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    if st.session_state.vs_handle is None or st.session_state.embed_fn is None:
        warning_msg = "Você precisa (re)indexar documentos primeiro." if st.session_state.vs_handle is None else "Embeddings não inicializados. Reindexe os documentos."
        with st.chat_message("assistant"):
            st.warning(warning_msg)
        st.stop()

    with st.chat_message("assistant"):
        try:
            with st.spinner("Consultando…"):
                # 1) LLM principal
                llm = get_chat_llm(model=settings["llm_model"], temperature=settings["temperature"])

                # 2) Condensar a pergunta (history-aware)
                small_hist = compact_history(st.session_state.chat_history, turns=4)
                standalone_q = condense_question(llm, small_hist, query).strip() or query

                # 3) Retrieval com pool aumentado
                pool_k = max(settings["top_k"], settings["top_k"] * settings["pool_factor"])
                retrieved_pool = search_with_scores(
                    handle=st.session_state.vs_handle,
                    query=standalone_q,
                    top_k=pool_k,
                    score_threshold=settings["score_threshold"],
                    embed_fn=st.session_state.embed_fn,
                )
                pool_docs = [doc for (doc, _score) in retrieved_pool]

                # 4) Reranker (opcional)
                if settings["use_reranker"] and st.session_state.reranker is not None:
                    rr = st.session_state.reranker
                    final_pairs = rerank(rr, standalone_q, pool_docs, top_k=settings["top_k"])
                    if not rr.available:
                        st.info("Reranker indisponível — usando ranking original.")
                        final_pairs = [(d, s) for d, s in zip(pool_docs[: settings["top_k"]], [1.0] * min(len(pool_docs), settings["top_k"]))]
                else:
                    final_pairs = [(doc, sc) for (doc, sc) in retrieved_pool[: settings["top_k"]]]

                retrieved_docs = [d for (d, _s) in final_pairs]

                # 5) Expansão por vizinhos (±window)
                expanded_docs = _expand_with_neighbors(
                    handle=st.session_state.vs_handle,
                    base_docs=retrieved_docs,
                    window=settings["neighbor_window"],
                    max_total=settings["neighbor_max_total"],
                )

                # 6) Mescla com contexto anterior (carry-over leve)
                context_docs = _merge_context_docs(expanded_docs, st.session_state.last_context_docs, max_prev=3)

                # 7) Monta contexto numerado
                context_text = "\n\n".join(
                    f"[{i+1}] Fonte: {d.metadata.get('source','')} "
                    f"{'(aba: ' + d.metadata.get('sheet') + ')' if d.metadata.get('sheet') else ''}\n"
                    f"{d.page_content}"
                    for i, d in enumerate(context_docs)
                )

                # 8) Cadeia RAG (template efetivo)
                chain = build_rag_chain(llm, template_key=template_key, custom_template=custom_template)
                raw_answer = chain.invoke({"question": standalone_q, "context": context_text})
                answer_text = raw_answer.content if hasattr(raw_answer, "content") else str(raw_answer)
                st.markdown(answer_text)

                # 9) Fontes (ranking final antes da expansão, para referência)
                if final_pairs:
                    st.markdown("---")
                    st.markdown("**Fontes consultadas (ranking final):**")
                    for idx, (doc, score) in enumerate(final_pairs, start=1):
                        src = doc.metadata.get("source", "desconhecida")
                        sheet = doc.metadata.get("sheet")
                        subtitle = f"{src}" + (f" — aba: {sheet}" if sheet else "")
                        st.markdown(f"- **[{idx}]** {subtitle} &nbsp;·&nbsp; _score: {score:.3f}_")

                # 10) Atualiza histórico e “último contexto”
                st.session_state.chat_history.append({"role": "assistant", "content": answer_text})
                st.session_state.last_context_docs = context_docs[:5]

        except Exception as e:
            st.exception(e)

# =========================
# Main
# =========================
def main():
    _init_session_state()
    _header()
    settings = _sidebar_settings()

    tab_upload, tab_chat = st.tabs(["📥 Upload & Index", "💬 Chat RAG"])

    with tab_upload:
        st.markdown(f"**Pasta de índices:** `{PATHS.index_dir}`")
        _uploader_area()
        st.divider()
        _build_index_area(settings)
        with st.expander("ℹ️ Dicas rápidas", expanded=False):
            st.markdown(
                """
- Garanta que os modelos foram baixados:
  - `ollama pull llama3.1:8b` (ou outro de sua escolha)
  - `ollama pull nomic-embed-text` (ou outro de embeddings)
- Para tabelas que cruzam páginas:
  - Aumente **chunk_size** (≈2200–3000) e **overlap** (≈200–400)
  - Use **Top-K** 5–8, **pool** maior e **Reranker**
  - Ajuste **Janela de vizinhos (±N)** para 1 ou 2
- Você pode **salvar/carregar** o índice na sidebar para evitar reindexar.
                """
            )

    with tab_chat:
        _chat_area(settings)

if __name__ == "__main__":
    main()
