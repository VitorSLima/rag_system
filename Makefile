# =========================
# Configurações
# =========================
PY          ?= python3.12
PIP         ?= $(PY) -m pip
VENV_DIR    ?= .venv
VENV_PY     := $(VENV_DIR)/bin/python
VENV_PIP    := $(VENV_DIR)/bin/pip
STREAMLIT   := $(VENV_DIR)/bin/streamlit

APP_FILE    ?= app.py
REQS_FILE   ?= requirements.txt

# Modelos padrão (podem ser sobrescritos via env: make models OLLAMA_LLM="..." OLLAMA_EMB="...")
OLLAMA_LLM  ?= llama3.1:8b
OLLAMA_EMB  ?= nomic-embed-text
# Se quiser puxar mais embeddings, separe por espaço:
EXTRA_EMB   ?=

# Ollama
OLLAMA_HOST ?= http://localhost:11434

# =========================
# Regras "públicas"
# =========================
.PHONY: help
help: ## Mostra este help
	@echo "Comandos disponíveis:"
	@awk 'BEGIN {FS = ":.*##"; printf "\n"} /^[a-zA-Z0-9_.-]+:.*?##/ { printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2 } /^##@/ { printf "\n\033[1m%s\033[0m\n", substr($$0,5) } ' $(MAKEFILE_LIST)
	@echo ""

.PHONY: env
env: ## Mostra variáveis de ambiente relevantes
	@echo "Python........: $(PY)"
	@echo "Pip...........: $(PIP)"
	@echo "Venv..........: $(VENV_DIR)"
	@echo "App...........: $(APP_FILE)"
	@echo "Reqs..........: $(REQS_FILE)"
	@echo "Ollama host...: $(OLLAMA_HOST)"
	@echo "LLM modelo....: $(OLLAMA_LLM)"
	@echo "Emb modelo....: $(OLLAMA_EMB)"
	@echo "Extra emb.....: $(EXTRA_EMB)"

.PHONY: check
check: ## Verifica pré-requisitos (python, pip, ollama)
	@command -v $(PY) >/dev/null 2>&1 || { echo "Erro: python3 não encontrado"; exit 1; }
	@$(PY) -c "import sys; print('Python OK:', sys.version.split()[0])"
	@command -v ollama >/dev/null 2>&1 || { echo "Erro: ollama não encontrado. Instale em https://ollama.com/"; exit 1; }
	@echo "Ollama OK:"
	@ollama --version || true
	@echo "Checando se o serviço do Ollama responde em $(OLLAMA_HOST)..."
	@curl -sSf $(OLLAMA_HOST)/api/tags >/dev/null && echo "Ollama endpoint OK" || (echo "Aviso: não consegui acessar $(OLLAMA_HOST). Certifique-se de que o ollama esteja rodando (ex.: 'ollama serve')."; exit 1)

.PHONY: venv
venv: ## Cria o ambiente virtual (.venv)
	test -d $(VENV_DIR) || $(PY) -m venv $(VENV_DIR)
	@echo "Venv em $(VENV_DIR)"

.PHONY: install
install: venv ## Instala/atualiza dependências
	$(VENV_PIP) install --upgrade pip
	$(VENV_PIP) install -r $(REQS_FILE)

.PHONY: run
run: ## Sobe a aplicação Streamlit
	@test -x $(STREAMLIT) || (echo "Streamlit não encontrado no venv. Rode 'make install' primeiro."; exit 1)
	$(STREAMLIT) run $(APP_FILE)

.PHONY: models
models: ## Baixa modelos do Ollama (LLM e embeddings)
	@echo "Baixando LLM: $(OLLAMA_LLM)"
	@ollama pull $(OLLAMA_LLM)
	@echo "Baixando embedding principal: $(OLLAMA_EMB)"
	@ollama pull $(OLLAMA_EMB)
	@if [ ! -z "$(EXTRA_EMB)" ]; then \
		echo "Baixando embeddings extras: $(EXTRA_EMB)"; \
		for m in $(EXTRA_EMB); do \
			ollama pull $$m; \
		done; \
	fi
	@echo "Modelos disponíveis:"
	@curl -s $(OLLAMA_HOST)/api/tags | jq -r '.models[]?.name' 2>/dev/null || ollama list || true

.PHONY: ping-ollama
ping-ollama: ## Testa o endpoint do Ollama
	@curl -sSf $(OLLAMA_HOST)/api/version && echo "" || (echo "Falha ao contatar $(OLLAMA_HOST)"; exit 1)

.PHONY: fmt
fmt: ## Formata o código com black
	@$(VENV_PIP) show black >/dev/null 2>&1 || $(VENV_PIP) install black
	@$(VENV_DIR)/bin/black app.py rag

.PHONY: lint
lint: ## Lint com ruff (instala se precisar)
	@$(VENV_PIP) show ruff >/dev/null 2>&1 || $(VENV_PIP) install ruff
	@$(VENV_DIR)/bin/ruff check app.py rag

.PHONY: freeze
freeze: ## Gera requirements-freeze.txt com versões exatas instaladas
	@$(VENV_PIP) freeze > requirements-freeze.txt
	@echo "Gerado requirements-freeze.txt"

.PHONY: clean
clean: ## Remove caches/artefatos
	@find . -type d -name "__pycache__" -exec rm -rf {} +
	@find . -type d -name ".pytest_cache" -exec rm -rf {} +
	@rm -f .coverage
	@echo "Limpeza concluída."

.PHONY: reset
reset: clean ## Remove venv (cautela!)
	@rm -rf $(VENV_DIR)
	@echo "Ambiente virtual removido."

# =========================
# Atalhos convenientes
# =========================
.PHONY: setup
setup: check venv install models ## Faz tudo: checagens, venv, deps e modelos

##@
## Atualização de dependências extras (Torch varia por plataforma)
.PHONY: update-intel
update-intel: ## Atualiza Torch (CPU) + requirements (Linux/Windows/Intel Mac)
	$(VENV_PIP) install --upgrade torch --index-url https://download.pytorch.org/whl/cpu
	$(VENV_PIP) install --upgrade -r $(REQS_FILE)

.PHONY: update-silicon
update-silicon: ## Atualiza Torch (macOS Apple Silicon) + requirements
	$(VENV_PIP) install --upgrade torch torchvision torchaudio
	$(VENV_PIP) install --upgrade -r $(REQS_FILE)

.PHONY: dev
dev: fmt lint run ## Formata, linta e roda a app
