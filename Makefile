# MedGemma 2 Local Apple Silicon Lifecycle & Developer Makefile
# Enforces single-model-owner safety, HF_HUB_DISABLE_XET=1, and NO_PROXY loopback bypass.

SHELL := /bin/zsh
.DEFAULT_GOAL := help

RUN_DIR := .run
PID_FILE := $(RUN_DIR)/medgemma.pid
META_FILE := $(RUN_DIR)/medgemma.env
LOG_FILE := $(RUN_DIR)/medgemma.log

E4B_PORT ?= 9379
B26_PORT ?= 8091
E4B_MODEL ?= medgemma-2-e4b-it
B26_MODEL ?= medgemma-2-26B-A4B-it-Q4_K_M.gguf
PROMPT ?= Review the synthetic FHIR bundle, look up the metformin CKD guideline (cite [Source: <source_id>]), and flag any renal dosing safety items for clinician review.

.PHONY: help preflight pull-e4b pull-26b start-e4b start-26b status stop smoke workflows genkit-demo genkit-ui bench-e4b bench-26b test lint

help: ## Show available targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

preflight: ## Probe host RAM, HF gated access, and get runtime recommendation
	uv run python scripts/preflight.py --recommend --modality multimodal --need-tools

pull-e4b: ## Download & import MedGemma 2 E4B (.litertlm, ~4.7 GB)
	HF_HUB_DISABLE_XET=1 uv run python -c "import subprocess; from huggingface_hub import hf_hub_download; p = hf_hub_download('litert-community/medgemma-2-e4b-it-litert-lm', 'medgemma-2-e4b-it.litertlm'); subprocess.run(['litert-lm', 'import', p, '$(E4B_MODEL)'], check=True)"

pull-26b: ## Download MedGemma 2 26B-A4B MoE GGUF Q4_K_M (~16.3 GiB)
	HF_HUB_DISABLE_XET=1 uv run python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('ggml-org/medgemma-2-26B-A4B-it-GGUF', '$(B26_MODEL)'))"

start-e4b: ## Start local MedGemma 2 E4B server via litert-lm serve (:9379)
	@mkdir -p $(RUN_DIR)
	@if [ -f $(PID_FILE) ] && kill -0 $$(cat $(PID_FILE)) 2>/dev/null; then \
		echo "A managed MedGemma server is already running (PID $$(cat $(PID_FILE))). Run 'make stop' first."; \
		exit 1; \
	fi
	@echo "Starting litert-lm serve on 127.0.0.1:$(E4B_PORT)..."
	@nohup litert-lm serve --host 127.0.0.1 --port $(E4B_PORT) > $(LOG_FILE) 2>&1 < /dev/null & \
		echo $$! > $(PID_FILE)
	@printf "MEDGEMMA_BASE_URL=http://127.0.0.1:$(E4B_PORT)/v1\nMEDGEMMA_MODEL=$(E4B_MODEL)\nMEDGEMMA_RUNTIME=litert-lm\n" > $(META_FILE)
	@for i in {1..30}; do \
		if NO_PROXY=127.0.0.1,localhost curl -sf http://127.0.0.1:$(E4B_PORT)/v1/models >/dev/null 2>&1; then \
			echo "Ready: http://127.0.0.1:$(E4B_PORT)/v1 (PID $$(cat $(PID_FILE)), model=$(E4B_MODEL))"; \
			exit 0; \
		fi; \
		sleep 0.5; \
	done; \
	echo "Timed out waiting for litert-lm serve; check $(LOG_FILE)"; exit 1

start-26b: ## Start local MedGemma 2 26B Q4_K_M via llama-server (:8091, --jinja)
	@mkdir -p $(RUN_DIR)
	@if [ -f $(PID_FILE) ] && kill -0 $$(cat $(PID_FILE)) 2>/dev/null; then \
		echo "A managed MedGemma server is already running (PID $$(cat $(PID_FILE))). Run 'make stop' first."; \
		exit 1; \
	fi
	@GGUF_PATH=$$(HF_HUB_DISABLE_XET=1 uv run python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('ggml-org/medgemma-2-26B-A4B-it-GGUF', '$(B26_MODEL)'))"); \
	echo "Starting llama-server on 127.0.0.1:$(B26_PORT)..."; \
	nohup llama-server -m "$$GGUF_PATH" --host 127.0.0.1 --port $(B26_PORT) -ngl 99 -np 1 -c 8192 --jinja > $(LOG_FILE) 2>&1 < /dev/null & \
		echo $$! > $(PID_FILE)
	@printf "MEDGEMMA_BASE_URL=http://127.0.0.1:$(B26_PORT)/v1\nMEDGEMMA_MODEL=$(B26_MODEL)\nMEDGEMMA_RUNTIME=llama-server\n" > $(META_FILE)
	@for i in {1..90}; do \
		if NO_PROXY=127.0.0.1,localhost curl -sf http://127.0.0.1:$(B26_PORT)/health >/dev/null 2>&1; then \
			echo "Ready: http://127.0.0.1:$(B26_PORT)/v1 (PID $$(cat $(PID_FILE)), model=$(B26_MODEL))"; \
			exit 0; \
		fi; \
		sleep 1; \
	done; \
	echo "Timed out waiting for llama-server; check $(LOG_FILE)"; exit 1

status: ## Show active managed MedGemma server status and memory pressure
	@if [ -f $(PID_FILE) ] && kill -0 $$(cat $(PID_FILE)) 2>/dev/null; then \
		source $(META_FILE); \
		echo "Managed server: RUNNING (PID $$(cat $(PID_FILE)), runtime=$$MEDGEMMA_RUNTIME)"; \
		echo "Endpoint:       $$MEDGEMMA_BASE_URL (model=$$MEDGEMMA_MODEL)"; \
		NO_PROXY=127.0.0.1,localhost curl -sf "$$MEDGEMMA_BASE_URL/models" | head -c 240; echo ""; \
	else \
		echo "Managed server: STOPPED"; \
	fi
	@memory_pressure -Q | tail -n 1

stop: ## Cleanly stop only the repo-managed MedGemma server PID
	@if [ -f $(PID_FILE) ]; then \
		PID=$$(cat $(PID_FILE)); \
		if kill -0 "$$PID" 2>/dev/null; then \
			kill -TERM "$$PID" 2>/dev/null || true; \
			sleep 1; \
			kill -0 "$$PID" 2>/dev/null && kill -KILL "$$PID" 2>/dev/null || true; \
			echo "Stopped managed MedGemma server (PID $$PID)."; \
		else \
			echo "Stale PID file removed (PID $$PID was not running)."; \
		fi; \
		rm -f $(PID_FILE) $(META_FILE); \
	else \
		echo "No managed MedGemma server running."; \
	fi

smoke: ## Run first-light clinical text + tool-calling smoke test against active server
	@if [ -f $(META_FILE) ]; then source $(META_FILE); fi; \
	NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost uv run python scripts/smoke_e4b.py \
		--base-url "$${MEDGEMMA_BASE_URL:-http://127.0.0.1:$(E4B_PORT)/v1}" \
		--model "$${MEDGEMMA_MODEL:-$(E4B_MODEL)}"

workflows: ## Run all 3 SOC-2018 29-1000 HITL clinical workflows against active server
	@if [ -f $(META_FILE) ]; then source $(META_FILE); fi; \
	NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost uv run python scripts/run_workflows.py \
		--base-url "$${MEDGEMMA_BASE_URL:-http://127.0.0.1:$(B26_PORT)/v1}" \
		--model "$${MEDGEMMA_MODEL:-$(B26_MODEL)}"

genkit-demo: ## Run Genkit Go clinicalTriageFlow against active local MedGemma server (override with PROMPT="...")
	@if [ -f $(META_FILE) ]; then source $(META_FILE); fi; \
	cd examples/genkit-go && \
		MEDGEMMA_BASE_URL="$${MEDGEMMA_BASE_URL:-http://127.0.0.1:$(B26_PORT)/v1}" \
		MEDGEMMA_MODEL="$${MEDGEMMA_MODEL:-$(B26_MODEL)}" \
		go run . -run "$(PROMPT)"

genkit-ui: ## Launch Genkit Developer UI wired to the active local MedGemma server
	@if [ -f $(META_FILE) ]; then source $(META_FILE); fi; \
	echo "Launching Genkit Dev UI (endpoint=$${MEDGEMMA_BASE_URL:-http://127.0.0.1:$(B26_PORT)/v1}, model=$${MEDGEMMA_MODEL:-$(B26_MODEL)})..."; \
	cd examples/genkit-go && \
		MEDGEMMA_BASE_URL="$${MEDGEMMA_BASE_URL:-http://127.0.0.1:$(B26_PORT)/v1}" \
		MEDGEMMA_MODEL="$${MEDGEMMA_MODEL:-$(B26_MODEL)}" \
		npx genkit-cli start -- go run .

bench-e4b: ## Run frozen E4B text + 4-modality medical imaging benchmark suite
	HF_HUB_DISABLE_XET=1 NO_PROXY=127.0.0.1,localhost uv run python benchmarks/bench_e4b.py

bench-26b: ## Run frozen 26B MoE Apple Silicon feasibility suite (24 GB+ Macs)
	HF_HUB_DISABLE_XET=1 NO_PROXY=127.0.0.1,localhost uv run python benchmarks/feasibility_26b.py

test: ## Run unit test suite
	uv run pytest -v

lint: ## Run ruff linter across Python code
	uv run ruff check benchmarks/ scripts/ workflows/ tests/
