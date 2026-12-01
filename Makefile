# Run from WSL2/Linux/macOS (Stage 1). Python 3.11.
PY      ?= python
COMPOSE ?= docker compose
PSQL    = $(COMPOSE) exec -T postgres psql -v ON_ERROR_STOP=1 -U assistant -d assistant
# Newest catalog export, used by record-fixtures, seed-bookings and the data pipelines.
CATALOG ?= $(lastword $(sort $(wildcard data/raw/catalog_*.json)))
SEED    ?= $(lastword $(sort $(wildcard data/raw/seed_*.json)))
RECORDED = data/fixtures/recorded
DIALOGS ?= 2000
TOKENIZER ?= Qwen/Qwen2.5-1.5B-Instruct

.PHONY: install install-ml lint format test check up up-app up-webee down db-migrate db-sample \
        db-queries purge-logs export-catalog seed-bookings record-fixtures policies-check \
        policies-render index-policies size-charts nlu-data dialogs data eval eval-quick retrieval-eval \
        openapi image chat kaggle-dry-run smoke-cpu

install:
	$(PY) -m pip install -r requirements/base.txt
	pre-commit install

install-ml:  # tokenizers/onnxruntime for Stage 3 token counts and Stage 6 eval (CPU)
	$(PY) -m pip install -r requirements/dev-ml.txt

lint:
	ruff format --check .
	ruff check .

format:
	ruff format .
	ruff check --fix .

test:
	$(PY) -m pytest

check: lint test
	$(PY) scripts/export_openapi.py --check

# ---- chatbot stack (Stage 2, 10) -----------------------------------------------
up:
	$(COMPOSE) up -d --wait

image:
	docker build -f docker/Dockerfile -t rental-assistant:local .

up-app: image  # gateway on fixtures, no website needed
	$(COMPOSE) --profile app up -d --no-build

up-webee: image  # gateway talking to the local Webee stack (start it first)
	$(COMPOSE) -f docker-compose.yml -f docker-compose.webee.yml --profile app up -d --no-build

down:
	$(COMPOSE) --profile app down

db-migrate:
	for f in sql/migrations/*.sql; do $(PSQL) < $$f || exit 1; done

db-sample:
	$(PSQL) < sql/dev_sample_data.sql

db-queries:
	$(PSQL) < sql/queries.sql

purge-logs:  # T6: chat_logs older than 12 months (run daily)
	$(PY) -m services.orchestrator.chatlog

# ---- website data (needs the Webee stack running locally) ---------------------
export-catalog:
	$(PY) -m pipelines.export_catalog --fixtures-dir $(RECORDED)

seed-bookings:  # writes bookings on the LOCAL stack only
	@test -n "$(CATALOG)" || (echo "run make export-catalog first" && exit 1)
	$(PY) -m pipelines.seed_bookings --catalog $(CATALOG) --yes

record-fixtures:
	@test -n "$(CATALOG)" || (echo "run make export-catalog first" && exit 1)
	$(PY) -m pipelines.record_fixtures --catalog $(CATALOG) --fixtures-dir $(RECORDED) \
		$(if $(SEED),--seed-file $(SEED),)

# ---- policy documents and retrieval (Stage 2, 6) -------------------------------
policies-check:
	$(PY) -m pipelines.policy_docs check

policies-render:
	$(PY) -m pipelines.policy_docs render

index-policies:  # render + embed + pgvector (DATABASE_URL, RETRIEVAL_MODEL)
	$(PY) -m services.retrieval.index

retrieval-eval:
	$(PY) -m eval.retrieval_eval --fixtures $(RECORDED) --models e5-small-int8 e5-small e5-base bge-m3

# ---- size charts (T3): supplier charts of the demo catalog, kept out of git ----
WEBEE_PAGES ?= ../webee_rentor/data_scrape/raw/product
size-charts:
	@test -n "$(CATALOG)" || (echo "run make export-catalog first" && exit 1)
	$(PY) -m pipelines.size_charts --pages $(WEBEE_PAGES) --catalog $(CATALOG)

# ---- datasets (Stage 3) ----------------------------------------------------------
nlu-data:
	@test -n "$(CATALOG)" || (echo "run make export-catalog first" && exit 1)
	$(PY) -m pipelines.nlu.build all --catalog $(CATALOG)

dialogs:  # needs the Webee stack (CATALOG_PROVIDER=go_api) and requirements/dev-ml.txt
	@test -n "$(CATALOG)" || (echo "run make export-catalog first" && exit 1)
	$(PY) -m pipelines.dialog.build --catalog $(CATALOG) --n $(DIALOGS) --tokenizer $(TOKENIZER)

data: nlu-data dialogs

# ---- evaluation and contract (Stage 9, 10) --------------------------------------
eval:
	$(PY) -m eval.run_eval

eval-quick:
	$(PY) -m eval.run_eval --quick

openapi:
	$(PY) scripts/export_openapi.py

chat:
	$(PY) -m services.orchestrator.cli --trace

# ---- training pipeline, CPU debug before Kaggle ------------------------------------
kaggle-dry-run:
	HF_TOKEN=$${HF_TOKEN:-hf_dry_run} $(PY) scripts/kaggle_setup.py --job smoke --skip-install \
		--skip-internet-check --allow-cpu --no-verify-hub --budget-hours 1

smoke-cpu:
	$(PY) -m training.smoke.train --steps 20 --save-every 10
