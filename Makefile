PY ?= python3.12
VENV := .venv
BIN := $(VENV)/bin

.PHONY: install test eval run-api run-web docker up down clean

install: ## Python venv + backend deps + frontend deps
	$(PY) -m venv $(VENV)
	$(BIN)/pip install -q -r backend/requirements-dev.txt
	cd frontend && npm ci

test: ## Backend unit/integration tests, then frontend lint + typecheck
	cd backend && ../$(BIN)/python -m pytest
	cd frontend && npm run lint && npm run typecheck

eval: ## Golden-set eval gate (exits 1 below thresholds)
	cd backend && ../$(BIN)/python -m evals.run

run-api: ## FastAPI on :8000 (docs at /docs)
	cd backend && ../$(BIN)/uvicorn app.api:app --reload --port 8000

run-web: ## Next.js on :3000, proxying /api to :8000
	cd frontend && npm run dev

docker: ## Build both images
	docker compose build

up: ## Run the whole stack in Docker
	docker compose up --build

down:
	docker compose down

clean:
	rm -rf $(VENV) frontend/node_modules frontend/.next backend/runs/*.jsonl backend/.pytest_cache
