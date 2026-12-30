.PHONY: help install dev api worker migrate migrate-create migrate-down docker-up docker-up-full docker-down docker-build docker-logs docker-restart clean test-upload test benchmark benchmark-claude

# Default target
help:
	@echo "License Plate Recognition - Available Commands"
	@echo ""
	@echo "Development:"
	@echo "  make install        - Install Python dependencies"
	@echo "  make dev            - Start API server and worker (requires Redis & PostgreSQL)"
	@echo "  make api            - Start FastAPI server only"
	@echo "  make worker         - Start Celery worker only"
	@echo ""
	@echo "Database:"
	@echo "  make migrate        - Run database migrations"
	@echo "  make migrate-create - Create new migration (use MSG='description')"
	@echo "  make migrate-down   - Rollback one migration"
	@echo ""
	@echo "Docker:"
	@echo "  make docker-up      - Start PostgreSQL and Redis"
	@echo "  make docker-up-full - Start everything (migrations, API, worker, web)"
	@echo "  make docker-down    - Stop all Docker services"
	@echo "  make docker-build   - Rebuild Docker images"
	@echo "  make docker-logs    - View Docker logs"
	@echo ""
	@echo "Utilities:"
	@echo "  make clean          - Remove cache and temporary files"
	@echo "  make test-upload    - Test image upload with sample image"
	@echo "  make test           - Run the unit tests"
	@echo "  make benchmark      - Check recognition against testdata/expected.json"
	@echo "  make benchmark-claude - Same, with the paid Claude fallback"

# Install dependencies
install:
	uv sync

# Start API server (development)
api:
	uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Start Celery worker
# macOS aborts forked processes that load the OCR libraries, so run without forking there
ifeq ($(shell uname -s),Darwin)
WORKER_FLAGS ?= --pool=solo
endif

worker:
	uv run celery -A app.worker.celery_app worker --loglevel=info $(WORKER_FLAGS)

# Start both API and worker (requires running in separate terminals or use docker)
dev:
	@echo "Starting API server and worker..."
	@echo "Run 'make api' in one terminal and 'make worker' in another"
	@echo "Or use 'make docker-up-full' to start everything with Docker"

# Database migrations
migrate:
	uv run alembic upgrade head

migrate-create:
	@if [ -z "$(MSG)" ]; then \
		echo "Usage: make migrate-create MSG='migration description'"; \
		exit 1; \
	fi
	uv run alembic revision --autogenerate -m "$(MSG)"

migrate-down:
	uv run alembic downgrade -1

# Docker commands
docker-up:
	docker compose up -d

docker-up-full:
	docker compose --profile full up -d --build

docker-down:
	docker compose --profile full down

docker-build:
	docker compose --profile full build

docker-logs:
	docker compose --profile full logs -f

docker-restart:
	docker compose --profile full restart

# Clean up
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type f -name "*.pyo" -delete 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true

# Test upload with sample image
test-upload:
	@if [ -f "testdata/plate1.jpg" ]; then \
		curl -X POST http://localhost:8000/api/v1/recognition -F "file=@testdata/plate1.jpg"; \
	else \
		echo "Sample image not found. Provide an image path:"; \
		echo "  curl -X POST http://localhost:8000/api/v1/recognition -F 'file=@your_image.jpg'"; \
	fi

# Unit tests (no models needed)
test:
	uv run pytest

# Real models on testdata/. Fails if a wrong plate would be COMPLETED
benchmark:
	uv run python -m scripts.benchmark

# Same, sending difficult plates to the Anthropic API. Each run costs money
benchmark-claude:
	uv run python -m scripts.benchmark --claude
