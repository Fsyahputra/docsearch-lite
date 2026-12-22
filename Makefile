# DocSearch Lite — developer entry points.
#
#   make run     start the service (http://127.0.0.1:8000)
#   make test    run the test suite
#   make up      run everything in Docker: docker compose up --build
#
# The brief only requires one command for the service and one for the tests;
# both are documented in README.md and mirrored here.

PYTHON ?= python
UV ?= uv

.DEFAULT_GOAL := help
.PHONY: help install run test check docker-build up down logs docker-test docker-llm evidence

help:
	@printf '%s\n' \
		'DocSearch Lite' \
		'' \
		'  make install      uv sync (create .venv and install dependencies)' \
		'  make run          start the service on http://127.0.0.1:8000' \
		'  make test         run the test suite' \
		'  make check        compile and test' \
		'  make up           docker compose up --build (offline core)' \
		'  make down         docker compose down' \
		'  make logs         docker compose logs -f app' \
		'  make docker-test  run the test suite inside the Docker image' \
		'  make docker-llm   docker compose with local Ollama (/ask enabled)' \
		'  make evidence     capture a reproducible endpoint transcript'

install:
	$(UV) sync

run:
	$(UV) run $(PYTHON) -m docsearch_lite

test:
	$(UV) run $(PYTHON) -m pytest -q

check:
	$(UV) run $(PYTHON) -m compileall -q docsearch_lite
	$(UV) run $(PYTHON) -m pytest -q

docker-build:
	docker compose build

up:
	docker compose up --build

down:
	docker compose down

logs:
	docker compose logs -f app

docker-test:
	docker compose --profile test run --rm test

docker-llm:
	docker compose -f docker-compose.yml -f docker-compose.llm.yml up --build

evidence:
	bash scripts/evidence.sh
