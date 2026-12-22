UV ?= uv
PYTHON ?= python

.PHONY: run test install

install:
	$(UV) sync

run:
	$(UV) run $(PYTHON) -m docsearch_lite

test:
	$(UV) run $(PYTHON) -m pytest -q
