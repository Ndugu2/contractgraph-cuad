ifeq ($(OS),Windows_NT)
PYTHON ?= .venv/Scripts/python.exe
else
PYTHON ?= .venv/bin/python
endif

.PHONY: eval smoke test preflight

preflight:
	$(PYTHON) -m contractgraph.cli preflight

eval:
	$(PYTHON) -m contractgraph.cli eval

smoke:
	$(PYTHON) -m contractgraph.cli eval --limit-questions 3 --output results/smoke.json

test:
	$(PYTHON) -m pytest
