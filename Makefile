PYTHON ?= uv run python

.PHONY: eval smoke test preflight

preflight:
	$(PYTHON) -m contractgraph.cli preflight

eval:
	$(PYTHON) -m contractgraph.cli eval

smoke:
	$(PYTHON) -m contractgraph.cli eval --limit-questions 3 --output results/smoke.json

test:
	$(PYTHON) -m pytest
