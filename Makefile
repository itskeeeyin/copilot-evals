# One-command helpers for the tool-use Inspect harness and converter.

.PHONY: inspect-tool-use inspect-tool-use-docker convert-trace test test-inspect

PYTHON ?= python3
SUITE ?= tool_use_suite.jsonl
TRACE ?=
OUT_DIR ?= fixtures

# Offline Inspect AI run. No API key. Expects inspect-ai installed
# (pip install -r requirements-inspect.txt or pip install -e ".[inspect]").
inspect-tool-use:
	$(PYTHON) tool_use_inspect.py --suite $(SUITE)

# Same offline run inside the committed Dockerfile.
inspect-tool-use-docker:
	docker build -t copilot-evals-inspect .
	docker run --rm copilot-evals-inspect

# Convert a failed trace JSON into a regression fixture + taxonomy snippet.
# Usage: make convert-trace TRACE=path/to/failed.json
convert-trace:
	@if [ -z "$(TRACE)" ]; then echo "Set TRACE=path/to/failed.json"; exit 2; fi
	$(PYTHON) trace_to_fixture.py $(TRACE) --out-dir $(OUT_DIR)

test:
	$(PYTHON) -m pytest -q

test-inspect:
	$(PYTHON) -m pytest -q tests/test_inspect_tool_use.py tests/test_trace_to_fixture.py
