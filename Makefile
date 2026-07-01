.PHONY: dev ci lint test eval demo weights clean

PY ?= /opt/homebrew/bin/python3.12
VENV = .venv
BIN = $(VENV)/bin

dev:
	$(PY) -m venv $(VENV)
	$(BIN)/pip install -q -e ".[dev]"

lint:
	$(BIN)/ruff check src tests

test:
	$(BIN)/pytest

eval:
	$(BIN)/rerank eval

demo:
	$(BIN)/rerank demo

weights:
	$(BIN)/rerank weights

ci: lint test eval

clean:
	rm -rf $(VENV) .pytest_cache .ruff_cache **/__pycache__
