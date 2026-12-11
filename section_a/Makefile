.PHONY: install data test smoke-mcp smoke-llm

install:
	pip install -r requirements.txt

data:
	python scripts/generate_data.py

test:
	python -m pytest tests/ -q

smoke-mcp:
	python scripts/smoke_test.py mcp

smoke-llm:
	python scripts/smoke_test.py llm
