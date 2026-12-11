.PHONY: install data test test-mcp eval smoke-mcp smoke-llm

install:
	pip install -r requirements.txt

data:
	python scripts/generate_data.py

test:
	python -m pytest tests/ -q

test-mcp:
	python -m pytest tests/test_mcp_integration.py tests/test_retrieval.py -q

smoke-mcp:
	python scripts/smoke_test.py mcp

smoke-llm:
	python scripts/smoke_test.py llm

eval:
	python -m eval.evaluate
