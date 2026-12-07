.PHONY: dev lint test train

dev:
	uv sync --group dev --extra docs

lint:
	uv run ruff check .

test:
	uv run python -m unittest discover -s tests -v

train:
	./train.sh
