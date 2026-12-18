all: prepare retrieval ranker evaluate

prepare:
	uv run python scripts/prepare.py

retrieval:
	uv run python scripts/train_retrieval.py

ranker:
	uv run python scripts/train_ranker.py

evaluate:
	uv run python scripts/evaluate.py

app:
	uv run streamlit run app/streamlit_app.py

test:
	uv run pytest -q
	uv run ruff check .

.PHONY: all prepare retrieval ranker evaluate app test
