.PHONY: install test lint figures demo clean

install:
	python -m pip install -e ".[dev]"

test:
	python -m pytest -q

lint:
	ruff check nbrank tests scripts

figures:
	python scripts/make_figures.py

demo:
	python -m nbrank.cli simulate -o data
	python -m nbrank.cli rank --pre data/counts_pre.csv --post data/counts_post.csv \
		--truth data/truth.csv -o ranked.csv --top 50

clean:
	rm -rf data ranked.csv results.json .pytest_cache **/__pycache__
