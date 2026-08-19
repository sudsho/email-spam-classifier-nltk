.PHONY: smoke test train clean

# Fully offline end to end check: train, print metrics, exercise predict paths.
smoke:
	python -m scripts.smoke

test:
	python -m pytest -q

train:
	python -m src.train --config configs/default.yaml

clean:
	rm -rf models __pycache__ src/__pycache__ scripts/__pycache__ tests/__pycache__ .pytest_cache
