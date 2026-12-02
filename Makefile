# Every step is one target. `make experiment` reproduces every number in the docs.
# All steps use at most two threads (see config/params.yaml, n_jobs).

export OMP_NUM_THREADS ?= 2
export OPENBLAS_NUM_THREADS ?= 2
PY = uv run python -m aisvtc.cli
# Reason written to experiments/results/test_access_log.csv when the test sets are read.
NOTE ?= reproduction run

.PHONY: setup lint test demo download prepare dataset tune leakage ablation final figures report experiment

## setup: create the environment from the lockfile
setup:
	uv sync --frozen

## lint: ruff and mypy
lint:
	uv run ruff check .
	uv run mypy

## test: unit tests (no real data needed)
test:
	uv run pytest

## demo: the whole pipeline on small synthetic data (a few minutes, no download)
demo:
	$(PY) all --demo

## download: fetch the three DMA daily files (about 1.8 GB) and check their SHA-256
download:
	$(PY) download

## prepare: clean each day and build the segment feature tables (cached as Parquet)
prepare:
	$(PY) prepare

dataset:
	$(PY) dataset
tune:
	$(PY) tune
leakage:
	$(PY) leakage
ablation:
	$(PY) ablation

## final: fit, calibrate, and read the test sets (logged)
final:
	$(PY) final --note "$(NOTE)"

figures:
	$(PY) figures
report:
	$(PY) report

## experiment: everything from the raw files to the generated docs
experiment: download prepare dataset tune leakage ablation final figures report
