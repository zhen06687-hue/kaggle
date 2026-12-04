set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=4
root=/root/autodl-tmp/casmi26
cd "$root/control_repo/casmi26"
time "$root/venv/bin/python" -m src.retrieval.candidate_db --sources "$root/catalog_inputs/reviewed_sources.json" --output "$root/stage3/core_catalog_benchmark_1000" --max-records 1000 --workers 16 --batch-size 64
