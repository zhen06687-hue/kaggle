set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=4
root=/root/autodl-tmp/casmi26
"$root/venv/bin/python" "$root/control_repo/casmi26/scripts/prepare_stage3_identity_cache.py" --metadata "$root/processed/clean_train_meta.parquet" --output "$root/identity_cache" --workers 16
