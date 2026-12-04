set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 POLARS_MAX_THREADS=4
root=/root/autodl-tmp/casmi26
"$root/venv/bin/python" "$root/control_repo/casmi26/scripts/train_stage3.py" --raw-train "$root/raw/train.parquet" --metadata "$root/processed/clean_train_meta.parquet" --cv-root "$root/cv_splits" --output "$root/stage3/smoke/fold_0" --cache "$root/stage3/observed_cache" --identity-cache "$root/identity_cache" --fold 0 --smoke-test --smoke-seconds 120 --batch-size 16 --d-model 512 --spectrum-layers 6
