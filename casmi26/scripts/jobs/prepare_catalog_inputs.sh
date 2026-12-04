set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 POLARS_MAX_THREADS=4
root=/root/autodl-tmp/casmi26
"$root/venv/bin/python" "$root/control_repo/casmi26/scripts/prepare_stage3_catalog.py" --acquisition "$root/acquisition_manifest.json" --plan "$root/control_repo/casmi26/configs/stage3_acquisition.json" --output "$root/catalog_inputs" --clean-meta "$root/processed/clean_train_meta.parquet" --stage1-manifest "$root/runtime/stage1_expected_manifest.json"
