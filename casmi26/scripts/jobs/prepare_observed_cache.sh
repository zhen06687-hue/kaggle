set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 POLARS_MAX_THREADS=4
root=/root/autodl-tmp/casmi26
export PYTHONPATH="$root/control_repo/casmi26"
"$root/venv/bin/python" - <<'PY'
import json,time
from src.pipeline.stage3 import build_observed_cache
r=build_observed_cache('/root/autodl-tmp/casmi26/raw/train.parquet','/root/autodl-tmp/casmi26/stage3/observed_cache')
print(json.dumps({'observed_cache_rows':r['rows'],'peaks':r['peaks'],'empty_spectra':r['empty_spectra']}))
PY
