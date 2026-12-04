set -euo pipefail
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export POLARS_MAX_THREADS=4
root=/root/autodl-tmp/casmi26
export PIP_CACHE_DIR=/root/autodl-tmp/.cache/pip
export HF_HOME=/root/autodl-tmp/.cache/huggingface
export TMPDIR=/root/autodl-tmp/.cache/tmp
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$HF_HOME"
python -m venv --system-site-packages "$root/venv"
"$root/venv/bin/pip" install -i https://pypi.tuna.tsinghua.edu.cn/simple -r "$root/control_repo/casmi26/requirements_stage2_lock.txt" || "$root/venv/bin/pip" install -r "$root/control_repo/casmi26/requirements_stage2_lock.txt"
"$root/venv/bin/python" - <<'PY'
import torch,json,rdkit,polars,pyarrow
print(json.dumps({'torch':torch.__version__,'cuda_available':torch.cuda.is_available(),'cuda_runtime':torch.version.cuda,'bf16_supported':torch.cuda.is_bf16_supported(),'rdkit':rdkit.__version__,'polars':polars.__version__,'pyarrow':pyarrow.__version__}))
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
x=torch.ones(8,8,device='cuda',dtype=torch.bfloat16);assert (x@x).isfinite().all()
PY
cp "$root/control_repo/casmi26/artifacts_manifest.json" "$root/runtime/stage1_expected_manifest.json"
"$root/venv/bin/python" "$root/control_repo/casmi26/scripts/run_stage1.py" --storage-root "$root" --raw-dir "$root/raw" --workers 16 --run-id stage3-gpu-stage1-rebuild-20261204 --control-plane-managed
"$root/venv/bin/python" - <<'PY'
import json,runpy
from pathlib import Path
root=Path('/root/autodl-tmp/casmi26')
module=runpy.run_path(str(root/'control_repo/casmi26/src/data/stage3_ready.py'))
r=module['verify_stage1_artifacts'](root/'runtime/stage1_expected_manifest.json',root)
(root/'runtime/stage1_rebuild_verification.json').write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps({'stage1_verified_files':r['verified_files'],'stage1_missing':len(r['missing']),'stage1_mismatches':len(r['mismatches']),'stage1_ready':r['ready']}))
assert r['ready'], 'Rebuilt Stage1 differs from pinned artifacts; inspect before training'
PY
