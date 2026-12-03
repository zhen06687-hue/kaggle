# CASMI26 Stage 1

Status: **STAGE1_COMPLETED on full official data**. Molecular normalization, clean metadata, ppm audit, full-file EDA and the five-fold three-class proxy split are complete; Stage 2 has not started. See [STATUS.md](STATUS.md) before treating any report as a real-data result.

## Setup and execution

From the repository root, create a Python 3.11+ virtual environment and install the exact lock:

```bash
python -m venv .venv
.venv/bin/python -m pip install -r casmi26/requirements_lock.txt
cd casmi26
../.venv/bin/python -m pytest -q
cd ..
```

`rdkit==2026.3.3` is the package-version spelling of the required runtime `2026.03.3`. The metric asserts that runtime version. Kaggle CLI also needs `six`, included in the lock.

On AutoDL, use `/root/autodl-tmp/casmi26` as persistent storage. First download and run a 1,000-row official smoke; then process the complete data:

```bash
.venv/bin/python casmi26/scripts/run_stage1.py \
  --storage-root /root/autodl-tmp/casmi26 --download --smoke-test --workers 16
.venv/bin/python casmi26/scripts/run_stage1.py \
  --storage-root /root/autodl-tmp/casmi26 --workers 16 --sync-git
```

Use an authenticated Kaggle CLI account that has joined this competition. Existing default credentials and an explicit `KAGGLE_CONFIG_DIR` are preserved. Store credentials outside Git; do not put tokens in command arguments or reports. On the current CPU Cloud computer, use `--storage-root /workspace/casmi26-artifacts`; this is a local working location, not an AutoDL persistent mount.

An identified AutoDL GPU host automatically enables Git archival and shutdown in `finally`, including after errors. Full GPU-host execution first runs the 1,000-row smoke internally. Git network operations have bounded timeouts and disable interactive password prompts. Ordinary Cloud machines are never shut down by this code. The real AutoDL instance, platform stopped state and residual disk charges still require verification when that environment is actually used.

## Reproduce the synthetic integration check

These commands do **not** generate competition results:

```bash
.venv/bin/python casmi26/scripts/make_integration_fixture.py /workspace/casmi26-integration-fixture
.venv/bin/python casmi26/scripts/run_stage1.py \
  --raw-dir /workspace/casmi26-integration-fixture \
  --storage-root /workspace/casmi26-integration-artifacts \
  --smoke-test --synthetic-fixture --workers 4 --run-id stage1-integration
```

The generated fixture contains exactly 1,000 spectra for 80 artificial structures. Integration output is isolated under `reports/stage1-integration-smoke/`; it must not populate real model scores in `experiments/leaderboard_log.csv`.

## Interfaces

```python
from src.chemistry.mol_utils import normalize_unique_molecules
from src.chemistry.adducts import precursor_mz_to_neutral_mass, neutral_mass_to_precursor_mz
from src.data.parquet import write_clean_train_meta
from src.data.spectra import clean_spectrum
from src.evaluation.cv import CVConfig, build_cv_splits, filter_candidate_structures
from src.evaluation.metrics import compute_mrr_at_25, deduplicate_candidates
```

Run with `casmi26/` on `sys.path`, as the scripts do. Mapping functions accept paths and return a Polars DataFrame; preprocessing returns an artifact/schema/count summary. The evaluator accepts Polars, PyArrow, pandas or records and returns overall/per-class/per-molecule MRR and recalls. Deduplicate **before constructing predictions**, never silently during scoring.

Full data outputs:

| Artifact | Schema / purpose |
| --- | --- |
| `processed/unique_molecules.parquet` | SMILES, canonical key, neutral exact mass, charge, canonicalization and enumeration status |
| `processed/clean_train_meta.parquet` | Original non-peak metadata plus stable row ID, canonical key/mass, exact-spectrum hash, cleaning eligibility and reasons |
| `cv_splits/fold_0` through `fold_4` | Supervised train row IDs, independent reference row IDs, candidate structures, forbidden Class 3 keys, opaque query IDs and separate ground truth |
| `reports/<run_id>/` | Input schemas, EDA tables/JSON/Markdown, canonicalization changes, ppm metadata residuals |
| `experiments/cv_protocol_summary.json` | Real-data protocol status, fold counts and leakage assertions, no raw validation labels |
| `artifacts_manifest.json` | File paths, byte counts and SHA-256; binary payloads stay outside ordinary Git |

See [metric compatibility](docs/metric_compatibility.md) and [CV protocol](docs/cv_protocol.md). The input specification [stage1_request.md](docs/stage1_request.md) is archived as the user's requested plan; its claimed credentials, fixed row count, 1.82% mismatch and "12 plus 8" training columns were not accepted as measured facts. The actual schema determines ingestion. Local Classes 2/3 are controlled holdouts, not proof of actual PubChem membership/novelty.

No proprietary NIST libraries or NIST-derived weights are used. Stage 1 uses only official competition inputs when authenticated and explicitly synthetic unit/integration fixtures.

Stage 2 的当前工作见 [Stage 2 执行状态](STAGE2_STATUS.md)；原 Stage 1 的完整数据与CV产物保持不变。
