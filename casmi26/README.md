# CASMI26 molecule identification

Stage 1 completed on full official data. Stage 2's real five-fold ablation and 400-molecule local offline replay are complete; the full literal-identity catalog/isolation audit also passed. Kaggle CPU/Internet-off execution passed in 44.54 minutes; competition submission 59318980 completed with public LB 0.167. Stage3 five-fold evaluation, independent full-catalogue indexes and the real AutoDL GPU400 replay are complete; current Kaggle validation/submission facts are recorded in STATUS.md. See [STATUS.md](STATUS.md), [Stage 2 status](STAGE2_STATUS.md) and the [full ablation report](reports/stage2-20261204-full/ablation_report.md) for measured results and their limits.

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

Every future AutoDL shutdown requires separate, fresh user approval. The current Stage3 controller defaults to `--shutdown-policy require-approval`: it archives results after success, failure or interruption and records `shutdown_pending_approval` without powering off. The legacy standalone Stage1 command shown above retains its historical automatic-finalization behavior and must not be invoked under this task’s current policy; reuse the completed Stage1 artifacts through the current controller. Git operations use bounded timeouts and disable interactive prompts. A dispatched guest shutdown and connection loss do not independently prove provider power or billing state.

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
from src.chemistry.official_identity import canonicalize_smiles_to_ik14
```

Run with `casmi26/` on `sys.path`, as the scripts do. Mapping functions accept paths and return a Polars DataFrame; preprocessing returns an artifact/schema/count summary. The evaluator accepts Polars, PyArrow, pandas or records and returns overall/per-class/per-molecule MRR and recalls. Deduplicate **before constructing predictions**, never silently during scoring.

For official scoring identity, call `official_identity.canonicalize_smiles_to_ik14` on the exact final SMILES. The frozen Stage 1 `normalize_smiles` / `smiles_to_tautomer_inchikey14` path is an auxiliary feature namespace using `Enumerate` + `PickCanonical`; it has rare real differences from direct official `Canonicalize`. Do not use its cached key to validate a submitted string. See [metric compatibility](docs/metric_compatibility.md) and the full catalog audit linked from Stage 2 status.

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

## Stage 2 reproduction

Install `casmi26/requirements_stage2_lock.txt` in the local environment. First build the reference index with `src.retrieval.index.prepare_library(raw_train, clean_meta, output_dir)`; the existing run's index is at `/workspace/casmi26-artifacts/stage2/index`. Run the required 30-molecule smoke before evaluating all 1,250 frozen proxy validation molecules. Limit heavy workers to two on this 16 GiB host; completed per-molecule caches are reused.

```bash
.venv/bin/python casmi26/scripts/run_stage2.py --smoke-test --run-id my-stage2-smoke
.venv/bin/python casmi26/scripts/run_stage2.py --run-id my-stage2-full --trials 24
.venv/bin/python casmi26/scripts/prepare_kaggle_dataset.py \
  --index-dir /workspace/casmi26-artifacts/stage2/index \
  --output-dir /workspace/casmi26-artifacts/stage2/my-runtime \
  --config casmi26/configs/stage2.json --download-wheels --python-version 3.13 \
  --upload-dir /workspace/casmi26-artifacts/stage2/my-upload --link-assets
```

The currently observed Kaggle interpreter is Python 3.13; the wheel target must match the actual platform. Asset creation and kernel push remain explicit Kaggle CLI/API operations, using a **private** dataset and notebook. Add dataset metadata before upload; [kernel-metadata.json](notebooks/kernel-metadata.json) configures the competition source, private assets, CPU and Internet off. The notebook reads the current attached test dynamically and creates `/kaggle/working/submission.csv`; no precomputed test predictions are bundled. See [method and isolation policy](docs/stage2_protocol.md).

大文件留在本地数据目录或AutoDL持久卷，Git仅保存源码、配置、汇总统计与哈希清单。原始数据、逐分子预测、CV真值、索引和wheels均不进入Git。
