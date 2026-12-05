# Stage 3 private GPU Notebook execution and code submission

This is an execution plan, not evidence of an upload, GPU run or submission. Use it after the actual AutoDL five-fold evaluation, GPU 400-molecule rehearsal, asset return and shutdown sequence. The existing Stage 2 Notebook and its metadata remain separate.

The real competition slug, already verified by Stage 2 submission 59318980, is `enveda-CASMI26-molecule-id-mass-spectra`. The repository directory `competitions/enveda-casmi26` is an abbreviated local name.

## Reproducible operation helper

[scripts/finish_stage3_kaggle.py](../scripts/finish_stage3_kaggle.py) provides `plan`, `upload`, `push`, `status`, `verify` and `submit` commands. Every command without `--execute` returns an offline plan; it does not initialize the API, authenticate, read a credential file or create state. `plan` always stays offline. Run it with a separate environment containing the audited Kaggle API, after the actual AutoDL package/log return and shutdown prerequisites above are satisfied:

```sh
python scripts/finish_stage3_kaggle.py plan
python scripts/finish_stage3_kaggle.py upload --license-name ACTUAL_LICENSE_NAME --execute
python scripts/finish_stage3_kaggle.py status --execute
python scripts/finish_stage3_kaggle.py push --session-timeout-seconds ACTUAL_SECONDS --execute
python scripts/finish_stage3_kaggle.py status --execute
python scripts/finish_stage3_kaggle.py verify --execute
python scripts/finish_stage3_kaggle.py submit --execute
```

The helper derives the project source path from its repository location. `--work-dir`, `--assets-dir`, `--notebook`, `--dataset-ref` and `--kernel-ref` select the intended private operation paths and Stage 3 identities. Its defaults use the private deployment workspace; keep all state, upload capabilities, API configuration, nonces, logs, CSVs and large archives outside Git. Supply credentials through the existing private account configuration or process environment, never command arguments or Notebook cells. The public script contains no real account credential or execution state.

`upload` hard-links only the verified runtime ZIP and wrapper into its private staging folder; it does not rebuild or duplicate the multi-gigabyte archive. It never uploads the private 400-molecule validation CSV as a Dataset or uses cached visible predictions as inference inputs. `push` records the actual returned Notebook version with a mandatory server timeout and checks current GPU quota. `verify` requires that exact version's source/flags, actual CUDA 400-molecule report, all ten assertions, bundle identity and output hashes before publishing an immutable private verification receipt. `submit` consumes only that receipt's version and calls the code-competition endpoint; repeating it queries the saved submission instead of creating another submission. An ambiguous write interruption remains an explicit reconciliation condition, not assumed success or an automatic duplicate write.

Portable synthetic mock tests are in [tests/test_finish_stage3_kaggle.py](../tests/test_finish_stage3_kaggle.py). They do not authenticate or perform real Kaggle operations. Actual Dataset readiness, GPU execution, submission scoring and AutoDL power state still require their own live evidence.

## Private assets

Keep the 4,230,315-row mixed-source catalogue, weights and bundle private. Upload the prepared `casmi26-stage3-runtime.zip` and `stage3_runtime_archive.json`, without raw competition data, CV truths, credentials or cached test predictions. The wrapper binds the archive's size/SHA-256 and the bundle-manifest SHA-256. The Notebook supports both an intact ZIP and Kaggle's server-expanded layout; it verifies every bundle entry before inference.

For a normal Cloud-local upload, an authenticated owner process can call:

```python
response = api.dataset_create_new(
    upload_directory, public=False, quiet=True,
    convert_to_csv=False, dir_mode="skip",
)
assert not response.error
```

This path requires the complete local assets and `dataset-metadata.json`. Do not use it to pretend that a direct AutoDL upload has created a Cloud copy. Dataset metadata must describe the aggregate's actual source licenses and private competition scope; a generic metadata license does not relicense its contents.

For assets already accepted by Kaggle's signed blob upload endpoint, use their Cloud-retained tokens. The installed SDK's request objects use a zero-argument constructor followed by property assignment:

```python
from kagglesdk.datasets.types.dataset_api_service import (
    ApiCreateDatasetRequest, ApiDatasetNewFile,
)

request = ApiCreateDatasetRequest()
request.owner_slug = "zgs6666"
request.slug = "casmi26-stage3-private-gpu-assets"
request.title = "CASMI26 Stage3 Private GPU Assets"
request.license_name = actual_metadata_license_name
request.description = actual_private_provenance_description
request.is_private = True  # SDK default is False; this assignment is required.
request.files = []
for token in accepted_blob_tokens:
    item = ApiDatasetNewFile()
    item.token = token
    request.files.append(item)
with api.build_kaggle_client() as client:
    created = client.datasets.dataset_api_client.create_dataset(request)
assert not created.error
assert created.ref == "zgs6666/casmi26-stage3-private-gpu-assets"
```

Only publish this request after the actual upload receipts and source hashes have been checked. Retain signed URLs and tokens solely in private files; do not print or commit them. The direct-upload scripts create a blob, not a Dataset. A successful PUT is not by itself evidence that a Dataset has processed the files.

Poll `api.dataset_status(dataset_ref, format="json")` until the returned status is ready. Fetch `ApiGetDatasetRequest` through `client.datasets.dataset_api_client.get_dataset(...)` and require its actual `is_private is True`; save the actual `current_version_number`. Use `api.dataset_list_files(dataset_ref, page_size=100)` with pagination to verify the processed file layout and byte counts. If Kaggle expanded the ZIP, compare the processed entries with the bundle manifest rather than requiring the original ZIP name. The later GPU Notebook performs the full SHA verification.

## Dedicated GPU Notebook version

Create a new staging directory outside Git, containing only the current `stage3_offline_submission.ipynb` and a copy of [the Stage 3 metadata template](../notebooks/kernel-metadata.stage3.json.template) named `kernel-metadata.json`. Set `dataset_sources` to the verified private Dataset. Do not overwrite `notebooks/kernel-metadata.json`, which identifies Stage 2.

The template explicitly enables GPU, disables Internet and keeps the Notebook private. It does not pin Stage 2's CPU Docker image or request a retired GPU type. The Notebook requires Python 3.13 and a working system CUDA Torch runtime. It installs only missing non-Torch dependencies and exact RDKit 2026.03.3 from verified local wheels. It rejects a bundled Torch, NVIDIA or Triton wheel.

The owner process must use its existing private authentication setup. For this workspace that includes `KAGGLE_CONFIG_DIR=/workspace/private-autodl/kaggle-config`; never put credentials in the staging directory or Notebook.

Before starting GPU execution, refresh the actual quota:

```python
with api.build_kaggle_client() as client:
    quota = client.kernels.kernels_api_client.get_accelerator_quota_statistics()
gpu = quota.gpu_quota
available_seconds = (
    gpu.total_time_allowed - gpu.time_used - gpu.time_reserved
).total_seconds()
```

The prior observation of about 61 minutes is not a current guarantee. Budget for setup, bundle verification and inference, and account separately for the formal competition rerun. This quota endpoint does not establish whether hosted scoring is charged against the same quota; do not invent a requirement for twice the measured run time. AutoDL's 96 GB GPU timing is not an upper bound for a smaller Kaggle GPU. Record the API refresh timestamp exactly as returned rather than assuming a timezone. If the quota cannot cover the actual visible run, wait for a verified refresh instead of silently switching to CPU or shortening the test.

Push exactly one run and retain the returned version:

```python
pushed = api.kernels_push(
    staging_directory, timeout=str(actual_session_budget_seconds), no_run=False,
)
assert not pushed.error
assert not pushed.invalid_dataset_sources
assert not pushed.invalid_competition_sources
assert pushed.version_number > 0
kernel_ref = pushed.ref
version = pushed.version_number
versioned_kernel = f"{kernel_ref}/{version}"
```

`timeout` sets the server's `session_timeout_seconds`; the competition maximum is nine hours. Omitting `acc` preserves `enable_gpu: true` from the metadata. Do not repeatedly push to poll an existing run. Poll `api.kernels_status(versioned_kernel)` and require `status.name == "COMPLETE"`. Queued, running, cancelled or error states are not success. Use short polling intervals without a long blocking tool call.

Fetch that exact version's source and metadata, not merely its latest version. `ApiGetKernelRequest` accepts `user_name`, `kernel_slug` and `version_label=f"v{version}"`; a bare numeric version label is invalid for this endpoint. Verify the actual private/GPU/Internet flags and Dataset/competition sources. Normalize code cells by joining their source strings and compare them against the pushed Notebook; ignore execution counts and outputs when comparing code.

Download only the needed output files, with pagination if requested by the API:

```python
files, next_page = api.kernels_output(
    versioned_kernel, private_output_directory,
    file_pattern=r"(?:^|/)(submission\.csv|stage3_offline_inference_report\.json)$",
    quiet=True,
)
```

Do not download the Notebook's extracted multi-gigabyte runtime as output. Keep the actual returned CSV and report in private storage; publish only aggregate evidence and hashes.

## Verification before submission

Require the actual completed version's report to show all of the following:

- `status == "STAGE3_OFFLINE_INFERENCE_COMPLETED"`, `model_scope == "5fold_ensemble"` and `test_molecules == 400` for the current visible validation.
- `execution_environment` proves a fresh Python 3.13 process, `cuda_available == True`, `cpu_only_torch == False`, `inference_device == "cuda"`, `torch_provider == "system_cuda"`, `system_cuda_torch_preserved == True` and `native_cuda_probe_passed == True`.
- Exactly the eight expected modules have verified origins: NumPy, Polars, PyArrow, RDKit, Numba, llvmlite, PIL and Torch. The reported GPU name and measured runtime are retained.
- The actual fetched Notebook metadata has `is_private == True`, `enable_gpu == True` and `enable_internet == False`. The worker's Python socket audit alone is not proof of platform network isolation; its `network_isolation_verified: false` field must not be relabeled as true.
- `submission_validation` has `assertions_count == 10`, `all_passed == True`, and all ten named assertion values are true. Its molecule count matches the CSV, which has exactly `molecule_id,smiles`, 400 unique current test IDs and one to 25 candidates per molecule. The ten assertions are the existing official-identity validation, not a replacement check based on row count alone.
- `production_cv_blacklist_loaded == False` and `kaggle_submitted == False`. Record the downloaded CSV's actual SHA-256 and bind it to this exact Notebook version.

The visible test is a pipeline rehearsal, not a generalization score. The official competition code submission reruns the Notebook with replacement hidden test data. Keep the Notebook's dynamic current-test ID handling intact; do not hardcode the visible IDs or visible predictions.

## Formal code competition submission

After the real GPU validation succeeds, verify the daily submission limit and submit the validated Notebook version. This is a code competition: do not call the generic CSV-upload `competition_submit(...)` method.

```python
competition = "enveda-CASMI26-molecule-id-mass-spectra"
limits = api.competition_get_submission_limits(competition)
assert limits.num_allowed_now > 0
submitted = api.competition_submit_code(
    file_name="submission.csv",
    message=actual_run_description,
    competition=competition,
    kernel=kernel_ref,
    kernel_version=version,
    quiet=True,
)
assert submitted.ref > 0
submission_ref = submitted.ref
```

Equivalent CLI, with the actual validated version substituted:

```sh
kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra \
  -k zgs6666/casmi26-stage3-five-fold-gpu-ensemble \
  -v ACTUAL_VALIDATED_VERSION -f submission.csv \
  -m "Stage3 five-fold GPU ensemble; verified private offline runtime"
```

Save the returned submission reference once. Poll `api.get_submission(submission_ref)` rather than creating another submission. Only `status.name == "COMPLETE"` establishes completed scoring; save the actual `public_score`, error description if any, Notebook version, bundle identity and output SHA-256. A pending submission or completed visible Notebook is not a new leaderboard score. Do not infer or promise improvement over Stage 2's verified public score 0.167.

API names above were checked locally against Kaggle 2.2.5 and kagglesdk 0.1.39. No network action is performed by this document or the metadata template.
