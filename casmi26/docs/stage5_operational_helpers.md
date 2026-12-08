# Stage5 operational helpers

The four scripts below are byte-for-byte copies of the frozen execution sources. Their SHA-256 values identify code versions, not completed uploads, Notebook runs or competition scores. Deployment receipts remain separate from source code.

| Script | Frozen SHA-256 |
| --- | --- |
| `scripts/stage5_dataset_publish_prepare.py` | `49a4428b81fb5325aaa8fad741e9549826816d51df063b8c4db79d0fdb53478c` |
| `scripts/stage5_direct_dataset_operator.py` | `60678a6a4d30c1efd95924620d61cbcff576a4222a4182c49912f284bc45ca59` |
| `scripts/stage5_kaggle_code_control.py` | `9bfa97371086c8802cb6decc15b393f7424ce4792bea9909c9e02d1663cfb033` |
| `scripts/stage5_kaggle_public3_validate.py` | `616f741debb4c1f7ae527fd6d088f396517cf5b1cb163d38cdeb278d5816636b` |

The fixed AutoDL paths in this deployment use `/root/autodl-tmp/casmi26/stage5`: R7 source under `source/repo-r7/casmi26`, isolated SDK under `runtime/private-publish/sdk-site`, and Dataset state under `runtime/stage5-dataset-publish-r1`. These are deployment defaults, not credentials or portable workstation paths. Moving an existing deployment requires explicit configuration and a newly reviewed intent; the public mirror does not migrate or modify a running private copy.

## Evidence gates

`stage5_dataset_publish_prepare.py plan` and `stage5_kaggle_code_control.py plan` are offline. Importing any of these scripts does not authenticate or contact Kaggle.

```text
python scripts/stage5_dataset_publish_prepare.py plan
python scripts/stage5_kaggle_code_control.py plan
```

Dataset `prepare` requires the actual formal bundle manifest SHA and hashes every leaf. The packaged release validator must verify real five-fold results, 24-molecule smoke, full400 Python3.13/CUDA inference with ten assertions, and the manifest-bound compliance evidence. The mixed-source Dataset uses `other` metadata without relicensing its contents. No Kaggle API is called by `plan` or `prepare`.

The direct operator's explicit `launch` requires the actual bundle, manifest SHA, frozen helper path and operator SHA. Its runner repeats that full preparation **before** reading the separately provisioned owner-only token file or authenticating. The code contains only that file's deployment path and schema. Blob/session journals and logs stay private. An immutable intent, process locks and the original publisher journal protect recovery; ambiguous publication only reconciles through reads. READY requires the exact version and complete path/size inventory, independent GCS size/MD5, and local source SHA proof. It does not claim server-provided SHA-256. No power, Git, Notebook or competition operations exist in the Dataset operator.

The code controller requires an actual READY receipt, inventory and formal source bindings before preparing a GPU/Internet-off Notebook. Authenticated APIs must be explicitly supplied. Notebook Save and code competition Submit each have one durable write intent; accepted or ambiguous outcomes reconcile instead of blindly repeating writes. The Public3 validator is read-only: three real predictions and valid public rehearsal output do not prove hidden/full400 execution or a leaderboard score. Hidden/rerun execution remains the full inference branch.

For exact-version output downloads, `backend.output_hosts(ref, version)` returns a path-to-hostname-SHA mapping. Supply `frozenset(hosts.values())` as `output_host_sha256` when creating the download controller; mapping keys are output paths, not hostname pins. This only configures the verified download hosts and does not issue another Notebook Save.

## Tests and publication scope

The four corresponding `tests/test_stage5_*` files use authored fixtures and fake APIs. Public mirrors omit two tests tied to a private SDK installation and one optional content test that reads the local official public input/Python3.13 runtime. No query tables, ground truth, raw private logs, credentials, signed URLs or actual API response files are copied into this repository. Deployment defaults, owner/competition identifiers, protected historical submission identifiers and source SHA pins are code configuration.

```text
pytest tests/test_stage5_dataset_publish_prepare.py tests/test_stage5_direct_dataset_operator.py tests/test_stage5_kaggle_code_control.py tests/test_stage5_kaggle_public3_validate.py -q
```
