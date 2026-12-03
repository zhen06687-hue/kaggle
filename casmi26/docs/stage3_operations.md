# Stage 3 control plane checkpoint

The current checkpoint implements remote transport, frozen artifact integrity,
and candidate preparation. It does not yet implement the neural models, a
training coordinator, the shutdown lifecycle guard, or a deployment bundle.
Do not launch paid training through this inspection tool.

## Install and inspect

Use a writable virtual environment and cache outside Git:

```sh
UV_CACHE_DIR=/workspace/.cache/uv uv venv /workspace/casmi26-venv
UV_CACHE_DIR=/workspace/.cache/uv uv pip install \
  --python /workspace/casmi26-venv/bin/python \
  -r casmi26/requirements_stage3_control_lock.txt
cd casmi26
/workspace/casmi26-venv/bin/python scripts/inspect_stage3_remote.py \
  --output reports/stage3-20261204/remote_inspection.json
```

Supply connection credentials through environment settings. Never put them in
commands, source files, reports, or Git. SSH uses existing trusted host keys or
`AUTODL_SSH_HOST_KEY_SHA256`, obtained from a trusted console; it rejects unknown
keys. Jupyter requires verified HTTPS and a valid session/token. Its API base
preserves `/jupyter/`. An HTML login page is not a successful API connection.
`AUTODL_JUPYTER_ROOT` can specify the server's filesystem root; otherwise the
executor discovers it without printing runtime authentication tokens.

The inspection is read-only and never launches training or shuts down a host.
An initial connection failure is not evidence of shutdown. It exits 2 and
writes `STAGE3_REMOTE_UNAVAILABLE` when every channel fails.

## Restore and validate the frozen inputs

On the actual AutoDL host, place raw data under
`/root/autodl-tmp/casmi26/raw`, processed data under `processed`, and the five
frozen fold directories under `cv_splits`. Set `PIP_CACHE_DIR`, `HF_HOME`, and
`TMPDIR` to directories below `/root/autodl-tmp/.cache/` before preparation.
Use the existing Stage 1 downloader only after the remote connection and
hardware have been verified, in a staging checkout so historical reports remain
unchanged. Rebuilding artifacts is not proof that their hashes match.

```sh
python -m src.pipeline.stage3_readiness \
  --manifest artifacts_manifest.json \
  --storage-root /root/autodl-tmp/casmi26 \
  --probe-hardware --output /root/autodl-tmp/casmi26/stage3_readiness.json
```

All 35 frozen SHA-256 entries must match. A missing NVIDIA executable identifies
CPU mode; a driver error, timeout, or malformed response is inconclusive and
blocks work. Passing artifact integrity alone does not establish candidate
library readiness or Stage 3 completion.

## Candidate library boundaries

Use `python -m src.retrieval.candidate_db --help`. Inputs must have SHA-pinned
local license evidence and an explicit redistribution decision. The module
does not download databases or certify the supplied license evidence. HMDB is
excluded until a compatible license is established. Competition structures stay
private. Store all inputs, SQLite scratch, arrays, and resulting manifests on
the persistent data disk.

The builder filters neutral single-parent structures at 140–1,200 Da, keys the
exact final SMILES with literal official v14 `Canonicalize`, deduplicates on
disk, and exports sorted mmap arrays with 533-byte packed fingerprints.
It records actual source counts and hashes. It does not infer a ten-million
count or create placeholder model embeddings.

For CV, both `original` and `expanded` views require the fold's forbidden file,
original candidate file, and ground-truth identity mapping. Stored auxiliary
Stage 1 keys are mapped to official identities before exclusions. The original
arm permits literal original identities only. Production access is explicit and
must not be used for validation metrics.

## Conditions before resuming heavy work

Complete and test the controller's archive-then-shutdown `finally` lifecycle
before launching any remote heavy job. It must handle CPU and GPU modes, attempt
the user-authorized shutdown after failures, and record actual observations.
An SSH/Jupyter outage alone does not establish platform billing state.
Then restore and hash-check data, collect real source-license evidence, build
and measure the library, and follow the hardware-specific branch in the user's
Stage 3 request. Only real completed experiments may populate CV score columns.
Do not submit a Kaggle competition entry during Stage 3.
