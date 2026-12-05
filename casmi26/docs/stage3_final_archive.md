# Final evidence return and private receipt watchdog

`archive_stage3_run.py` follows the user's replacement acceptance protocol: the measured **4.23M candidate catalogue is accepted**, with no ten-million gate. The result uses five real outer-fold model pairs, all 1,250 scored molecules, a fixed-prior reference and separately labelled exploratory level2 crossfit. It **must not** claim strict nested or zero-leakage level2 evaluation: other outer models used as fusion training features have seen the reporting fold during their own supervision. Target-fold labels are excluded from that fold's level2 fusion fit, but that is a different guarantee.

The archive preserves the actual existing 30 fold/pair NN/CF checkpoints as hash-only inventory. Only the 10 single-fold NN/CF weights are used in current evaluation and five-fold ensemble deployment; the 20 pair models are explicitly unused. It requires no all-clean production retraining and no 32-checkpoint inventory. Reports, audits, source/cache hashes, actual five-fold formula recall and 14 original/expanded seven-ablation OOF tables remain mandatory. Deployment uses five source-bound molecular embedding files plus common mechanical fingerprints, with `cv_use_allowed: false`; it never attaches test-only embeddings to CV or relabels a fold model `production_all_clean`.

The existing frozen raw/meta/cache/index/candidate hashes, private release ZIP wrapper, embedded bundle manifest, and actual GPU guarded 400-molecule evidence are all rechecked. CPU-wheel replacement cannot satisfy the new rehearsal: the actual environment must preserve system CUDA Torch, perform inference on `cuda`, verify origins for each installed or pre-existing module, and deploy `model_scope: 5fold_ensemble`. Missing, smoke, stale, partial or mismatched evidence cannot produce a completion manifest.

Choose one safe run ID and a fresh 32-hex archive receipt nonce before queuing the final phase; use the same archive correlation parameter in the producer and receiver. Keep this run's actual nonce, launch configuration and raw outer `archive_manifest.json` private, and publish only reviewed receipt projections and payload hashes. The asset-return gate's HMAC secret is a separate independent value and must never be reused as this parameter. Example archive-final command, using privately supplied variables (adjust the checkout prefix if needed):

```sh
/root/autodl-tmp/casmi26/venv/bin/python \
  /root/autodl-tmp/casmi26/control_repo/casmi26/scripts/archive_stage3_run.py \
  --root /root/autodl-tmp/casmi26 \
  --output "/root/autodl-tmp/casmi26/stage3/final_return/$STAGE3_RUN_ID" \
  --run-id "$STAGE3_RUN_ID" --receipt-nonce "$STAGE3_ARCHIVE_NONCE"
```

Default actual400 inputs are `release/stage3_offline_inference_report.json`, `release/stage3_offline_guard_proof.json`, and `release/submission.csv`. The default bundle, ZIP and preserved catalogue paths are `release/stage3_bundle`, `release/stage3_attachment/casmi26-stage3-runtime.zip`, and `release/candidate_db_cv_manifest.json`; CLI overrides cover a different final layout. The GPU application and guard proof must preserve CUDA system Torch and the real five-fold ensemble. The OS proof must be `ACTUAL_400_OS_OFFLINE_INFERENCE_VERIFIED`, include the same current test/bundle/report/submission digests, all ten named independent assertions, the same fresh child PID, verified native process networking denial before/after execution, and successful whole-process wall time below nine hours. The application's own network-isolation flag is retained separately without relabeling it.

The v2 return format is `casmi26-stage3-public-return-v2`. Its manifest records 30 inventoried / 10 deployed / 20 unused historical checkpoints, zero all-clean production checkpoints, `strict_nested_fusion_completed: false`, and the measured accepted candidate count. The result is `stage3-public-evidence.tar.gz` (strictly below 20MiB), a private `archive_manifest.json`, and a SHA-256 sidecar. The tar contains only explicit aggregate JSON, projected NN/CF training/audit/history facts, source artifact hashes, GPU facts, typed numeric/boolean progress logs, and OOF metric CSVs. Weight bytes, raw Parquet, training indices, structural identities, SMILES, formulas, candidate lists, private OOF features and the submission CSV remain on remote storage or in Cloud private archives, outside the public tar and Git. Unknown/free-form log lines are discarded because redaction alone cannot prevent structural leakage. Log hashes record a snapshot; the producer's own archive-final log can grow after its snapshot.

OOF returns contain exactly `query_id_hash, fold, novelty_class, is_natural_product_example, rank, rr`. Class/NP/rank annotations are intentionally included; structural truths and raw query IDs are not. IDs are HMAC-SHA256 pseudonyms using a fresh private per-archive key at `OUTPUT/.private/oof_hmac_key` (mode0600); that key never enters the public tar. The producer checks identical query/stratum sets across all 14 contrast/ablation tables and recomputes complete 1250/250 metrics. Full private OOF documents remain on remote storage or in Cloud private archives.

A generic receiver is reviewed/tested in `scripts/watch_stage3_archive.py`; the runnable private copy is `/workspace/private-autodl/watch_stage3_archive.py`. Do not launch it until the final queue paths, run ID and nonce are set. Example control-plane command:

```sh
/workspace/stage3-venv/bin/python /workspace/private-autodl/watch_stage3_archive.py \
  --project-root /workspace/kaggle/casmi26 \
  --session /workspace/private-autodl/session.json \
  --queue /workspace/private-autodl/queue_continuation.json \
  --remote-manifest "/root/autodl-tmp/casmi26/stage3/final_return/$STAGE3_RUN_ID/archive_manifest.json" \
  --run-id "$STAGE3_RUN_ID" --receipt-nonce "$STAGE3_ARCHIVE_NONCE" \
  --shutdown-on-receipt-failure
```

An optional mode0600 `--env-file` supplies the already authorized connection variables. The default receiver prefers Jupyter while preserving all configured endpoints. It waits locally for this session's `archive-final` exit0; waiting for long formal work has no default deadline. An explicit positive `--timeout-seconds` stops only the watchdog's wait and never stops pre-archive training. Connection/manifest/download+verification reads have five total attempts with 1/2/4/8-second backoff; logs record categories, not response bodies or credentials. No task dispatch, Git or remote power API is called by the receiver.

Only a received, size/SHA-verified, bounded single-gzip/canonical-tar archive with the expected run/nonce, complete payload inventory and allowed metric schema is committed under `/workspace/private-autodl/returned`. The receiver persists its private receipt before atomically setting the existing queue's `finish=true`. It rechecks the same session/phase completion, rejects any remaining work, and reloads the queue before replacement. All queue writers must honor the sidecar `queue_continuation.json.lock` during this final window, or defer edits until the receiver is done; this prevents overwriting concurrent phase additions.

With the explicit `--shutdown-on-receipt-failure` flag, only a successful archive-final followed by five exhausted manifest/download-integrity attempts can append a deterministic local queue phase whose command is exactly `exit 1`. The existing controller archives logs; under `require-approval`, both success and failure leave shutdown pending a fresh, separate user approval for that individual power action. Neither this flag, receipt acceptance nor `finish=true` authorizes automatic shutdown. The watcher leaves `finish=false`, records a categorical private receipt failure, and makes no power claim. It does not queue this failure while training is still waiting, on a wrong nonce, or while other work remains. An approved shutdown attempt must have its own execution/connection evidence; the inference OS guard and connection loss do not independently prove provider power-off or stopped billing.
