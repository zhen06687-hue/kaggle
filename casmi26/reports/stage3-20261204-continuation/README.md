# Stage 3 continuation — CV/index complete, release package failed

Snapshot: **2026-12-05 04:55 Asia/Shanghai**. Full five-fold/1,250-molecule/14-table evaluation and all **4,230,315** full-catalogue five-fold embeddings actually exited **0**. Release packaging then actually exited **1** because its isolated source snapshot omitted `requirements_stage2_lock.txt`. No actual400 run, complete bundle return, final public archive or Stage3 Kaggle submission occurred. See [failure record](release_failure.json), [STATUS.md](../../STATUS.md) and the [Stage3 report](../stage3_retrieval_report.md).

The user's latest direct instruction authorizes GPU completion, verified asset/log return, archival and AutoDL shutdown, followed by a private Kaggle Dataset, a GPU Notebook with Internet disabled, a formal competition submission after actual validation, and commit/push to main. It supersedes the old no-Kaggle restriction, ten-million catalogue requirement, 20 nested feature contexts and two extra all-clean production retraining jobs. Historical evidence remains valid for what actually ran; it does not reinstate those cancelled tasks.

## Completed data and training

The observed device is NVIDIA RTX PRO 6000 Blackwell Server Edition with 97,887 MiB GPU memory, 22 CPU cores and 110 GiB RAM. Stage 1 was rebuilt with **35/35 original SHA-256 values unchanged**. The mechanical identity/graph caches and 2,539,608-row observed-spectrum cache are reused. Connection strings, credentials and private molecular rows stay outside Git.

All **15 retriever and 15 formula models** completed their formal training. Deployment reuses only the five outer-fold retriever/formula pairs, **10 models total**; the historical pair-exclusion models are retained but their 20 directed nested feature contexts are cancelled. No separate all-clean production model will be retrained. Training loss and the earlier 120-second BF16 smoke are not CV scores. Actual parameter counts and initialization are in [model_parameters.json](model_parameters.json).

The final, user-accepted catalogue contains **4,230,315 deduplicated eligible structures** from the six recorded source inputs. It is described as a mixed biological/public compliant structure library, not a pure natural-product library or a ten-million-structure library. Duplicate LOTUS observation rows do not count as independent structures. The old ten-million readiness gate no longer applies to this authorized delivery. HMDB and restricted current NPAtlas releases remain excluded. See [catalogue evidence](candidate_catalogue_complete.json) and the [source audit](../../docs/stage3_source_audit.md).

All eight Stage 2 index payload hashes match the historical artifacts. Fresh 1,250-molecule scoring reproduced **MRR@25 0.20375135975135975**. The official Kaggle API verified submission **59318980** as complete with **public score 0.167**, now recorded in the leaderboard log; see [baseline evidence](stage2_baseline.json) and [online verification](stage2_online_verified.json). Formula-only five-fold recall is **68.88% / 87.04% / 90.64% Top-1/5/10** across 1,250 molecules; this is not the final Stage 3 fusion MRR. See [formula evidence](five_fold_formula_summary.json).

## Actual GPU progress

| Work | Verified snapshot |
| --- | --- |
| Outer-fold features | All five folds are complete in both candidate views. Fold 0/1 were validated and reused; the CUDA replacement completed Fold 2/3/4. The full evaluation phase actually exited 0. |
| Batch preflight | V4 actually exited 0 and persisted an eight-molecule Fold 2 prefix. Measured score differences were below 1e-5, with zero measured cosine/fingerprint, fixed-prior and CF ranking differences. All-candidate near-tie inversion evidence is retained; bit-exact equality is not claimed. |
| Full-catalogue embeddings | **4,230,315 /4,230,315 rows (100%)**; the actual index phase exited0 at04:49:44 Asia/Shanghai. Index/manifest return toCloud remains pending; reuse the existing persistent-disk outputs. |
| Python 3.13 GPU runtime | A separate Python 3.13.5 / Torch 2.8 CUDA runtime is ready. Native guarded CUDA allocation/matmul smoke actually exited 0. The real 400-molecule run and its ten assertions have not been completed. |

The old slow evaluator was intentionally retired with a **real exit code 143**, not relabeled as success. A single replacement guardian adopted the new evaluation and preserved the active embedding task. Old Fold 2 progress of 75 molecules existed only in process memory, not in a reusable on-disk feature cache. The reusable eight-molecule prefix comes from the new successful GPU preflight. See [V4 preflight](gpu_outer_preflight_v4.json), [handoff evidence](gpu_handoff_verified.json) and [embedding preflight](gpu_fold_embedding_preflight.json). The scheduled automation has been paused at the user's request.

All **five outer folds /1,250 molecules** have completed their feature tables. The result contains a fixed-prior fusion control and a separately labeled **level-2 crossfit** result: fit fusion weights on four outer-fold score tables, then predict the fifth. This is **not strict nested or fully leakage-free meta-evaluation**, because the other fold models may have trained on molecules from the target fold. Do not describe it as an unbiased nested estimate.

The native offline guard blocks IP networking while allowing local UNIX IPC required by the GPU driver. Its trusted-process/local-peer threat model does not isolate malicious UNIX IPC or deny every socket. The [native GPU smoke proof](native_driver_ipc_gpu_probe.json) explicitly retains `actual_test_inference_executed: false` and `actual_400_assertions_passed: false`; [runtime readiness](python313_gpu_runtime_verified.json) is not a completed test-inference claim.

## Actual five-fold results before archive validation

The [prearchive metric projection](five_fold_retrieval_metrics_prearchive.json) comes from the actual complete remote report, with evaluation exit code 0. Final verified archive return, anonymized OOF tables and all 14 table hashes remain pending.

| Candidate view | Stage 2 MRR@25 | Fixed-prior MRR@25 | Exploratory level-2 crossfit MRR@25 |
| --- | ---: | ---: | ---: |
| Original | 0.20375135975135975 | 0.248295158955461 | 0.2784579383831197 |
| Expanded | 0.20375135975135975 | 0.23520478699186279 | 0.2643428345718982 |

The expanded catalogue scores **below the original candidates overall** for both fusion methods; it is not an expansion improvement. Expanded NP250 MRR is 0.8952739130434783 for the fixed prior and 0.8579919228114881 for level-2 crossfit, below the Stage 2 NP250 control of 0.915774358974359. Full class/fold/ablation figures are in the linked projection. Level-2 crossfit remains exploratory, not strict nested or unbiased.

The five fixed-prior channel weights were declared as 0.2 each. Actual CUDA float64 fusion-table execution and literal official-identity verification took **400.556778 seconds** for original candidates and **917.846946 seconds** for expanded candidates; it was not a seconds-only aggregation. The latest local regression is **1,200 passed /3 skipped**, and the actual remote GPU fusion-metric check is **1 passed /0 skipped**; see [local test evidence](pytest-release-operators.xml) and [GPU metric evidence](pytest-gpu-outer-metric-parity.xml).

## Failure and remaining delivery

The real packaging failure was a deployment-source omission, not a failed training or embedding calculation. Twenty raw local logs and controller state were archived privately; that partial failure snapshot is not a completed release archive. The complete-source helper and root-file checks are ready locally:121 source files, actual archive SHA and extracted real dependency resolver verified;159 recovery-related tests passed. See [source preparation evidence](release_source_recovery_ready.json). This source has not been redeployed. A later recovery must retain the actual failed exit1 in history and use new package/dependent phase IDs, while preserving all completed model/CV/index artifacts.

After instance restart, deploy the corrected source and resume packaging, then run actual Python3.13 GPU400/ten assertions, return the complete ZIP plus logs/proofs with real SHA validation, sign the private asset receipt and complete the public archive/anonymous OOF return. Only then proceed to the authorized private GPU/Internet-off Kaggle Notebook and submit its actual verified version. No retraining or index rebuild is required.

The guardian attempted the exact authorized shutdown command at04:50:45 Asia/Shanghai; its acknowledgement was lost and the gateway is unavailable. Provider power/billing status remains independently unverified (`autodl_shutdown_verified=false`). Do not equate gateway404 with billing stopped. The scheduled automation remains paused. This is an interrupted delivery record, not `STAGE3_COMPLETED`.
