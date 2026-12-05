# Stage3 recovery1 — code submission accepted; hidden evaluation pending

Status checked: **2026-12-05 08:55 Asia/Shanghai**. All compute/archive work is verified. **Kaggle v3 actually ran all ten models on three queries and passed all ten complete-400-row CSV format assertions plus independent replay. Its linear 400-query engine estimate was 8.13 hours, so the extra two-hour health condition failed and the public Notebook ended in ERROR.** Under the user's latest three-query/format acceptance, independent verification was followed by one official exact-v3 code submission, accepted as **59369065**, currently **PENDING /public_score=None**. Neither hidden inference completion nor a new LB is claimed. The approved one-time AutoDL shutdown was attempted, but independent provider power/billing verification remains unavailable.


## Verified evaluation and protocol

The [verified evaluation aggregate](verified_archive/reports/evaluation_aggregate.json) and [OOF-recomputed metrics](verified_archive/reports/oof_recomputed_metrics.json) agree for all 14 methods/views, each with 1,250 anonymous rows. Values below are molecule-level MRR@25:

| Candidate view | Stage2 control | Fixed prior | Exploratory level-2 crossfit |
| --- | ---: | ---: | ---: |
| Original | 0.20375135975135975 | 0.248295158955461 | 0.2784579383831197 |
| Expanded | 0.20375135975135975 | 0.23520478699186279 | 0.2643428345718982 |

Expanded candidates score below the original candidates overall. Expanded NP250 MRR is 0.8952739130434783 with fixed weights and 0.8579919228114881 with level-2 crossfit, below Stage2 NP250's 0.915774358974359. Do not describe expansion as a gain. Level-2 crossfit uses other outer-fold score tables to fit weights and is **not strict nested, fully leakage-free or unbiased**.

**Each published CV query uses its held-out outer NN/CF pair; deployment uses five pairs as an ensemble. These CV numbers are not a direct unbiased evaluation of the deployed five-pair ensemble or the FP16-quantized deployment indexes.** Thirty historical models completed training, ten outer models are deployed, twenty pair-exclusion models remain unused and no all-clean production retraining was performed. The user accepted the 4,230,315-row mixed-source catalogue; it is not a ten-million or pure-natural-product claim.

## Real400 GPU evidence

[Offline400 aggregate](verified_archive/reports/offline400_aggregate.json): Python3.13/CUDA, 1,213 observed spectra and 400 molecules; actual exit0; **1,561.059007 seconds /26.02 minutes** for the complete fresh guarded process and 1,541.512088 seconds for the application. Both the ten application assertions and the ten independent CSV replay assertions passed, producing 400 rows and 10,000 candidates. All five FormulaNet models succeeded for every molecule, formula failures were zero, and no OOM retry occurred. The observed configuration used 12 CPU preparation workers and eight formula workers on AutoDL; it does not establish a Kaggle wall-time bound.

The application keeps its own `network_isolation_verified: false` field unchanged. Independent native OS guard and same-process filter verification passed, with IP networking blocked and trusted local UNIX driver IPC allowed. This is not an adversarial UNIX-IPC isolation claim. The private CSV is a validation artifact, not a Kaggle Dataset input or cached inference substitute.

## Verified return

The real ZIP **19,108,786,846 bytes** and the private 168-file log/report snapshot were returned and hash-verified before the HMAC acknowledgement. The gate and archive phases actually exited0; watchdog verification succeeded. The controller finished at **06:27:16** with require-approval and no power action. Public receipt verification completed at 06:29.

- Deployment ZIP SHA256: `fbee24f5f1f09f3a38ac111f0ca9620f91aca77ef58cdaf19f5595120ed58256`.
- Private logs SHA256: `34a64d0c008f040e44c1b9446ffb5bca669281e52b6886f7c63375ee748a1a86`.
- Public archive SHA256: `f42d6a4e4a460d866176eccd5f1e6a375c582079cab8545a91dc8d81170137df`.

The public archive contains **133 payload files**, including 14 HMAC-pseudonymized OOF tables with 1,250 rows each. Structural truths, actual molecule IDs, HMAC key and weight bytes are excluded. See [archive receipt](archive_receipt_verified.json), [run inventory](verified_archive/run_inventory.json), [payload manifest](verified_archive/payload_manifest.json) and [SHA256SUMS](SHA256SUMS). [The full local recovery test record](pytest-full-recovery.xml) reports **1,262 passed /3 skipped** before the later Kaggle lookup adaptation; actual target-GPU evidence is separate.

## Approval and next operation

The 06:29 receipt's pending-approval flag describes that moment. At about **06:32**, the user subsequently approved this one shutdown and requested immediate Kaggle upload/evaluation/submission. The one-time shutdown/probe interval was **06:31:36–06:33:09**: shutdown_command_attempted=true, shutdown_acknowledged=false and autodl_shutdown_verified=false; see [the one-time shutdown record](shutdown_dispatch.json). The lost connection is consistent with shutdown but does not prove billing state. No second attempt was made. Every future shutdown still needs its own user approval. Archive success is never approval by itself, and scheduled automation remains paused.

The [private Dataset v1](kaggle_dataset_verified.json) is READY, has server_expanded layout and106 expected files with exact sizes. It is bound to the verified deployment ZIP and bundle manifest. Server listing verification does not establish content SHA; `server_file_hashes_verified` honestly remains false. The Notebook's complete content checksum validation is separate evidence and is still pending.

The [actual v1 timeout record](kaggle_gpu_v1_timeout.json) reports **CANCEL_ACKNOWLEDGED** and the official maximum-execution-duration failure at 3,600 seconds. Its final real log contains **104/400 molecules, 13 query batches and 3,214.657877 seconds of inference elapsed time**. No complete 400 report, passed Kaggle assertions or formal submission was produced. This failure did not trigger reuploading or training.

Version 2 was started after a measured quota refresh to 108,000 GPU seconds, then deliberately retired when the user replaced the full public rehearsal with a three-query smoke. Its [actual cancellation acknowledgement](kaggle_gpu_v2_retired.json) is CANCEL_ACKNOWLEDGED; its unfinished full run is not a pass.

The [v3 start identity](kaggle_fast_v3_running.json) records the single push, private GPU/Internet-off configuration and unchanged Dataset v1 binding. The [actual three-query result](kaggle_three_query_result.json) records Tesla T4, Python 3.13 and preserved system CUDA Torch. All five NN and five CF models ran on the three actual queries; formula failures were zero and the all-five-model success distribution was exactly {'5':3}. The remaining 397 rows are explicitly format-only, officially validated C fallback. Both original validation and independent official-RDKit replay passed all ten assertions for the complete current 400-ID CSV.

The final whole-Notebook execution-log time was **658.573050868 seconds /10.98 minutes**, and wrapper elapsed time was415.294982099 seconds. The actual three-query worker elapsed time was **312.349457668 seconds**, including cold_start_seconds=93.522516486 and inference_loop_elapsed_seconds=218.813241601. The mean loop time was72.9377472003 seconds/query. The prescribed calculation cold + loop/3 *400 gives **29,268.6213966193 seconds /8.13017 hours**, with estimated_400_under_two_hours=false. These are combined model/catalogue loading and CPU feature/retrieval/scoring/CSV timings, not a separately measured GPU-forward phase. The estimate excludes wrapper/bootstrap overhead and has unknown batch effects; it does not guarantee completion within the competition's nine-hour budget.

**The public v3 Notebook actually ended in ERROR because its additional strict two-hour performance condition failed.** This was not a three-query model or CSV-format failure. It must not be described as COMPLETE, two-hour compliant or a 3–5-minute success. The generic helper's default strict verification still rejects the two-hour failure; no generic VERIFIED state was fabricated. Under the user's latest three-query/format acceptance, the entire exact ERROR-version output was downloaded and independently checked against the current 400 IDs, all ten official-RDKit assertions, the original three-query CSV/report SHA, exact source version and Dataset/bundle identities.

After that actual acceptance, the operation lock and SUBMIT_STARTED intent protected a single direct official **competition_submit_code** call for exact Notebook v3 and submission.csv. The platform accepted **submission59369065**, recorded in [the code-submission receipt](kaggle_code_submission.json); actual GetSubmission returned **PENDING /public_score=None**, with daily_submissions_remaining=4. Acceptance is not a hidden-evaluation pass. No v4 rerun or extra GPU commit was made. One Dataset creation and three intentional Notebook versions remain the full history, without reupload, retraining, rebuilt indexes or further AutoDL use.

The [authenticated official public-test download](public_placeholder_identity.json) contains4,848,729 bytes,1,213 spectra and400 IDs, with raw SHA2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0. Only a non-rerun environment AND this exact raw SHA allows the public three-query/397-row format fallback; preparation/merge also check1,213 spectra/400 IDs. Any nonempty rerun value, including strings0 andfalse, or any changed input hash runs the original worker on **all current test molecules**, without subsets, fallback or a fixed400-ID limit. That hidden branch has not completed yet; public CSV format validity is not hidden model inference.

The Notebook preserves system CUDA Torch, verifies the complete immutable bundle and offline scientific overrides, and retains all original worker checks. Local/tmp copying checks SHA in the copy stream before any bundled code/installation; it creates no19GB Notebook output. The wrapper/Notebook/cache suite passed **61 tests in0.83seconds**; controller regressions passed **504 tests in2.88seconds**. These are separate runs, not an invented combined full-suite result; the earlier recovery full run remains1,262passed/3skipped.

No new Stage3 LB is available. Stage2 submission59318980's verified0.167 remains historical. Actual CV caveats, archive identities and unverified provider billing state remain as recorded above; final Git commit/main-push records are pending the closing workflow.


## Preserved recovery history

The prior package attempt actually exited1 because root dependency lockfiles were missing from its source snapshot. That failure remains in [prior failure evidence](../stage3-20261204-continuation/release_failure.json). Recovery deployed the corrected121-file snapshot, verified its real requirement resolver, and ran a new `release-package-recovery1` phase successfully. All existing weights, caches, evaluation and indexes were reused. The frozen product-source snapshot and later updated manual-approval control plane retain their separate hashes; this record does not claim they equal a later Git tree byte-for-byte.
