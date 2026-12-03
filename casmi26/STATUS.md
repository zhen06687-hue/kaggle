# Stage 1 status

Updated: 2026-12-03, Asia/Shanghai.

**Overall: BLOCKED_ON_OFFICIAL_DATA_AUTHENTICATION. Code and fixture validation are ready; the full official-data stage is not complete.**

## Completed and verified

- Cloned `https://github.com/zhen06687-hue/kaggle` into `/workspace/kaggle-stage1`; preserved the earlier `competitions/enveda-casmi26/` research directory.
- Created modular chemistry, spectrum cleaning, streaming EDA, metrics, five-fold three-class proxy CV, artifact inventory and guarded execution code under `casmi26/`.
- Installed and locked RDKit runtime `2026.03.3`, PyArrow/Polars, scientific dependencies and test tools in `.venv`.
- Inspected the actual official metric notebook v14 and recorded its source SHA-256. Canonicalization removes stereochemistry before tautomer enumeration, uses official default limits, and scores candidates without implicit deduplication.
- Unit tests: **111 passed**. This includes comparison with the downloaded official canonicalizer, multiprocessing timeout behavior, mass constants, submission validation, spectrum alignment, CV isolation, and mock-only shutdown/sync tests.
- Ran the entire pipeline on **1,000 explicitly synthetic spectra / 80 artificial structures**. Five folds were generated; all required molecule and exact-spectrum leakage checks passed. Each fixture fold has 16 molecules (6 Class 1, 5 Class 2, 5 Class 3). These are test-fixture counts, not competition statistics.
- `git push --dry-run origin HEAD` succeeded during the smoke test. No GPU was started; this machine has no `nvidia-smi` and no AutoDL data mount. No shutdown command was executed on this Cloud computer.

## Current blocking evidence

The actual `--download` command was attempted and exited with code 1: **Authentication required to call the Kaggle API**. Current cloud environment variables `KAGGLE_API_TOKEN`, `KAGGLE_USERNAME`, `KAGGLE_KEY` are absent and no default Kaggle credential file was found. A writable fallback config directory fixes this Cloud machine's read-only home, but does not create credentials.

The user reports Kaggle logged in in the right-side in-app browser. Current control tools expose only the separate Cloud browser, so that account session cannot currently be read or transferred into the CLI. Permission to work does not supply the missing machine-local credential. No cookies were extracted, no API token was created, and no competition agreement was accepted by the agent.

## Not completed; do not claim otherwise

- Official files, precise file checksums/schema/row counts and canonicalization mismatch percentage.
- Full-data EDA, actual NP-example coverage, real five-fold split indices and assertions.
- Precursor ppm comparison against the official file's recorded values.
- Any trained baseline, genuine CV scores, leaderboard submission or score.
- Actual AutoDL persistence, SSH execution, platform shutdown or billing verification.

`experiments/leaderboard_log.csv` has its requested header and no invented score rows. `experiments/cv_protocol_summary.json` records the blocked real-data status; fixture protocol statistics are in a separate report directory.

## Available local artifacts and Stage 2 contract

- Source project: `/workspace/kaggle-stage1/casmi26/`.
- Synthetic raw fixture: `/workspace/casmi26-integration-fixture/` (not in Git).
- Synthetic processed mapping: `/workspace/casmi26-integration-artifacts/smoke/stage1-integration-smoke/processed/unique_molecules.parquet`.
- Synthetic cleaned metadata: `/workspace/casmi26-integration-artifacts/smoke/stage1-integration-smoke/processed/clean_train_meta.parquet`.
- Synthetic five-fold files: `/workspace/casmi26-integration-artifacts/smoke/stage1-integration-smoke/cv_splits/`.
- Each synthetic artifact's size/SHA-256 and each fold's exact schema are in `reports/stage1-integration-smoke/artifacts_manifest.json` and `cv_protocol_summary.json`.
- Requested future AutoDL root: `/root/autodl-tmp/casmi26/`; **not mounted or populated here**. The local Cloud fallback is `/workspace/casmi26-artifacts/`.

Stage 2 must consume only a completed **official-data** mapping and CV summary. Query files contain row IDs and opaque molecule IDs, no structure labels. Apply each fold's Class 3 canonical-key blocklist again after adding external candidate libraries. Do not use fixture validation counts or the public dummy test as real validation evidence.

## Resume

Make Kaggle CLI authentication available securely on this cloud machine, with the account's competition rules already accepted. Then run the official smoke and full commands in [README.md](README.md). The script will generate actual reports, manifests and five-fold files, and `--sync-git` will archive the small outputs. On an actual AutoDL GPU host the finally guard automatically syncs and then shuts down, even on failure; verify the platform's stopped state when used.

Current best genuine CV score: **not available**.
