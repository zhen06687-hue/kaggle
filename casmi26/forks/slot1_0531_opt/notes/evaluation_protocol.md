# Exploratory NP replay protocol and confirmed asset inventory

> Latest user scope supersedes this retained development plan: the new 250-NP run was explicitly skipped and was never started. Its source and unit tests remain for later research. The active experiment uses a real eight-query GPU diagnostic followed by fixed-prior production inference, with no claim of current-round NP tuning, validation gain, or strict exclusion of baseline training exposure. `production_validation.py` separates technical completion from submission readiness; zero observed ranking change or uncertain resource goals do not erase actual model execution or create a fictitious code error.

This is an independent fork protocol. It does not change `casmi26/src/`, train a new model, use AutoDL, query Kaggle, or submit a competition entry. Local helper tests are boundary and arithmetic tests, not evidence of a new GPU run or a score gain.

## Confirmed reusable assets

The verified Stage5 Dataset v2 formal manifest has SHA-256 `6c48fc79ba12144c9b078ff8b26a4a46ac9cab95138d80ace38045a12e4ffea1`. It lists 389 assets, including ten fold-specific NN/CF checkpoints, five parent and five child membership-pool witnesses, checkpoint reports/audits, a reference spectral index, and the catalogue. It does **not** list `train.parquet`, original `cv_splits`, query/ground-truth Parquet files, or the full candidate-score feature contexts. Its aggregate report and anonymous OOF table cannot reconstruct a new candidate-level fusion experiment by themselves.

The ten gzip membership witnesses occupy 179,864,287 compressed bytes. Their `.gz.bin` suffix does not change their gzip contents. A parent row binds an official key, serialized SMILES, formula, exact mass, and original raw row IDs, including the domain-specific row subset. These witnesses allow recovery without loading the five full-catalogue embedding arrays. The controller need not download those large assets.

The independently archived original split contract is `contracts/original_cv_protocol_summary.json`, copied byte-for-byte from `experiments/cv_protocol_summary.json`, SHA-256 `8928f0672fbb809b488e75900711666cac272a2f4a6882512c167d19f3e669f3`. It identifies official downloaded data, five molecular folds of 250 molecules/50 NP each, validation-key digests, and original query-row digests. Its five query counts are 1,438/1,512/1,499/1,457/1,508, totalling 7,414 spectra. Only aggregate counts and digests appear in this contract.

## Recovery gates, before calling any replay a held-out Stage5 query

`fold_reconstruction.py` reads the exact formal manifest and rehashes the relevant witnesses and all ten current checkpoint files. Actual checkpoint-embedded `training_provenance` must equal the bound NN/CF reports and audits. The excluded fold, training-row file hash, raw-training hash, metadata hash, observed-cache hash, zero historical overlap audit, and Stage5 warm-start parent binding are checked. Parent and child pools must match their complete reported molecule-pool digests, and selected child observations must be a subset of the corresponding parent. Historical parent checkpoint bytes are not duplicated in this deployment package: the report says explicitly that their earlier producer-bound proofs, rather than a new parent-weight rehash, are used.

Membership absence alone is insufficient. After reading source metadata at the original implicit row IDs, candidate query identities must have one absent training fold and four present folds; their literal official identity must match the witnessed identity. Every recovered fold must independently match the original validation-key digest and NP acquisition count. The complete recovered population must match the original 1,250-key commitment. A changed raw file, wrong fold, incomplete witness, or mismatched digest blocks preparation rather than creating a new split.

Only the original query acquisitions may be resampled. The helper reconstructs the original acquisition-diverse, exact-peak-deduplicated row selection using the archived seed/cap, then requires equality with all five original query-row digests and the 7,414 total. Fingerprints use the original unrounded peak arrays. This prevents silently selecting a previously unaudited replicate whose exact spectrum might have remained in another training identity. The 250 NP molecules are then reduced to a deterministic approximately 3.03-spectrum view, using subsets without replacement. The actual mean and spectrum-count histogram are reported; matching the entire unknown hidden distribution is not claimed.

The existing returned Stage5 evaluation-preparation receipt independently confirms that NN and CF raw/metadata/train-row/observed-cache bindings agree for all five folds. That is a read-only cross-check of existing evidence. It does not mean the new recovery helper has already run on actual Kaggle assets.

## Runner contract

```python
summary = prepare_validation_view(
    stage5_bundle_root, official_train_parquet,
    fork_root / "contracts/original_cv_protocol_summary.json",
    private_output_directory,
)
```

`evaluation.py` creates these files only when explicitly called:

- `test.parquet`: 250 anonymous molecule IDs and observed spectrum fields only; no SMILES, molecular formula, exact mass, class, or structural truth.
- `train.parquet`: original schema/order, excluding every occurrence of each of the 250 NP identities across all original libraries and replicates. Known row identities use the exact-raw-byte-bound witness; unmapped rows use the pinned literal official canonicalizer.
- `sample_submission.csv`: correct replay IDs and legal neutral placeholder values, used only for the local replay input contract.
- `private_truth.parquet`: separate molecule ID, original fold, official truth key, NP qualification, and observed polarity flags.
- `private_adapter_requests.json`: molecule ID, reporting fold, and observed spectra. The baseline runner adds its actual candidate IDs/SMILES before scoring. The Stage5 adapter must be constructed with `reporting_fold=f`; its five-model production ensemble is prohibited for these old training-data validation queries.
- `reference_identity_denials.json`: an evaluation-only reference mask, never a model query feature.
- `actualselectionaudit.json`: aggregate recovery, source/mask commitments, measured preparation time, actual counts, and file hashes. No raw structural/query identifiers are put in its public fields.

Private truth/request/mask outputs must stay outside Git/public report promotion. Preparation refuses implicit overwrite of an existing directory. It leaves the original train, witnesses, weights, caches, and source untouched.

Masking the train file does not mask all 25 baseline mounts. The validation pipeline must apply the same denials to **every** independent reference library, anchor table, within-test network source, and cached reference result. Row-number-based caches built against the original train must be rebuilt or safely identity-filtered after the view is changed. The runner reports this uncompleted requirement explicitly. Candidate-only Stage5 NN/CF scoring does not consult the Stage5 spectral library, catalogue or production trees.

## What this comparison can and cannot establish

The public baseline documentation states that X1Full saw the entire competition-training population, including the NP panel. Other neural weights, rankers and panel-selected thresholds have unknown or known exposure. A fold-specific Stage5 score and correct reference masks do not undo that exposure. The user subsequently authorized an explicitly exploratory comparison, so the report must call it **known/unknown-exposure NP replay**, with `fully_leak_free_or_unbiased_pipeline_claimed=false`. The independently implemented Stage5 models are not proof of wholly different training data, nor official pretrained DreaMS/MIST/MIST-CF checkpoints. Diversity should be measured from score/rank disagreement rather than assumed from implementation names.

The first shared baseline replay removes all NP identities from the reference sources while retaining candidate structures. It is a **Class-2-style exploratory view**, conditional on successful complete reference masking. It is not a completed three-class evaluation. Class 1 requires a separate permitted reference policy; Class 3 requires global catalogue/seed denials and legal independent derivation handling. These upstream candidate/reference changes require recomputation of affected context features. They cannot be simulated by merely filtering final Top-25 outputs or reusing leaked network features.

Run the real baseline once on the prepared shared input. Cache its real candidate IDs, per-channel score dictionaries, pre/post-6P and C2 snapshots, query spectra and source/config commitments. The counterfactual engine must first reproduce the actual baseline final output exactly. Only then compare predeclared small fusion weights and the heterogeneous C2 veto using cached scores. Candidate scores may be reused only for identical fold/query/candidate/model bindings; reference/network features must change when their view changes. Never inject the known answer to repair candidate coverage. Keep missing-truth pools and empty/missed retrievals in the denominator.

`paired_metrics()` accepts actual baseline/proposed candidate lists and separate private truth. It validates complete paired populations and official candidate identity/uniqueness, then reports MRR@25, recall@1/@25, improved/declined/tied molecules, paired molecular-bootstrap intervals, original-fold and negative-observation strata, and measured ranking/Rank-1 change fractions. Zero change stays zero; a negative outcome stays negative. No 3–12% target is forced, no synthetic-format test becomes scientific evidence, and no public leaderboard feedback is used to tune constants. Forward-covered/ICE-blind strata should additionally be joined from the actual baseline cache, not inferred merely from ionization polarity. Fixed negative/positive weights describe a predeclared experiment, not an established gain.

The local targeted suite currently exercises proof substitution, wrong-fold and ancestor exposure, parent/child mutations, cross-fold row conflicts, gzip transport, exact original query-row commitments, observed-field projection, full-identity reference removal, resampling, paired arithmetic, retained misses/losses and deterministic bootstrap. Actual T4 throughput, memory limits, branch coverage, full replay success, and leaderboard changes remain separate runtime evidence requirements.
