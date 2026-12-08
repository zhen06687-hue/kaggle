# Post-evaluation public-reference cohort audit

This separate audit runs after frozen CV. It does not alter the CV evaluator,
models, ranker, runtime, candidates or training inputs. It joins literal verified
official IK14 values to 11 SHA-bound public reference sets. Positive membership
does not establish exact historical checkpoint optimization or selection IDs;
negative membership does not establish zero historical exposure.

The supported public audit is pinned to SHA256
`3c5d32c0d23fa1d0a69ca060cfe8e42ba639ca310d0ede30c7e071ac99047345`.
The implementation verifies actual MSG1.5 TSV and pinned author `labels.tsv`
bytes, every derived IK14 set, and the public membership matrix. Repeated
matrix flags caused by source SMILES sharing the same literal canonical IK14
are deduplicated only within that existing key; identities are never guessed,
recanonicalized or fuzzily joined.

The frozen OOF writer has 12 columns and uses HMAC-SHA256 with its private
32-byte key over UTF-8 query IDs. The audit checks every HMAC, molecular fold,
view, method, candidate count, truth-presence flag and observed-channel count.
It checks the literal truth against private candidate labels, rejects duplicate
or missing query/view/method rows, verifies the OOF SHA against the completed
CV report, and recomputes the full-population metrics before stratification.
All 250 NP molecules appear in each NP view, with missing truth and empty pools
kept as zero. Expanded analysis over all 1,250 molecules is optional.

For efficient return to the controller, export a small **private** own-fold
index on the compute host after CV actually completes. It contains private query
and truth identities and must not enter the Kaggle Dataset or public archive.
The export binds the original CV input, all original full-context SHAs, completed
CV report, anonymous OOF and derivation implementation. The final audit still
checks every OOF HMAC and row against the pinned exported bytes.

Use actual completed paths from the evaluation job for `CV_INPUT`, `CV_REPORT`
and `OOF_CSV`; these examples do not declare planned outputs successful.

```bash
python scripts/export_stage5_cohort_audit_inputs.py \
  --cv-input "$CV_INPUT" \
  --cv-report "$CV_REPORT" \
  --anonymous-oof "$OOF_CSV" \
  --output "$PRIVATE_OWNFOLD_INDEX"
```

Copy the original `cv_input.json`, completed `stage5_cv_report.json`,
`anonymous_oof.csv`, private `private/oof_hmac_key`, and small private index to
the controller. Preserve all their actual bytes and record the index SHA from
the exporter receipt. The original large contexts are unnecessary for this
controller path; omitting `--ownfold-index` instead audits them directly.

```bash
/workspace/stage3-venv/bin/python scripts/audit_stage5_reference_cohorts.py \
  --cv-input "$CV_INPUT" \
  --cv-report "$CV_REPORT" \
  --anonymous-oof "$OOF_CSV" \
  --hmac-key "$PRIVATE_HMAC_KEY" \
  --ownfold-index "$PRIVATE_OWNFOLD_INDEX" \
  --ownfold-index-sha256 "$ACTUAL_OWNFOLD_INDEX_SHA256" \
  --membership-audit /workspace/private-autodl/stage5-forward-research/pretraining-membership/public_msg_reference_membership_audit.json \
  --msg-tsv /workspace/private-autodl/stage5-forward-research/MassSpecGym1.5.tsv \
  --author-labels /workspace/private-autodl/stage5-forward-research/source/ms-pred-e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/data/spec_datasets/msg/labels.tsv \
  --expected-overlap /workspace/private-autodl/stage5-operator/msg_overlap_actual_private.json \
  --include-expanded \
  --output "$COHORT_REPORT_DIRECTORY"
```

Outputs are aggregate JSON, CSV and Markdown. All 14 methods, NP1/NP2/NP3 and
fixed user-weighted NP metrics are reported separately for seen-reference and
unseen-reference partitions in each of 11 overlapping cohorts. Comparisons
include full LGBM versus without-forward, Stage2, cosine and fingerprint on
exactly the same molecules. Sample sizes below 50 are marked; the fixed study's
whole-MSG-unseen 14 NP and old-author-label-unseen 46 NP are small descriptive
groups, not a stable generalization benchmark or a causal training-exposure
experiment. Empty cohorts use null metrics, not invented zero performance.
