# Stage5 ranker/CV protocol and execution DAG

The Stage4 archived report distinguishes its exploratory level-2 crossfit
MRR@25 (0.59223079 Expanded, 0.08622621 NP3) from the actual Kaggle submission
59483535 LB (0.215). Stage4 trained the trees on Expanded views and evaluated
NP views separately. Other outer models could have trained on the reporting
fold, so that crossfit was not unbiased nested validation. These facts do not
prove that three proposed bugs account for the full CV/LB gap.

The attached 0.6026 cosine comparison is actually
`cosine_only.expanded.by_class["2"]` = 0.6025636874 over 495 novelty-Class-2
queries in the verified Stage4 metrics. It is not a measured synthetic-domain
subset. A novelty class or Enveda source name cannot by itself establish
synthetic chemistry. The actual NP_CLASS_2 cosine score is 0.07871474.

Stage5 uses the existing molecular splits and warm-started neural checkpoints.
For outer fold `f`, generate *both* outer-training and outer-validation features
with the single model that excluded `f` throughout its initialization chain.
The formula model and any learned calibrator also exclude `f`. Never use the
five-fold neural ensemble for outer validation. The ranker-training molecules
can be in-sample for that base model. This creates a feature distribution shift;
the report therefore does not call this nested stacking or a verified unbiased
estimate. No reporting-fold labels are used to fit/early-stop the tree or tune
the fixed guard thresholds.

1. Verify and archive actual weight/index hashes and exclusion receipts.
2. For each of five frozen outer contexts, reuse independent chemical caches,
   prepare current-view reference/catalog/seed masks, and produce fresh NN/CF
   scores. In each context the eligible outer-train NP molecules have all three
   counterfactual views; non-NP training molecules have Expanded only. Never
   copy NP2/NP3 Stage2/network scores from an unmasked view. A mask can remove
   a reference winner or a catalogue/derivation seed.
3. Write five private JSON context lists and a SHA-bound input manifest. A record
   is produced by `src.reranker.stage5_ranker.training_query(...)` only after its
   label-free pool is frozen. `np_eligibility_evidence` documents the actual NP
   subset; public-source names alone do not prove NP chemistry.
4. Run `scripts/evaluate_stage5.py`. Each outer context fits full LambdaRank and
   YetiRank plus LambdaRank without-forward and without-PubChem. These are cheap
   tree refits of the same matrices, **not 20 nested feature-extraction loops**.
   NP views each have weight `1/3` (one unit per molecule total); non-NP Expanded
   has weight `0.05`. Hyperparameters/rounds are fixed before outer scoring.
5. All 1,250 validation molecules remain in Expanded denominators and all 250 NP
   molecules remain in each NP denominator, even with empty pools or absent
   truth. Produce baseline/guard/forward/PubChem/LGBM/CatBoost comparisons,
   anonymous OOF CSV, per-fold and summed Top30 gain/split importance, and report.
6. Fit two cheap production trees on actual own-fold OOF features from all five
   folds. Production uses the existing five-fold neural ensemble and a fixed
   equal blend of per-query standardized LGBM/CatBoost scores. Disclose that
   this differs from the single-fold base-feature training distribution; CV
   does not directly measure that production shift. Do not retrain neural
   production models.
7. Independent runtime validates actual 24/400 molecules, archived artifacts,
   supported forward channels and offline assertions. This ranker evaluator
   does not certify remote GPU execution, dataset publishing or a Kaggle score.

`lib_guard` is a fixed user prior: exact-library entropy >=0.82 and current-view
Stage2 top1 raw-score margin >=0.10. It requires a live view/mask binding and
current allowed-reference hit audit. A denied reference row/key or candidate
cannot lock rank1. The runner-up comes from a SHA-bound complete current-view
Stage2 score table, including analog candidates outside the neural Top150. The
full-table digest is also stored in the feature record. A raw winner outside
the shortlist does not authorize protection of a different candidate. Missing proof
disables the guard; a copied best-hit/margin scalar cannot enable it. Thresholds
must not be selected against validation truth.

All scoring ablations share the generated top-K candidate shortlist. Removing
forward/PubChem features and refitting a tree does not remove their possible
role in pool construction; the report explicitly gives that scope. Absence of
an approved simulator is missingness, not a measured zero spectral similarity.
The three-class win condition and NN improvements are experimental goals. A
failed goal is reported, not turned into a success gate by tuning validation.
The NP mix 0.17/0.50/0.33 is the user's hypothesis, not verified hidden weights.

An input manifest (kept private, actual hashes supplied by the producer):

```json
{
  "format": "casmi26-stage5-outer-context-input-v1",
  "expected_molecules": 1250,
  "expected_np": 250,
  "ranker_rounds": 300,
  "lgbm_params": {"num_threads": 20},
  "catboost_params": {"thread_count": 20},
  "fit_production": true,
  "contexts": [
    {"fold": 0, "records": "features/outer_0.json", "sha256": "<actual bytes SHA-256>"},
    {"fold": 1, "records": "features/outer_1.json", "sha256": "<actual bytes SHA-256>"},
    {"fold": 2, "records": "features/outer_2.json", "sha256": "<actual bytes SHA-256>"},
    {"fold": 3, "records": "features/outer_3.json", "sha256": "<actual bytes SHA-256>"},
    {"fold": 4, "records": "features/outer_4.json", "sha256": "<actual bytes SHA-256>"}
  ]
}
```

```bash
python -m pip install lightgbm==4.6.0 catboost==1.2.8
python scripts/evaluate_stage5.py --manifest /private/stage5/cv_input.json --output /private/stage5/cv
python -m pytest tests/test_stage5_ranker.py tests/test_stage5_cv.py -q
```

The real context producer is `scripts/collect_stage5_contexts.py`. Its manifest
uses the Stage4 raw/metadata/identity-cache/CV/base-spectrum/catalog/embedding
paths, and each fold additionally declares its new Stage5 retriever checkpoint,
report and audit plus `retriever_parent_checkpoint`, `retriever_parent_report`,
`retriever_parent_audit`, and `retriever_parent_source_root`. All older warm-start
ancestors are declared in `initialization_checkpoints` as checkpoint/audit paths;
their actual SHA and same-fold exclusions are checked recursively. No omitted
ancestor can be replaced by a Boolean proof. Optional `external_libraries` are
the data module's reviewed source descriptors, appended to the verified base
index without confusing external rows with official training row IDs. PMID
features come from the new catalogue's actual row-aligned count/availability
arrays using the same provider as production; no global key lookup may restore
metadata for a denied NP3 row. An optional `tiered_audit` must be produced by a
separate actual full-asset byte audit before workers may use its bounded checks.

```bash
python scripts/collect_stage5_contexts.py --manifest /private/stage5/assets.json --output /private/stage5/smoke24 --development --smoke-molecules 24
python scripts/collect_stage5_contexts.py --manifest /private/stage5/assets.json --output /private/stage5/contexts
python scripts/evaluate_stage5.py --manifest /private/stage5/contexts/cv_input.json --output /private/stage5/cv
```

The 24-query selection retains the original folds and the complete 250-NP
global masks. It is development evidence, does not certify CV performance, and
does not fit production trees by default. A full run scores each reporting
fold's original 250 molecules, including 50 NP molecules in each of the three
views. Each complete context is SHA-bound and atomically written with the
feature-column order preserved. A resumed collector can reuse only an exact
matching context and its original actual execution receipt.

The evaluator requires fresh `stage5_features` inference records with exact
single-fold model/index bindings. An audit-only projection of retained Stage4
scores cannot train or score the new ranker. The evaluator validates declared
contracts; actual producer asset-byte receipts remain a separate release gate.
