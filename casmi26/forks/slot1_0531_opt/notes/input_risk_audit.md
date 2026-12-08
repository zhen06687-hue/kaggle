# Slot 1 input and validation-exposure audit

Scope: static inspection of the exact pulled Version 2 of
`zgs6666/casmi26-lb-0-531-neural-rank-1-swap`, source SHA-256
`ad960bf93b412612ed26d4d9cc3fe0e7945ca9265da386f5aa4a73706221609a`.
The supplied kernel metadata lists **23 datasets, one kernel source and one
competition source: 25 mounted inputs**. No Notebook code, checkpoint, pickle,
network/API request, or external command in that Notebook was executed by this
audit agent. Root subsequently supplied actual official metadata responses for
all 23 datasets; their nested `info.licenses` and descriptions are incorporated
below, without any additional external request by this agent. Lossless compression was decoded as data, with no `exec` or imports of
the decoded code.

This independent community-code fork does not inherit the self-developed
Stage 5 source audit. A public Kaggle attachment, a file SHA, and the original
Notebook's claim that assets are CC0 are different kinds of evidence. The
pulled source establishes what is read and some byte bindings; it does not
establish every underlying record's license, exact checkpoint training
membership, or ability to reproduce the original training run. Missing
evidence below means **unknown**, not a finding that an input is prohibited.

## Actual attachment roster

The role column describes explicit code usage when it can be resolved by the
source. Several upstream file lookups use recursive filename globs rather than
the dataset slug. For those files, final mount-to-owner attribution still needs
an actual mounted file inventory; the likely role inferred from a dataset name
is marked accordingly.

| # | Mounted input | Declared dataset license (actual metadata) | Role evidenced or indicated in the source | Evidence still needed / risk relevant to evaluation |
|---:|---|---|---|---|
| 1 | `samartalwar/casmi-2026-spectral-library-massbankharmonized` | `CC-BY-NC-SA-4.0` | Cell 17 Source B external spectral overlay, `spectra.parquet`; excludes `is_casmi_subset`, reads structures, masses and fragment peaks. | Record-level original source, attribution and licenses. `is_casmi_subset=False` alone does not establish license or exclusion of the local heldout identities. |
| 2 | `sanpier/casmi-spectrum-model-v1` | `apache-2.0` | Public spectrum-to-structure scorer bundle (`final_model.pt`) used by the neural-score layer; its exact mount attribution must be confirmed. | Model card/source, training IDs/splits and initialization lineage. An available inference module is not the full training proof. |
| 3 | `sanpier/catalogue-experiment-saner` | `CC0-1.0` | Actual metadata identifies a **120-labelled-query combiner/replay experiment**, not a general candidate catalogue. It includes candidate-score tables with gold flags; no direct read of those named tables was found in decoded runtime code. | Its declared 60/30/30 split is exploratory and the description explicitly says it is not leakage-free because public-model pretraining overlap is unknown. Do not use the 30-row test split to select a submission. Confirm no broad glob accidentally consumes its labelled replay assets. |
| 4 | `taeyangg4/casmi26-extlib-gnps-full` | `CC-BY-NC-SA-4.0` | Cell 17 Source A: `ext_meta.parquet`, `ext_mz.npy`, `ext_in.npy`, optional exact-mass table. | Source A drops NIST-labelled rows **only if** `source_library` exists. Missing provenance columns must not silently count as proof of NIST exclusion; verify record-level licenses and heldout identity removal. |
| 5 | `dmitriigluzdov/casmi26-fold-safe-fpnet` | `other` | Frozen engine requires `MODEL_INPUTS.json`, pins the SHA of `fpnet_fold0.pt`; other layers also load this checkpoint. | Actual description declares five identity-disjoint models, each excluding the panel NP identities, and provides split/training/audit artifacts. This improves documented provenance, but the actual exclusion manifests must match our queries; a single fold-0 checkpoint does not exclude every non-panel Stage 5 fold. |
| 6 | `taeyangg4/casmi26-fr3to25-clean` | `CC-BY-NC-SA-4.0` | Cell 19 pins `fragfeat.py`, `model.py` and `fr_model.pt`, reranks positions 3–25. | File identities are pinned, but training corpus/splits and upstream licenses are not established by these checks. |
| 7 | `dmitriigluzdov/casmi26-natural-product-knowledge-table` | `other` | Frozen engine explicitly locates `natural_products.parquet`; structural/NP evidence. | Primary source/license/aggregation recipe and per-record provenance; distinguish allowed candidate prior from an identity lookup that invalidates a particular NP-Class removal protocol. |
| 8 | `dmitriigluzdov/casmi26-natural-product-panel-benchmark` | `other` | Explicit `panel.parquet` mount; cell 32 compares newly inferred NP panel logits to `panel_logits.npz` when present. | This is a labelled development/diagnostic asset. Its membership and uses must be separated from heldout scoring; local NP results on the same panel are not an untouched test. No direct submission write from the logit-comparison diagnostic was found. |
| 9 | `dmitriigluzdov/casmi26-pubchem-popularity-prior` | `other` | Explicit `pc_*`/pool aligned priors: publication/synonym counts, source mask, NP membership, LOTUS references and `pubchemlite_annotations.parquet`. | Primary provenance and alignment recipe for each array, record eligibility and which statistics include local validation identities. Prior values are not validation labels, but NP-Class masks must be reapplied consistently. |
| 10 | `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets` | `CC-BY-NC-SA-4.0` | Frozen engine explicitly locates `ATTRIBUTION.md`; model/code file manifest is verified in the engine. | Read the actual attribution/license/source files and model training audit. A manifest proves those particular bytes, not the legality or split membership of their original training data. |
| 11 | `jnliang/casmi26-scorer-v10-fwdfrag` | `CC0-1.0` | Cell 36 imports `v10_fwdfrag_kit`; uses `final_v10_fwdfrag.pt` and optionally `best_validation_v10_fwdfrag.pt` as a two-checkpoint mixture. | Exact train and model-selection IDs for both checkpoints, source/license and weight lineage. A validation-selected checkpoint may have seen the proposed local validation identities during selection. |
| 12 | `jnliang/casmi26-scorer-v11-isomercross` | `CC0-1.0` | Cell 36 imports `v11_isomer_crossphys_kit`; combines best-validation and final checkpoints at 0.60/0.40 when both exist. | Same training/selection-exposure uncertainty as V10; multi-spectrum packing also changes the observation distribution. |
| 13 | `bgunshui/casmi26-scorer-v2-model` | `unknown` | Cell 33 VT neural mixture includes its `final_model.pt` at weight 0.125. | Exact training/model card, source license and split membership. |
| 14 | `jnliang/casmi26-scorer-v7-crossphys` | `CC0-1.0` | Cell 36 loads `final_crossphys.pt` / `v7_crossphys_kit`; one of the four negative/ICE-blind members. | Source and actual checkpoint training/selection audit. |
| 15 | `jnliang/casmi26-scorer-v7-xinst` | `CC0-1.0` | Cell 36 loads the shared physics/graph feature kits and a `v7_g_xinst_final/final_model.pt` bundle. | Source/license, exact lineage and which parts are feature code versus trained weights. |
| 16 | `ishankarnick/casmi-scorer-x1full` | `CC-BY-NC-SA-4.0` | Cell 33 VT neural mixture includes its `final_model.pt` at 0.375. | Actual description explicitly states **210 epochs on all competition train identities**. Thus a local evaluation using those identities has declared checkpoint training exposure while this VT term remains enabled (current weight 0.375). This is a concrete limitation, not merely inference from the name. |
| 17 | `ishankarnick/casmi26-vt0` | `CC-BY-NC-SA-4.0` | Virtual single-step candidate tier (`vt_tfmask.npy` and aligned structure/mass arrays); some shipped VT source is embedded in cell 33. | Actual metadata declares 47.7M derivatives of a 710,701-structure train/COCONUT/LOTUS pool using 45 public transforms, with build-code links. Verify code and row alignment; preserve component terms and apply the NP-Class parent/identity removal policy. |
| 18 | `ishankarnick/casmi26-vtlp` | `CC-BY-NC-SA-4.0` | Cell 33 uses `vt_lp_e1.npy` at `W_LP=0.25`; embedded source calls this a learned log-odds prior for a row being a real structure. | Actual description declares pool leave-one-out training, transform/parent/descriptors, and a mean of a boosted model plus three MLP seeds; it links `ishankarnick/casmi26-vt-training-code`. Read that actual code and row audit before treating the array as reproduced; it is no longer fair to call it a table with no declared source code. |
| 19 | `ishankarnick/casmi26-vtpid` | `CC-BY-NC-SA-4.0` | `vt_pid.npy` links virtual rows to candidate-pool parent IDs for parent-spectrum evidence. | Metadata links the actual `export_pid.py` build script and states that 98.9% of rows have one parent. Verify the mapping and identity exclusion; cell 33 joins `pool_meta.train_sid` to `train_structs.inchikey14` then reads spectra from competition `train.parquet`. |
| 20 | `ahmedberatozer/casmi26-glacier` | `other` | GLACIER forward-spectra scoring, H1N1 handling; cell 36 loads `gl_runner.py` / `gl_fuse`. | Confirm the *actual mounted checkpoint* is the allowed MSG variant, not a different NIST variant, and preserve upstream notices. Existing Stage 5 MSG evidence cannot automatically identify this separate package. |
| 21 | `ahmedberatozer/casmi26-iceberg` | `other` | ICEBERG forward scoring and simulator environment; cell 36 loads `fuse.py`. | Same exact-variant and notice requirements as GLACIER. Code can be MIT while a particular checkpoint has separate provenance. |
| 22 | `jnliang/casmi26-scorer-v9-fwdfrag` | `CC0-1.0` | Cell 36 loads `final_v9_fwdfrag.pt` / `v9_fwdfrag_kit`; member of positive and negative mixtures. | Exact training/selection audit, upstream sources and licensing. |
| 23 | `metric/rdkit-2026-3-3-wheel` | `unknown` | Official-scoring RDKit `2026.03.3` wheel; engine asserts version after offline installation. | Actual wheel SHA/platform tags and license notice. The simulator's separate `2025.3.6` compatibility environment must not replace the official final canonicalizer. |
| 24 | Kernel `popwenman/casmi26-scorer-train-v80` | `Not supplied by dataset metadata` | Cell 9 prefers its retrained `final_model.pt` bundle; a secondary spectrum encoder is mixed with the public bundle. | Kernel-version/output binding, training code, input licenses and exact training IDs. The source searches for a checkpoint by filename, so the chosen mounted path should be recorded. |
| 25 | Competition `enveda-CASMI26-molecule-id-mass-spectra` | `Not supplied by dataset metadata` | Official test/sample input and the labelled `train.parquet` reference/fit source for many stages. | Allowed for competition inference, but direct use of heldout training spectra or re-fitting on their labels invalidates a local validation estimate. An evaluation-specific filtered train view is mandatory. |

## Embedded assets and local-validation leakage

Cell 31 statically contains five reproducibility assets: four Python source
files (`analog_core.py`, `analog_fpnet.py`, `analog_gen.py`,
`frag_rescore.py`) and the 300-tree, 19-feature LightGBM LambdaRank model
`analog_ranker3.txt` (1,057,693 bytes). No 400-row test prediction table or
explicit official train/validation truth table was found in that payload.
This is not a whole-Notebook proof that no input anywhere contains such a
table. See the separate embedded-payload static audit for file hashes and
call paths.

The following **actual code paths** prevent a naïve replacement of test rows
with training NP rows from being a leakage-free local evaluation:

1. Cell 32 calls `ac.library_from_parquet(COMP / 'train.parquet')`. The embedded
   helper's default exclusion is `enveda-180`; it does not remove all current
   heldout InChIKey14 identities, and does not generally exclude
   `enveda-np-examples`. Those heldout spectra can therefore enter both direct
   matching and analog neighbours.
2. The frozen primary engine builds its spectral cache from competition
   `train.parquet`; the known-structure/candidate table also includes training
   structures. The complete reference view and NP-Class masks must be rebuilt
   per fold, not just the final analog library.
3. Cell 33's VT parent-spectrum path joins `pool_meta.pid → train_sid →
   train_structs.inchikey14`, reads parent spectra from `PS['train']` (the same
   competition train file), and creates consensus evidence. This path needs
   the same identity exclusions, including parent-dependent views.
4. The DL1 network anchors, UNIQ reference matching, APRIOR adduct model and
   NPX training/lookup paths also read competition train. Query replacement
   without a filtered train view can expose spectra or labels through those
   paths, even if a final-layer score is called OOF.
5. The community checkpoint membership is not uniformly known. In particular,
   the actual X1Full metadata explicitly declares training on **all** competition
   train identities. Other scorer/FRNet/V80/route/analog exact membership is not
   established by the pulled Notebook. FPNet metadata separately declares its
   panel exclusion and per-fold audits, which require matching to the actual
   chosen queries and checkpoint.
   Corresponding-fold Stage 5 models exclude their own heldout identities; that
   fact does not repair unknown exposure in these other pretrained channels.
   In particular, V10/V11 use best-validation checkpoints as well as final
   checkpoints.

Accordingly, local results can be described as **reference/query identity
excluded, with historical community-checkpoint exposure unverified** only
after all relevant train-view paths and Class masks are fixed. They cannot be
described as fully unseen or strict nested CV merely because fusion weights
are fitted using other folds. Do not force a 3–12% output difference or treat
that range as evidence of correctness.

## Stage 5 diversity and external pretraining limits

Our five NN models are self-developed spectrum/graph retrievers and the five
CF models are the implementation's FormulaNet models; these are not newly
obtained DreaMS or official MIST-CF pretrained weights. They share portions
of the official training data with community methods, and our Stage 5 NN
training warm-starts our Stage 4 models. Different architecture, seed or
data mixture does not establish independent training data or quantified
orthogonal predictive errors. The latter needs paired heldout error analysis.

The independently verified Stage 5 report records reference-set overlap for
250 NP validation identities: 236 in whole MSG1.5, 215 in its source train,
226 in source train-or-validation, and 204 in the known-CE/author-labels
whole reference cohort. Only 14 whole-MSG-unseen and 46 author-label-unseen
identities remain. These sets overlap; they are public reference memberships,
not exact historical checkpoint training/selection memberships. Host permission
for MSG ICEBERG/GLACIER is an eligibility ruling, not a certificate of zero
historical auxiliary NIST influence or of unseen validation identities. The
Stage 5 report already discloses these limits, and a new fork should retain
them rather than relabel the same NP rows as wholly independent.

## Smallest useful metadata follow-up for Root

Root has already supplied actual metadata for all 23 datasets. The original
header's “all CC0” claim is contradicted by those declarations: **8 NC-SA,
6 CC0, 6 other, 2 unknown, 1 Apache-2.0**. This is not itself a competition
ineligibility conclusion. The NC/SA/attribution and upstream per-record terms
must remain visible, and no all-input commercial-use or zero-NIST guarantee
is made. `unknown` in the V2-model and RDKit-wheel declarations is an actual
metadata value, whereas `other` for FPNet/NP tables/simulators has explanatory
terms in their descriptions. The API response contains no dataset version
identifier, so it does **not** pin the original mounted versions.

See `input_metadata_actual_summary.json` for the safe extracted fields and
source-response SHA bindings. Further useful reads, without downloading the
large models or arrays:

1. Pinned version identifiers for each of the 23 datasets,
   plus the attached V80 kernel version/output identifier. Preserve the
   baseline's selected versions rather than silently upgrading them.
2. Small README/LICENSE/ATTRIBUTION/MODEL_INPUTS/MANIFEST/model-card files where
   present, including published source URL/commit and training/split manifests.
   Metadata's dataset license is only a declaration, not record-level proof.
3. For GNPS/MassBank, metadata schema plus a source/license count summary and
   the presence of `source_library`; for panel, its membership and diagnostic
   purpose; for VTLP/VT0/VTPID, generation/training and aligned-row provenance.
   Retrieve counts and hashes rather than a full multi-GB copy to the control
   container.
4. During the authorized Kaggle run, record each resolved helper/checkpoint
   path, SHA, originating input version, and actual GPU/runtime receipt. Many
   recursive globs select the shortest matching path; a new Stage 5 mount must
   not accidentally shadow an upstream filename.

Priority reductions to **measure**, not assumed improvements: (A) disable the
Source A/B external overlay and compare it with a separately source-verified
spectral channel; (B) set the VT learned prior weight to zero while retaining
the aligned candidate tier, then compare with the Stage 5 score channel. The
source proves where these switches act, but no ablation runtime or score was
measured in this static audit. Deleting a dataset outright can break shared
glob-discovered dependencies, so dependency resolution precedes such an
experiment. Adding Stage 5 Top-K scores does not by itself replace a spectral
library or reconstruct a learned route table.

## Follow-up: actual runtime source and row binding

Root subsequently retrieved the small mounted runtime sources read-only. Both
the V3 and V4b `casmi/build.py` files have SHA-256
`86776c14e237dc64dbf965d9bc200cc670dc7226bf946938380729d7e80c56f8`;
their Library source has SHA-256
`21ee24dee9f39123da518fb17802a394e6dc46b147d5dbdf276210b60185f831`.
This resolves an important concern without assuming how the files work:

- `build_spec_cache` explicitly creates a dictionary from the **original**
  `train_structs.inchikey14 → sid`, then maps each reference row's raw identity
  through that dictionary. It does not assign SIDs by the filtered raw-row
  position. Therefore removing raw reference rows does not itself shift SIDs,
  provided the original structure/FP/pool tables remain intact.
- Library and Engine subsequently index structure and fingerprint arrays by
  those SIDs. The original builder fills unmapped keys with `-1`, while Library
  directly indexes arrays with that result. A new reference view must reject
  unmapped SIDs before Library construction, because NumPy `[-1]` silently
  selects the final structure. It must also verify original dense structure-row
  ordering, FP row count, pool SID range and the actual cache SID sequence.
- VT separately joins explicit `pool_meta.train_sid → train_structs.sid →
  inchikey14` before scanning reference rows by key. That actual source likewise
  does not interpret the filtered raw-row offset as the original SID. Its
  nullable/unmapped pool parents are explicitly excluded by the upstream
  `notna()` / `>=0` checks.

The isolated `reference_masking.py` helper checks these actual files and masks
external references while preserving original tuples and peak-array indices.
The 751-row/469-key external extension is fully verified against its original
checks before its metadata/peaks/key arrays are filtered together. A runtime
closure requires all five reference/SID events, consistent metric/denial
bindings, current file SHAs and agreement between masked extension counts and
the materialized cache; missing evidence returns BLOCKED. Its small tests use
temporary actual Parquet/NumPy files, not actual model evaluation data.
Passing those tests or building a Notebook does not assert that any Kaggle
reference closure or scientific comparison has already executed.

Root also supplied the mounted GLACIER fusion source, SHA-256
`ea390f5f29705c015f39c509cc2b86e6a360d0bb90db61c87c507068f38ae58e`.
It normalizes **within each formula group** with sample standard deviation,
then adds `z(rank_prior) + sum(weight × z(model))`. Consequently, shrinking all
baseline model weights while adding a constant score channel can alter rankings
relative to the fixed rank prior, despite the new channel having no same-formula
information. A constant channel can also affect its tie-grid activation count.
Fusion must therefore preserve the original channels/weights for each
uninformative formula group, not merely detect whether scores vary somewhere
in the entire candidate list. This source review was passed to the hook owner;
the outcome still requires the actual cached baseline replay and paired scores.
