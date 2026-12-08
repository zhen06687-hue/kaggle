# Stage 5 actual-asset provenance gate

This gate reviews the actual inference asset roster and its recorded source
closure. It is not an independent legal certification, a claim of zero indirect
historical NIST influence, or a substitute for CV/offline400/Kaggle execution.
It must never manufacture `STAGE5_COMPLIANCE_AUDITED` for a planned bundle.

The subject must be an existing `stage5_bundle_manifest.json`, pinned by its
actual SHA. Every listed asset must exist, have the declared role/size/full SHA,
and receive an explicit reviewed provenance node. No unlisted inference files
or unclassified assets are admitted. During this one private release audit,
full actual asset bytes are hashed; this is not repeated at Kaggle startup.

The review JSON is an accountable audit input, pinned by its own SHA. Each
asset's provenance node is rooted in a permitted primary source, an exact
official-author checkpoint, an authored source inventory or a reviewed package
release. Self-produced models, catalogues, embeddings, reference indexes and
rankers additionally need producer receipts binding the output SHA and their
upstream data/code/parent nodes. Cycles, missing parent nodes, unknown origins,
participant-shared feature/weight bundles without this closure and direct
restricted/proprietary spectral assets fail closed. Finding the word `NIST`
inside source code, a host ruling or this audit is **not** a rejection criterion.

The actual three official forward weights must match the reviewed ICEBERG-MSG
generator/intensity and GLACIER-MSG SHA allowlist. The original author source
tree and MIT license must accompany them. The official host rulings are kept
as exact primary-receipt files, not merely a competitor's summary. The disclosed
historical collision-energy caveat remains visible.

MassBank shipping requirements are the actual ledger, notice, producer receipt
and closing attribution handoff. The gate checks their actual SHA/count binding
and source receipt links. Credits cover **7,013 accepted records**, while the
actual index has **6,706 usable spectra**; neither denominator substitutes for
the other. Attribution bytes are license/provenance assets, never ranker inputs.

The permitted source registry identifies official competition data, the reviewed
COCONUT/LOTUS/NPAtlas/ChEBI/MassSpecGym sources, the source-qualified Google
PubChem channel, public PubChem counts and filtered MassBank. Direct HMDB and
new external GNPS remain excluded unless a new explicit source review establishes
their permission and actually acquired snapshots. This project does not infer
permission from a public URL or classify a participant bundle by its filename.

To avoid a dev → native400 → formal proof cycle, the subject roster can include
an explicit list of **already existing** supplemental proof files, with their
future formal paths and actual hashes. No planned/nonexistent file qualifies.
The formal export may add only the compliance receipt itself to that audited
roster; a different science asset or an additional unknown model/data file
requires another review. A separate comparison checks the actual formal roster
against the audited roster plus that single proof.

The receipt contract is:

```json
{
  "status": "STAGE5_COMPLIANCE_AUDITED",
  "no_direct_proprietary_nist_assets": true,
  "host_allowed_msg_exception_verified": true,
  "indirect_ce_label_nist_history_disclosed": true,
  "absolute_zero_indirect_nist_claim": false,
  "approved_forward_models": ["iceberg", "glacier"],
  "actual_asset_roster_sha256": "ACTUAL_ROSTER_DIGEST",
  "subject_dev_manifest_sha256": "ACTUAL_EXISTING_MANIFEST_SHA",
  "asset_review_sha256": "ACTUAL_REVIEW_JSON_SHA",
  "scope": "actual asset-source closure; not independent legal certification"
}
```

Those booleans are emitted only after the concrete allowlist/source/lineage and
credits checks pass; they are not accepted as proof just because a review file
asserts them. The intended private output is
`S/provenance/compliance/stage5_compliance_actual.json`; the formal bundle stores
it as proof-role `provenance/stage5_compliance_actual.json`, referenced by
`evidence.compliance`. A missing actual bundle or incomplete review remains
blocked and does not create a success receipt.

## Executable review contract

`scripts/audit_stage5_asset_roster.py` is a separate release-time check; it does
not alter the frozen scientific runtime or generate a review by assuming that
unclassified files are permitted. Run it only after preparing and reviewing the
actual roster:

```bash
python scripts/audit_stage5_asset_roster.py \
  --bundle ACTUAL_DEV_BUNDLE --manifest-sha256 ACTUAL_DEV_MANIFEST_SHA \
  --review ACTUAL_REVIEW.json --review-sha256 ACTUAL_REVIEW_SHA \
  --output NEW_COMPLIANCE_RECEIPT.json
```

Failures return 78 and create no successful receipt. Existing output receipts
are never overwritten. The review format is `stage5-reviewed-asset-lineage-v1`
and requires `reviewer`, `reviewed_at_utc`, `source_registry`, `nodes`, `assets`,
`author_source_root`, `audit_document`, `massbank` and `scientific_disclosures`.
`author_source_root` is the actual bundle prefix of the complete original
author source. Its 118 `.py`/`.pyx` members must reproduce the known tree digest,
and its own `LICENSE` must reproduce the original MIT digest.

Each `assets` row has exactly the actual `path`, `role`, `size_bytes`, `sha256`
identity plus a `node` ID. Each provenance node has `id`, `kind`, `sha256`.
The supported kinds are:

- `reviewed_primary`: `source_id` in the explicit source registry. A registry
  entry specifies `family`, primary HTTPS URL, actual payload SHA, actual
  receipt artifact, `receipt_payload_sha_pointer`, permission basis, and actual
  license/host evidence artifacts. The registry is a recorded human source
  review, not an automatic claim that a URL grants permission.
- `authored_inventory_member`: `author` is `project_authored` or
  `coleygroup_pinned_author`; actual `inventory` artifact, `member_path`,
  `member_path_pointer`, `member_sha_pointer` bind the member bytes. The latter
  author additionally requires the pinned `author_commit` and an
  `archive_sha_pointer` binding the actually acquired author archive.
- `package_release`: original PyPI HTTPS `primary_url`, actual receipt and
  `output_sha_pointer`, plus actual license evidence. Torch/CUDA overwrite
  wheels remain forbidden.
- `official_forward_weight`: exact allowlisted checkpoint SHA and component,
  pinned `author_commit`, actual acquisition `receipt` and
  `output_sha_pointer`. Both ICEBERG files and GLACIER must be present under
  model roles; source-tree/license and original host-ruling files must ship.
- `self_produced`: actual producer `receipt`, `output_sha_pointer` and
  `parents` containing at least actual data and producer code. Each parent has
  `id`, `category` (`data`, `code`, `model`, `evidence`) and an
  `input_sha_pointer` into that actual producer receipt. A locally trained
  model's parent/own-data history is therefore an explicit graph, not a filename
  or an `approved: true` flag.
- `producer_metadata`: an actual JSON producer manifest/receipt's own byte SHA,
  with recorded data and code inputs. It is restricted to JSON metadata roles;
  it cannot approve a checkpoint, embedding or numeric membership array. A
  document cannot contain its own SHA, so this adapter checks the real file
  identity instead of inventing a self-referential field.
- `legacy_catalogue_derivation`: only the exact inherited catalogue manifest
  `03273644…ca92e`, its recorded outputs and known official clean-structure
  input. Every original data source must close, reproduction code must be
  preserved, and `original_execution_code_sha_recorded: false` remains explicit.
  The clean-input projection is restricted to the known `3876884c…fa7a` bytes,
  the original `e1d201f3…ef49c` reference-index receipt and their same recorded
  official clean-metadata SHA. It cannot approve new models or learned arrays.
- `historical_own_stage3_training`: only the ten exact previously recorded own
  Stage3 checkpoint digests, pinned by actual review `16dd3cdb…5ef14f`. The
  original archived wrapper, raw-train SHA, nonempty real optimizer/history,
  same-fold formula initialization, original archive/queue and eight preserved
  reproduction sources must agree. The original per-checkpoint execution-code
  digest is explicitly absent. This is a bounded review of known own training,
  not permission to classify an unknown participant weight by its path prefix.
- `historical_catalogue_physical_properties`: only the exact own original
  `5210a996…0406` property overlay, its original `93e232ef…09ee` audit summary,
  source catalogue and 102 recorded corrections. Preserved reproduction code
  accompanies it; the missing original per-output execution-code field is not
  invented. This cannot approve weights or learned arrays.
- `audit_evidence`: an actual producer receipt/output SHA and upstream
  evidence/source parents; this cannot approve model/data roles.

An evidence artifact is `{ "path": "ACTUAL_FILE", "sha256": "ACTUAL_SHA" }`,
optionally with `size_bytes`. Relative evidence paths resolve against the
review JSON's parent directory; absolute private paths are allowed as inputs
and are not exported to the public receipt. JSON pointers follow RFC 6901.
Every node must be reachable from an actual asset; cycles, unresolved parents,
producer input/output mismatches and role relabelling fail.

Original split receipts can join by recorded raw-byte or canonical-JSON SHA in
either direction: a primary output manifest may name the producer binding, or
an original producer handoff may name that output manifest's SHA. A shared
recorded-intermediate join is permitted only for the exact legacy official
clean-structure case above. No new model receives that historical exception.
Current read-only reconciliation of original plan, source guards, actual exit
and output report must call itself a current evidence join, never an original
training receipt. In particular, a supervisor's successful process exit is
distinct from a scientifically complete training report; both are checked when
available and neither original field is overwritten.

The pinned raw MassBank archive contains mixed record licenses. Its upstream
registry permission is `per_record_filter_required`, with
`whole_archive_permissive_license_claimed: false`; the raw archive cannot itself
be an inference asset. Only the actually filtered and credited derivatives may
enter the published roster. The source qualifier does not apply to another
unreviewed archive or act as a blanket license exception.

`massbank` maps `ledger`, `notice`, `receipt`, `handoff` to the four actual
bundle paths. Their bytes, original archive/ref, filter/accepted SHA bindings,
7,013 full eligible attribution rows, and separate 6,706 indexed denominator
are checked against the actual closing handoff. `audit_document` is a shipped
proof/provenance-role disclosure. The required `scientific_disclosures` are:

```json
{
  "historical_ce_label_nist_influence_not_excluded": true,
  "external_forward_pretraining_cv_identity_exclusion_not_proven": true,
  "reference_membership_overlap_is_not_exact_historical_training_overlap": true
}
```

Optional `supplemental_assets` rows add only **existing** proof/license files;
each has actual source path, future formal `path`, role, size and SHA. The
receipt exports `audited_assets` (full sorted path/role/size/SHA roster) and its
canonical digest. Formal packaging must compare its actual roster with this
audited list plus the compliance receipt itself; the release producer performs
its separate scientific CV/24/native400 gates. This script does not certify
their numerical correctness or claim they have already run.

The generic preparation and transport tools are also included in `scripts/`:

1. `package_stage5_source_context.py` copies only explicitly referenced,
   SHA-verified metadata and explicitly named method files into a bounded
   packet. Public raw-library location hints remain recorded without copying
   the raw libraries. Array, wheel and checkpoint payload extensions are
   rejected. The packet is a transport record, not a compliance decision.
2. `remap_stage5_source_context_packet.py` checks the pinned packet manifest,
   every evidence member and every method before writing a new context whose
   artifact paths point to the actual verified extracted files. It preserves
   each original receipt's bytes. A missing mapping or changed member blocks.
3. `prepare_stage5_actual_asset_review.py` consumes an **existing** development
   bundle, its pinned manifest and the completed source context. Explicit
   producer JSON pointers select actual output and parent digests. Unknown
   provenance blocks rather than assigning ownership from a filename. Its
   output still requires the independent roster gate above.

Each output location is new and exclusive. The context's reviewer/date fields
record the provenance review being performed; they are not user permission,
an independent legal opinion or evidence that a future bundle already exists.
Production publication still requires the actual release evidence and the
complete actual roster comparison.
