The source-review helper methods are preserved as the exact bytes used for
this Stage5 deployment snapshot. Their paths and SHA-256 values are listed in
`stage5_source_review_method_snapshot.json`. The private execution copies and
the frozen forward adapters were not changed by this public mirror.

Some release-specific helpers retain controller directory defaults and exact
historical source digests. Those defaults document the deployment where the
methods were used; they do not ship the referenced private files. Inspect each
helper's `--help` and provide the corresponding actual evidence locations to
reproduce its joins. Missing or changed evidence blocks processing. These
recorded source and output digests must not be replaced to make an unknown
asset appear approved.

The methods cover four stages:

- `prepare_inherited_source_registry_seed.py`,
  `prepare_forward_official_source_seed.py`,
  `verify_official_zip_training_member_bridge.py` and
  `verify_stage5_prior_wheel_primary_origin.py` verify original source,
  license, archive-member and package evidence. The PyPI verifier performs
  public metadata requests only when explicitly executed; its fixture tests
  use mocked responses.
- `prepare_known_stage3_training_source_review.py`,
  `prepare_stage5_source_context_seed.py`,
  `prepare_stage5_nn_producer_descriptors.py` and
  `prepare_stage5_membership_ppm_descriptors.py` join known actual records into
  typed source and producer descriptors. Historical gaps remain explicit.
- `assemble_stage5_science_context_descriptors.py`,
  `close_stage5_current_source_roots.py` and
  `freeze_stage5_current_source_context.py` assemble the bounded context;
  `package_stage5_source_context.py` and
  `remap_stage5_source_context_packet.py` transport verified metadata without
  changing original receipt bytes.
- `complete_stage5_actual_dev_source_context.py` reconciles the actual
  development roster, and `prepare_stage5_actual_asset_review.py` prepares
  its review. The separate `audit_stage5_asset_roster.py` gate checks the
  actual complete asset roster and provenance closure before emitting its
  compliance receipt. Preparation alone does not approve a release.

Seven associated test files use synthetic fixtures. Only their import paths
and repository roots were adapted for this public layout. Tests that read
actual private evidence were excluded; no runtime context, original receipt,
query/ground-truth table, log, credential, model or array payload accompanies
this code mirror. The fixture results do not claim that a remote evaluation,
native 400-molecule run, Kaggle submission or compliance gate has completed.
