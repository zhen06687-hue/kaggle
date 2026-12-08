# Stage 5 metadata lineage recovery

The recovery scripts change provenance metadata, preserving the measured
development roster, original receipts, model weights and numerical code.
Historical failed audit jobs remain failed; subsequent candidates use fresh
contexts and output directories.

`prepare_stage5_three_metadata_lineage.py` registers three specific existing
assets omitted from the original source context: the pinned author's
`pyproject.toml` and `requirements.txt`, and the original reference-key export
receipt. The two foreign files retain their actual author, archive, commit and
MIT provenance. A separate inventory identifies the real reference-key producer
`prepare_stage5_runtime_inputs_remote.py`; this records the existing producer
and does not rerun it or claim a new reference array.

That script also corrects two Stage 1 parent types through an explicit narrow
override, preserving the original descriptor and all original parent SHAs.
Its earlier three-asset, 89-node lineage check covered only those assets and
their parents; it did not establish approval for the entire deployment.

`prepare_stage5_three_metadata_lineage_v2.py` starts from the unexpanded template
and adds five further narrow overrides for the original CF reconciliations.
The full failed-context diagnostic found 90 incorrectly typed edges: each fold's
18 fixed documentation, configuration, notebook and dependency guard references
had been labelled as producer execution code. Each correction keeps all 155
original guarded SHAs, retaining 137 executable-source guards as code and
classifying those exact 18 guarded references as evidence for that producer.
The notebook classification concerns its role in those CF guard records; it is
not a general claim that notebooks contain no code. Raw-data and parent-model
inputs remain unchanged.

The new descriptors use explicit priority 39 over the preserved priority-40
descriptors. Exact receipt pins, full guard-map digests, member identities and
precise JSON pointers prevent a generic unknown-source exemption. No training,
CV, native400 inference or checkpoint rehash is performed by these generators.

`run_stage5_full_lineage_preflight.py` invokes the unchanged finalizer, review
builder and independent gate against a candidate context in a fresh preflight
directory. It checks the full 388-asset roster: 385 measured development assets
plus three actual native400 proofs. It requires the existing supervisor and
inherited lock, records real child exits, and preserves the original formal plan
and failed audit records. A local contract test or successful context generation
is not a full preflight result. Formal release requires the actual complete
preflight and subsequent formal audit to succeed.

The public scripts are exact copies of the reviewed private execution sources.
Deployment still requires private, pinned plans and evidence. Optional public
CF contract tests use `CASMI26_STAGE5_CF_TYPING_EVIDENCE_ROOT` to locate actual
private metadata; those receipt and plan payloads are not published here.

The first full-preflight runner failed before starting an audit child because
its subprocess observer exposed `run` without forwarding `DEVNULL`.
`run_stage5_full_lineage_preflight_v2.py` preserves the original runner and uses
a transparent attribute proxy, wrapping only `run`. Its regression tests invoke
the actual stock operator with real exit-0, exit-1 and exit-78 child processes,
including DEVNULL and PIPE/STDOUT behavior. This fixes instrumentation; it does
not itself establish that the full independent audit passed.
