# Historical Stage3 shard preservation audit

`scripts/preserve_legacy_stage3_shards_v1.py` is an exact public mirror of the
one-shot `stage5-legacy-shards-relief-v1` private operator. Its SHA-256 is
`46a70ba02d0419c77412b8fdc841efc3517facefbe5585e61a9342e29529cb69`.
It imports only the SHA-pinned standard-library safety primitives from
`scripts/preserve_legacy_stage3_vectors_v2.py`, whose SHA-256 is
`15f6f1342f9da1ad771f6fbbf75a8cc614fae5b0e8d6d03022030c23e3a3740f`.
The executing private files remain unchanged. Actual metadata snapshots,
receipts, configuration, logs, authentication material and keys stay outside Git.

The scope is exactly **390 `.npy` leaves in 65 committed historical shard
directories**, totaling **13,084,414,215 bytes** (about **12.186 GiB**). Each
directory has five `fold_0.npy` through `fold_4.npy` arrays and one
`fingerprints.npy`. The source is the historical
`release/fold_embeddings/shards` tree. The 65 `complete.json` files and the four
top-level manifest/binding/progress JSON files remain at their original paths
with their original bytes. No whole directory is moved. Current models,
optimizers, active caches, scientific sources, native runtime, scientific DAG
and GPU lock are outside the move allowlist.

The exact metadata snapshot is pinned to SHA-256
`daf975620d44741f4d719bbb6d744c703e51431aed054ad6ec6dd16d764452a1`.
The operator verifies contiguous committed row ranges, the old final manifest,
source binding, row-key/catalogue binding, all complete-file metadata and each
leaf's captured owner/device/inode/link count/size/times/mode. These physical
identifiers describe one reviewed instance snapshot. They are safety conditions
for this execution, not portable configuration for another instance.

`preflight` is strictly read-only and metadata-only: it checks the expected
payload SHA declarations without opening the `.npy` payloads. Its successful
receipt explicitly reports `source_array_payload_SHA_recomputed: false`.
Neither this preflight nor the fixture suite proves that the real payload
preservation has completed.

The actual one-shot worker performs full source payload hashing, EXCL stream
copying, file/directory fsync and independent target full readback for every
leaf. All **390 verified target copies**, per-leaf proofs and the combined
durable pre-switch proof must exist before the first source alias changes.
Physical device/inode checks exclude active file descriptors and mappings,
including mappings with closed descriptors. The full set is checked before
replacement and each leaf receives its own final FD/mapping barrier and exact
stat check. Targets and source payloads are revalidated immediately before each
atomic symlink replacement, directory fsync and full alias readback. Original
metadata is checked again between shard groups and at completion.

The standalone phase uses its own intent, locks, journal, heartbeat and terminal
receipts. It does not retry or resume an existing phase. An interruption keeps
verified target data, durable per-leaf evidence and any remaining original
leaves for explicit operator reconciliation; partial replacement is not success.
The target is the reviewed physical preservation mount, rather than an
automatically resolved or substituted symlink entry.

The historical builder's strict regular-file checks require restoring these
leaves from their verified preserved copies before a future historical resume.
Keeping unchanged `complete.json` and matching payload bytes does not make the
symlinked historical shard tree immediately executable by that builder.

Run the temporary-file fixtures from the project root:

```bash
python -m pytest -q tests/test_preserve_legacy_stage3_shards_v1.py \
  tests/test_verify_legacy_shards_preservation_v1.py
```

The real-snapshot schema check is optional and skips when its private input is
not supplied. To check an already-acquired private snapshot without copying it
into the repository:

```bash
CASMI26_PRIVATE_SHARDS_METADATA_SNAPSHOT=/path/to/private/snapshot.json \
  python -m pytest -q tests/test_preserve_legacy_stage3_shards_v1.py
```

That optional test reads metadata only. All other tests use tiny temporary
files, including a reduced shard layout, and cover metadata-only preflight,
all-targets-before-first-alias ordering, changed source identity, bad metadata
or payload SHA, closed-FD mappings, failed target fsync, partial alias failure
and read-only status. They do not launch the actual detached worker or access
remote services.

<!-- STAGE5_LEGACY_SHARDS_ACTUAL_BEGIN -->
Actual preservation **SUCCEEDED**: all **390 arrays / 65 shard directories /
13,084,414,215 bytes** were preserved and all aliases replaced after the durable
all-target proof. The original completed receipt commits to full payload and
alias SHA readbacks, unchanged original small metadata and the protected scope.
Its SHA-256 is
`33e0198404767ad5be1ee188df095b2074f6b32b92206b46a5a9ea10e6b58d7d`;
the pre-switch all-target proof is
`650167cbb75cd577edc4dd691c7104bc1472143b2158c4b4c4247d33775f661c`.

A separate supervised audit then **SUCCEEDED with supervisor exit 0 and child
return code 0**, finishing at **2026-12-07 22:12:01.975415 UTC**. It reconciled
all 390 exact aliases, unique target identities/stat records, per-leaf proofs
and the complete **1,173-event original journal**. It also rechecked original
small metadata and read the complete payloads of **six** selected arrays
(lexicographic first three and last three), totaling **157,353,216 bytes**.
Those six full SHA-256 checks passed. This is **not a second independent full
SHA scan of all 390 arrays**: the other payload SHA claims are reconciled from
the original preservation evidence. The actual independent audit receipt is
committed by SHA-256
`4da856d5b3f866615d1584c3f400b8b82863e9020cf1c643b0d4b5df38b560a5`;
its supervised exit receipt is
`3f66770e1e2258843550a24459052a12594a4ce943761d4337485fdb0ab32b33`.

The initial direct verification command reported a **RemoteError timeout** at
the 60-second terminal limit and its terminal process was cleaned up. That
attempt has no successful audit receipt and remains a timeout in the history.
Before starting the new supervised job, the executed launcher traversed process
command lines, asserted there was no matching active verifier and asserted the
new output path did not exist. Its successful launch receipt records execution
past those guards. No independent process snapshot JSON was collected; the
evidence is the pinned launcher source and its actual successful launch receipt,
plus the read-only observation that the audit output was absent. These source
and receipt SHA commitments are included in the public aggregate. The
successful supervised run does not reclassify the original attempt as success.

The audit observed **25,068,023,808 bytes available on the data volume** and
**197,326,430,208 bytes on the preservation volume**. Concurrent jobs were still
writing, so these are point-in-time free-space observations, not a measured net
space-release delta. They do not prove shutdown or billing cessation.

The public, deliberately limited aggregate is
[`storage_preservation_actual_summary.json`](../reports/stage5-20261207/storage_preservation_actual_summary.json).
It publishes selected counts, outcomes, times and SHA commitments. Raw private
proofs, array alias paths, inode identities, logs and credentials remain outside
Git. The preservation does not establish scientific CV completion or a new
competition score.
<!-- STAGE5_LEGACY_SHARDS_ACTUAL_END -->

## Independent verification source and limits

`scripts/verify_legacy_shards_preservation_v1.py` is an exact mirror of the
executed independent verifier, SHA-256
`8a86ff394820966c89f432ad23dcb9146d33ea75ed5903b2b03f4d9f95bc71c5`.
It requires the pinned original preservation and safety sources, validates the
original approved metadata snapshot and refuses an existing output directory.
It does not repair aliases, modify array payloads, launch scientific jobs, use
the GPU, stop jobs or call remote APIs. Its only writes are exact-byte copies
of the two small original proofs and a new audit receipt in a fresh private
small-return directory. The original evidence is preserved as written.

The independent verifier fixtures exercise complete identity/journal checking,
exact raw-byte copying, the six-payload read limit, changed aliases/stat facts,
mismatching per-leaf evidence, missing/reordered journal events, conflicting
terminal states, sampled SHA failures, symlinked evidence and refusal to
overwrite an existing output directory. All fixtures use small temporary files;
their passing results are distinct from the actual supervised audit evidence.
