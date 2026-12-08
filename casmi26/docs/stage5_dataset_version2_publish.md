# Actual-reference Dataset Version2 publication

This implementation is local. Root alone executes network operations. Future
formal6/READY hashes are not filled in by this delivery. Original CD2, helper49a,
operator606, old v1 journal, failed attempts, sources and inventory stay unchanged.

Frozen new files:

- `stage5_dataset_publish_v2_prepare.py`, 43823 bytes,
  SHA `b7a0ef5d6ab16c51cabed354000d54feecb96d18bcb52acd131a91098780b5cb`.
- `stage5_direct_dataset_version2_operator.py`, 24055 bytes,
  SHA `e1bbdddf7611e4625f610a352f8a875cbc2d60095d7143e0b5efbee4513d6a9c`.

The operator fixes a NEW work directory:
`S/runtime/stage5-dataset-version2-publish-r1`.
It reads original reference evidence from the existing v1 work
`S/runtime/stage5-dataset-publish-r1`, with explicit actual raw SHA pins for its
`inventory.json`, `publisher/publisher.json` and `prepared_inputs_private.json`.
No old journal or intent is rewritten. The old version was created but fails
exact layout verification because the platform expanded11 gzip members.

## Publication contract

Only private Dataset Version2 on existing base1 is permitted. A new publisher
transaction must declare mode version, expected_version2, expected_base_version1
and delete_old_versions false before the native write. The backend refuses
Create and any other base/version. CD2's original native Version method is used
unchanged, with no write retry. An ambiguous response only reconciles through
reads. An explicit native rejection fails and retains all evidence. There is
no automatic rollback, source deletion, second Version write, or token-refresh
re-upload. Root must review any rejected/expired reference.

Original already-uploaded blobs are candidates only when their exact relative
path, basename, byte length and SHA match the new inventory. Changed metadata
and all renamed opaque gzip members are uploaded through new blob sessions.
No filename override is assumed for old tokens. Counts are derived from the
actual intersection;379 is not hardcoded.

New preparation full-hashes every new source and records actual MD5 and entity
snapshots. Original source dev/inode/size/mtime must remain identical to its
preserved historical snapshot. Ctime differences are allowed only with a real
new same-inode hardlink alias, nlink>=2, unchanged new current entity, and the
new full-SHA/MD5 proof. Historical snapshots are never rewritten. Each explained
ctime change records both old/current ctime and the actual new alias. Original
sources lacking a suitable verified alias are freshly SHA-hashed; unexplained
ctime changes are rejected.

Import holds the new publisher lock. Original upload pending/confirmed
identity, token, request name/type/length, local SHA, MD5 and GCS protocol proof
must agree. Every imported original GCS session is actually re-probed for exact
size and MD5. Imported entries explicitly record imported_reference true and
newly_uploaded false, original evidence descriptors and historical transport
entity, plus actual new source entity and the fresh probe. Raw token/session
proofs remain only in the new private journal. No StartBlob or body PUT occurs
for an imported reference. A partial import can resume only explicitly, with
unchanged evidence; a complete immutable import receipt is not regenerated.

A separate fresh read produces
`original_v1_transformation_actual_safe.json`: old/server counts and byte totals,
missing/expanded paths, original compressed SHA/sizes, actual expanded sizes,
and old attempt exit projections. It contains no raw SDK envelope, token or
signed URL. Its actual SHA is bound into the immutable import receipt.

Consumed token reuse is not presumed accepted. Only real Version2 READY with
all exact new paths/sizes can establish production acceptance. Root separately
reported a successful tiny synthetic Version2 token-reuse test; that does not
constitute production READY or justify changing any old status.

## Root execution CLI

Upload both exact frozen new files privately. Fill only ACTUAL values after
formal6 succeeds. Keep the source root R8, existing reviewed SDK and private
0600 auth locations used by the original publisher; refresh the auth file with
the current authorized token if necessary without exposing it.

```bash
python -B NEW_OPERATOR.py launch \
  --bundle-root ACTUAL_FORMAL6_ROOT \
  --bundle-manifest-sha256 ACTUAL_FORMAL6_SHA \
  --helper NEW_HELPER.py \
  --operator-sha256 e1bbdddf7611e4625f610a352f8a875cbc2d60095d7143e0b5efbee4513d6a9c \
  --old-inventory-sha256 ACTUAL_V1_INVENTORY_RAW_SHA \
  --old-journal-sha256 ACTUAL_V1_PUBLISHER_JOURNAL_RAW_SHA \
  --old-prepared-sha256 ACTUAL_V1_PREPARED_RAW_SHA
```

The launcher returns immediately and creates one detached attempt; no API call
is made by launch itself. `status` is read-only. After a real failure, Root may
explicitly use `resume --intent-sha256 ACTUAL_ORIGINAL_NEW_INTENT_SHA`; it never
restarts automatically. A preexisting publication intent suppresses all upload
and native Version write repetition. Read-side HTTP499/5xx and network timeout
errors have at most3 attempts with10/20-second pacing. Inventory/size/schema
errors are never converted into transient network success.

While native metadata still exposes READY base1, the operator only waits and
reports observed version1. It does not call that Version2, weaken size checks
or replay the write. Actual version>2 or processing ERROR hard-fails. After the
native current version is genuinely2, the original exact READY verifier runs.

## Actual Version2 READY receipt

On real success:
`S/runtime/stage5-dataset-version2-publish-r1/ready/attempt-NNNNN.json`.

Format `casmi26-stage5-private-dataset-ready-receipt-v2` preserves all original
strong receipt fields: DATASET_READY_INVENTORY_VERIFIED, private true, actual
full paths/sizes, new formal manifest SHA, raw/canonical inventory SHA,
local full-SHA evidence, independent GCS size/MD5 and honest server_sha256 false.
It adds expected_base_version1, dataset_version2, delete_old_versions false,
original_v1_failure_and_journal_preserved true, original evidence descriptors,
actual imported-reference counts/bytes, actual newly-uploaded counts/bytes,
zero pending uploads, and token-reuse acceptance only after real READY.

New inventory format is `casmi26-stage5-stream-publisher-v2`. Controller_v3
must request `/2` and consume this v2 receipt; do not relabel it as v1.
Reference/raw publisher journals must never enter a small return or public
archive. Only safe projection/receipt/code and original evidence SHA descriptors
belong in the reporting closure.

24 tiny local tests passed in0.84 seconds with actual pinned CD2 and fake GCS.
They cover hardlink ctime, source/GCS cryptographic binding, exact-path reuse,
renamed-member exclusion, unique Version2/base1, explicit native rejection,
ambiguous response recovery, old-base waiting, mismatch hard-failure, bounded
read retry, durable intent, and original CD2/49a/606 byte preservation. No actual
network or production publication was executed by this child agent.
