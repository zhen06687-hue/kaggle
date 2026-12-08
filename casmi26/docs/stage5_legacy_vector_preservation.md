# Stage5 historical vector preservation audit

`scripts/preserve_legacy_stage3_vectors_v1.py` is an exact public mirror of the
one-shot private operator used for `stage5-legacy-vector-relief-v1`. Its SHA-256
is `13f015a0e4dfe2a19c9f716b254c5a09d2d5c16e7cd1a68591a1f90bc6a3d490`.
The executing private source remains unchanged. Receipts, configuration,
operator logs, authentication material and private keys are kept outside Git.

The fixed filesystem devices, owner, physical inodes and source paths describe
one reviewed instance snapshot. They are intentional safety conditions rather
than portable configuration. This mirror records that execution for review;
another instance or another attempt requires a separately reviewed operator and
fresh phase. There is no automatic retry or resume of an existing intent.

The allowlist contains only the historical Stage3 Fold 3 and Fold 4 learned
embedding leaf files. Each has two known hardlink aliases and one unique
2,165,921,408-byte entity. The intended preservation amount is 4,331,842,816
bytes (about 4.034 GiB). Current Stage5/Stage4 indexes, initialization checkpoint
ancestors, optimizers, active caches, the native Python runtime, scientific
sources and execution plans remain outside this move allowlist. The original
embedding manifests retain their exact bytes and SHA.

For each entity, the operator verifies source identity, ownership, link count
and full SHA; copies once to an EXCL-created private target; fsyncs the file and
directories; and independently reads the full target back. Both verified target
proofs and the combined pre-switch receipt become durable before either source
alias changes. Immediately before replacement, physical device/inode checks
scan every visible process's file descriptors and mappings, including mappings
whose descriptor is already closed. Incomplete process visibility blocks the
operation. Each alias then changes through an atomic symlink replacement,
directory fsync and full readback, with the expected remaining hardlink count
checked between replacements.

The control directory contains a launch intent, independent locks, append-only
journal, heartbeat and terminal receipt. A target fsync or validation failure
keeps the source aliases; a later interruption preserves verified target copies
and per-alias evidence for explicit operator reconciliation. Read-only `status`
also distinguishes a stale process from a running worker. A launch receipt is
not a preservation success receipt.

Historical Stage3 consumers that require regular files need restoration before
a future rerun: copy one verified preserved entity back to the original
filesystem, recreate the second hardlink, and run the original full-SHA checks.
Preserved byte identity does not imply that a historical no-symlink bundle is
immediately executable.

Run the local safety fixtures from the project root:

```bash
python -m pytest -q tests/test_preserve_legacy_stage3_vectors_v1.py
```

The 13 tests use tiny temporary files and simulated filesystem identifiers.
They cover physical mmap matching, changed inode/link counts, source/manifest/
target SHA errors, failed target fsync, failure after one alias replacement,
durable failed status, rejected re-entry and read-only interruption reporting.
They execute neither the real migration nor a remote launcher and do not prove
the production network filesystem's behavior.

<!-- STAGE5_LEGACY_RELIEF_ACTUAL_BEGIN -->
Actual v1 result reported by the operator: `FAILED_ROOT_RECONCILIATION_REQUIRED`
with `symlink_in_approved_physical_path`; `aliases_replaced` was empty. This is
a real failed attempt, retained with its original source and private evidence.
No preservation completion or disk-space increase is claimed for v1.

The physical-path diagnostic established that `/root/autodl-fs` is a symlink to
`../../autodl-fs/data`; the verified physical mount is `/autodl-fs/data`. The
independent v2 mirror, `scripts/preserve_legacy_stage3_vectors_v2.py`, has SHA-256
`15f6f1342f9da1ad771f6fbbf75a8cc614fae5b0e8d6d03022030c23e3a3740f`.
Its only execution-source changes are a new `stage5-legacy-vector-relief-v2`
phase and the fixed physical target parent
`/autodl-fs/data/casmi26-preserved`. Source and target ancestor symlink checks
remain strict; there is no automatic resolve fallback or v1 retry.

The v2 fixture suite adds the diagnosed symlink mount entry and explicitly safe
canonical directory case (14 local tests). The actual v2 preservation completed
successfully. Independent verification recorded at `2026-12-07T20:39:12Z`
returned `INDEPENDENT_LEGACY_VECTOR_PRESERVATION_VERIFIED`: both target files'
full SHA values were independently recomputed, all four original aliases
resolved to the corresponding preserved inode, and the original and current
manifest SHA values remained unchanged. Current scientific assets were
unchanged.

The independently verified preserved amount is **4,331,842,816 bytes** (about
**4.034 GiB**). No exact net free-disk-space change is attributed to this
operation because concurrent scientific cache writes continued. The passing
local fixtures remain separate from this actual preservation verification.
<!-- STAGE5_LEGACY_RELIEF_ACTUAL_END -->
