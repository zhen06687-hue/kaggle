# R8 extensionless LICENSE supplement

Root observed a real development build failure because the frozen source
extractor omitted the extensionless project LICENSE. This does not imply a
model/CV failure. Preserve all failed v2 jobs and blocked terminal records.

The new standalone filesystem installer restores precisely one already
Git-tracked MIT notice from independently verified control-side Git bytes.
It does not alter the original sealed 347-member inventory or archive, any
scientific source, model, policy, tensor, score, CV output, cache or plan.
Do not describe the original sealed source as 348 members. It is the original
347 plus one explicitly identified external legal-file supplement.

Frozen installer: `install_stage5_r8_license_supplement_v1.py`
SHA `c45374cd4d5e64abbe2f23bc87229d1703552b8a4cab9b473af277939bc43ffd`.

Root's actual Git source receipt is independently pinned:

- commit `aaab373e0954f1ce80e5a987ef20f0e2db67dc8d`
- tracked path `casmi26/LICENSE`, regular Git mode100644
- Git blob `d501454ce33cb6bca92169218e62777435b0e7cf`
- 1085 bytes, SHA256 `b5f001e7a565f35d6f531f17748a31aed35f144b91439d9c17bc48140b94251f`
- actual Root Git verification JSON SHA256
  `20310c2410d1f33606d7507678acc20b992b8f8a74403d5491542a26dc39b5a7`

The installer invokes no Git, network, API, GPU, power or queue operations. It
recomputes the staged license's SHA256 and standard Git blob SHA1 itself, and
checks the actual Root-provided commit-to-blob verification receipt.

Root executes preflight first, using only actual uploaded bytes:

```bash
python -B UPLOADED_INSTALLER.py preflight \
  --staged-license /root/autodl-tmp/casmi26/stage5/source/supplements/license-git-aaab373e-v1/LICENSE \
  --git-provenance-receipt /root/autodl-tmp/casmi26/stage5/source/supplements/license-git-aaab373e-v1/git_source_actual.json \
  --git-provenance-sha256 20310c2410d1f33606d7507678acc20b992b8f8a74403d5491542a26dc39b5a7
```

Preflight full-hashes the original inventory99ec, archive d78c, all347 declared
source files and the license/Git provenance inputs. It refuses symlinked
ancestors/leaves, owner changes, changed bytes/sizes, an existing LICENSE,
and an existing independent one-shot receipt scope. It does not create files.

After actual preflight0, Root uses the same command with `install` in place of
`preflight`. It repeats every validation. Exclusive creation of
`S/provenance/r8-license-supplement-v1` is the independent phase lock. Intent
is durable before installation; LICENSE uses O_EXCL|O_NOFOLLOW, exact bytes,
mode0644, file fsync and source-directory fsync. It rehashes the installed
license and all original347 source files/inventory/archive afterward, requiring
their complete SHA and entity-stat snapshots to remain identical.

Success, only after actual execution, writes:
`S/provenance/r8-license-supplement-v1/installation_actual.json`.
Its source and Git evidence are pinned and it expressly disclaims CV/native400/
Kaggle/compliance completion. Any interrupted or partial phase is retained,
reports `FAILED_ROOT_RECONCILIATION_REQUIRED`, and cannot automatically retry,
resume, overwrite or roll back. Root must reconcile an incomplete phase.

Existing lawful bundle provenance is sufficient: Stage3's original allowlist
already contains LICENSE; Stage5 automatically measures and includes it as
`role: source`. The original reviewed source context already registers old
manifest79fb's `/files/0` as this exact1085-byte/SHA project-authored LICENSE.
An independent actual read-only resolver check accepted that existing source.
No unknown-source whitelist, new source registry exception or addition to the
26 measured scientific proof assets is needed. Keep the installation receipt
separate for the execution plan/collector audit trail. New runtime/formal v3
jobs must represent real new attempts; old failed v2 jobs stay immutable.

Fourteen local file-safety tests passed in1.57 seconds. They cover read-only
preflight, actual Git blob/receipt bytes, exact-leaf install, unchanged347/
inventory/archive, wrong source/stage/provenance, symlink refusal, no overwrite,
fsync failure and changed-source-after-install retaining a failed phase rather
than emitting success. These fixture runs are not an actual remote install.

A final directory-fsync failure can leave the candidate installation JSON and
a higher-precedence failure JSON together. Success requires actual installer
exit0, no failure receipt, and independent final file/SHA verification. The
receipt explicitly records both acceptance rules; existence of a success-shaped
JSON alone is insufficient. This failure boundary is tested.
