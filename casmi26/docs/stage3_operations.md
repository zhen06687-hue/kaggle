# Stage3 private asset return

The public operator scripts contain code only. Their credentials, controller
session, signed upload URLs, tokens, receipt nonces, HMAC keys, execution reports,
models, logs, query identifiers and predictions remain in private runtime
storage. None belongs in Git. Tests use temporary files, fake transports and
synthetic credential strings; they perform no real operations.

These scripts do not change the trained scientific implementation, sign the
asset-return ACK, modify a job queue, submit to Kaggle, or shut down a machine.
They complement the independent guardian and its existing signed return gate.

## Receive the real deployment ZIP

`scripts/receive_stage3_assets.py` defaults to a plan. A real receiver must use
`--execute`. Its project root resolves from the script's repository location;
all session/credential/output paths can be supplied explicitly. The generic
defaults point to private runtime storage rather than a particular run.

For example, set `STAGE3_SESSION_REPORT` privately to the actual controller
session report path and `STAGE3_RUN_ID` to this run's actual receipt-bound ID.
Supply both explicitly; the example does not select a run on its own:

```sh
python scripts/receive_stage3_assets.py \
  --project-root /path/to/casmi26 \
  --session "$STAGE3_SESSION_REPORT" \
  --env-file /private/autodl/environment.json \
  --output /private/stage3/returned-assets \
  --pid-file /private/stage3/receiver.pid \
  --report /private/stage3/receiver-report.json \
  --run-id "$STAGE3_RUN_ID" --execute
```

Credentials are read only at execution time from the specified owner-only
environment JSON. They are never embedded in the code or printed. The receiver
waits for the same live controller session's successful `release-package`
phase, verifies the real remote ZIP against its wrapper, and downloads it through
the authenticated bounded parallel Range downloader. Changed, failed or replaced
controller sessions stop the operation.

Use a dedicated output directory for this single deployment ZIP and its resume
sidecars; keep other full-sized ZIP copies elsewhere. The ZIP stays in that
directory. Disk budgeting counts an existing
verified ZIP or allocated resumable partial and requires the remaining space
plus a margin; it does not allocate a second full-sized archive. The downloader
verifies resumed segment hashes, exact byte count and the whole ZIP SHA-256
before atomic publication. The receiver checks the stored ZIP's bounded central
directory, safe member paths, manifest and file inventory **without extracting
it**. An existing mismatched final ZIP is preserved for review and is not
overwritten. No inference or candidate processing occurs in this receiver.

`ZIP_RETURN_VERIFIED_AWAITING_LOG_RETURN` means the actual ZIP is on Cloud and
the controller's `offline-400` phase completed successfully. It expressly means
that log return still needs verification. It does not authorize an ACK or claim
that the guardian has shut down the provider instance.

## Collect the actual private logs and evidence

`scripts/collect_stage3_private_logs.py` is a standalone stdlib script for the
remote host. Copy the script there and run it only after both actual exit files
are stable zero: `runtime/session/offline-400.pid.exit` and
`runtime/session/stage3-full-evaluation-gpu.pid.exit`.

```sh
python collect_stage3_private_logs.py \
  --root /root/autodl-tmp/casmi26 \
  --output /root/autodl-tmp/casmi26/release/private_logs_snapshot.tar.gz
```

This writes a create-once mode-0600 tar and adjacent `.manifest.json`, with an
embedded per-file SHA-256/size manifest. It collects the requested runtime/model/
OOF worker logs, actual OOF CSV/results/protocol/receipts, formula summary and
training audits/progress, the actual offline-400 inference report and complete
guard proof, `submission.csv`, bundle manifest and runtime-archive wrapper.
Only the exact optional GPU runtime report is added if present. Active
`assets-return-gate.log` and `archive-final.log` are excluded for their separate
final return. Raw training data, feature caches, weights, shell commands and
credential/configuration files are not selected.

Sources must be owned regular files inside the selected root without symlinks,
at most 1 GiB each and 2 GiB in total. Device/inode, byte count, mtime and ctime
must remain unchanged during collection; the whole selected set is checked
again before publication. An existing complete snapshot is reverified in full
and reused only while its source set is unchanged. Failures never overwrite a
completed archive. Stdout contains only status, counts, byte totals and archive
SHA-256/size.

The snapshot is explicitly marked `private_only`, with purpose
`cloud_private_verification`. Its real 400-query CSV contains private candidates
and is only for Cloud-side integrity checking and comparison. **It is not a
Kaggle Dataset input and cannot replace fresh Kaggle inference.** The code does
not publish or submit that CSV.

After the real snapshot reaches Cloud, verify it locally without extracting:

```sh
python scripts/verify_stage3_private_log_return.py \
  --archive "$PRIVATE_LOG_TAR" \
  --expected-sha256 "$AUTHENTICATED_COLLECTOR_SHA256" \
  --expected-bytes "$AUTHENTICATED_COLLECTOR_BYTES" \
  --manifest "$PRIVATE_LOG_MANIFEST" --report "$FRESH_PRIVATE_VERIFICATION_REPORT"
```

The expected hash and size must come from the authenticated collector summary,
not from the unverified downloaded file itself. This verifier checks the actual
Cloud tar, every member hash, the collector allowlist, private-use flags and both
archived zero exits. It needs no remote source tree and honestly records
`source_live_revalidated: false`. It never connects, extracts, signs an ACK,
changes a queue or performs shutdown. A missing or failed release remains a
failure; prepared verification code is not evidence of a successful real run.

## ACK and shutdown ordering

Return the real deployment ZIP **and** the private log/evidence snapshot to
Cloud first. Independently verify their actual local hashes and byte counts,
the per-file manifests, and the matching live run. Only then may the authorized
control plane sign the existing six-field asset-return receipt with its private
nonce/HMAC material. Neither script signs it.

The asset gate's `receipt_nonce` is a secret HMAC key. The archive/watchdog
correlation nonce has a different role and must use an independent value. Load
the signing key only from the current private gate config. Keep raw archive
manifests, configs and ACKs private; publish only reviewed receipt projections
such as verified status, hashes, byte counts and honest protocol facts. The
six-field ACK binds the deployment ZIP; successful private-log verification is
an additional mandatory control-plane precondition, not an extra ACK field.

The independent guardian consumes the valid ACK and finishes its archive return.
**Every future AutoDL shutdown requires separate user approval.** Receipt
acceptance, `finish=true`, successful work, failures and interruptions do not
authorize power-off. The recovery controller must remain in
`shutdown_pending_approval` until that distinct approval exists, including on
its fallback paths. Keep provider power/billing confirmation
separate from mere connection loss. Missing logs, retained partials, uploaded
staging tokens, or a remote-only source hash do not prove a Cloud copy and must
not trigger an early ACK.

Active private operator copies are kept separate from this public source. Any
later correctness fix discovered during a private run must be reviewed and
synchronized into the public operator copy and its fixture/mock tests, without
copying runtime state or credentials into the repository.

## Complete source snapshots and failed-run recovery

Build the deployment source with the explicit source contract:

```sh
python scripts/prepare_stage3_source.py --check-only
python scripts/prepare_stage3_source.py \
  --output "$SOURCE_TAR_OUTSIDE_REPOSITORY" \
  --inventory "$SOURCE_INVENTORY_OUTSIDE_REPOSITORY"
```

Both root requirement files, the inference source allowlist, scripts/configs,
notices, the exact historical Stage2 aggregate and Stage3 Notebook/template must
exist before any output is created. The helper rehashes every archived file,
unpacks into an isolated temporary directory and invokes the snapshot's real
runtime dependency resolver. A source-only archive is preparation evidence;
it does not prove that weights, the deployment ZIP or GPU400 inference passed.
The archive uses flat project-relative paths: extract a new snapshot into its
new `casmi26` project directory, never over an active science source tree.

After a real failed phase, preserve its actual exit code and original session.
Do not blindly resume a session whose operational completed phases still
contain exit1: the guardian will correctly fail again. Under the current
require-approval policy it archives and records shutdown_pending_approval;
it cannot power off without a separate user approval.
Prepare an explicit recovery session/history, reverify the retained successful
artifacts and use a new package phase ID with all DAG dependencies updated.
The receiver accepts `--release-phase release-package-recovery1` so it observes
the actual recovery success rather than an obsolete phase. Fresh operators,
receipt paths and power ownership must bind the same recovery session. Keep
completed CV/model/index outputs, and never relabel a failed package as success.
