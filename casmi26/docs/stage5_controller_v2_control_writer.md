# Stage5 controller v2: separate frozen Notebook generator binding

New controller: `stage5_kaggle_code_control_v2.py`
SHA `3ca5dd5cc9309f977b30b38c9ca0afef01d321bd8dfb4e7c048e68247fd04780`.

The original controller9bfa, independent validator616, 16332-byte writercae7,
347-member R8 source inventory99ec, scientific models/data, runtime/formal jobs,
current native400 execution and all previous failures remain unchanged.

The actual development manifest e7cd77 contains385 assets/196 source rows but
has no source row for `src/inference/stage5_smoke_notebook.py`. The original
controller demanded this control-side generator be a packaged source asset,
so it would reject an otherwise correctly measured bundle. It is not necessary
to change the measured scientific roster or repeat native400 to validate the
separately frozen generator used by the controller.

v2 retains validation of every actual packaged source against its real local
file SHA/size and requires runtime/bundle implementations to have actual source
roles. It separately validates the writer:

1. If an actual source row exists in the formal manifest, the original packaged
   branch remains supported without new arguments.
2. If no writer asset exists, require an explicit inventory file and its pinned
   expected SHA99ec. Validate its exact347 safe relative members and the exact
   `casmi26/src/inference/stage5_smoke_notebook.py` entry (16332/cae7), then
   verify actual writer file size/fullSHA. A wrong/non-source formal writer row
   is rejected rather than treated as absent.

The control-only branch records `packaged_in_formal_bundle:false` and
`formal_asset_map_modified_or_writer_asset_fabricated:false`. It does not add a
fictional source row or weaken numerical source/model checks. Prepared inputs
retain the inventory path/SHA and complete writer binding. Every subsequent
controller operation rechecks that exact binding before any API mutation.

Root calls the new module's compatible `prepare(...)` with two additional
keyword arguments when using the actual unbundled-writer formal package:

```python
writer_inventory_path = ACTUAL_ORIGINAL_R8_INVENTORY
writer_inventory_sha256 = '99ec141b7f5a88eeca12fb70a5d29e8fc33237fe39e5c29cbcc40f1e1d163935'
```

All original actual formal manifest, actual private READY receipt, publisher
inventory, public placeholder, validator Python/source, isolated work directory
and source tree arguments remain mandatory. A fresh v2 work directory avoids
mislabeling an original controller state as a new execution. CLI `prepare`
accepts `--writer-inventory-path` and `--writer-inventory-sha256`. CLI plan is
still offline; API/authentication is still explicitly Root-injected only.

The public safe inventory snapshot is an exact byte mirror at
`docs/source_snapshots/stage5_source_inventory_r8_original.json`. It contains
only relative source filenames/SHA/byte counts, with no credentials or query
identities. It can be used as the explicit inventory argument. The original
sealed347 inventory is not rewritten.

The generated Notebook and worker remain byte-identical for a fixed formal
manifest: `_generate` and the original writer are unchanged. Public placeholder
plus empty rerun flag runs exactly3 real full-pipeline predictions plus397
canonical fallbacks. Changed hashes or any nonempty rerun flag run every
current molecule through full inference. GPU enablement, system CUDA Torch,
no CPU-wheel overwrite, internet-off, deadlines, owner scope, durable at-most-once
Save/Submit and ambiguous-write read-only reconciliation remain unchanged.
AST comparison checks the original NativeBackend and every Controller API
method except the necessary read-only binding recheck/safe summary addition.
The renderer owner confirmed its existing semantic contract accepts the new
safe optional `notebook_writer` and `controller_source_sha256` fields.

Before actual prepare, Root must supply all196 real source leaves in the local
project layout, each matching the actual formal manifest. The sealed R8 control
project has74 own source leaves and separately needs122 small official
`external/ms-pred/...` source leaves. This is controller input materialization;
it is not a new GPU run, new numerical bundle, or re-upload of an old Dataset.
The v2 controller deliberately refuses missing official source files.

36 local targeted checks passed in0.98 seconds, including20 inherited control
checks, real returned dev/inventory/writer binding, explicit not-packaged
provenance, wrong/missing inventory, writer drift before any API write,
backward-compatible packaged branch, and unchanged API-generation ASTs.
No actual Kaggle call, success, formal package, READY state or score was
constructed by these tests.
