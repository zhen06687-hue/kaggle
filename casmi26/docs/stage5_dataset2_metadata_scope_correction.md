# Optional Dataset2 description correction

The preserved publisher's version-note wording predates the user's request to
replace a repeated full400 run with a30-molecule deployment replay. The actual
fresh30 validation and unchanged historical400 proof are separate. The installed
official SDK has no method to edit version notes in place.

`stage5_correct_dataset2_metadata_v1.py` offers an optional metadata-only
correction. It uses the current typed DatasetInfo to clone every DatasetSettings
field and appends a unique description marker explaining those scopes. It
explicitly retains private visibility, title, subtitle, keywords, licenses,
collaborators, per-file metadata, expected frequency and user-specified sources.
No image update is sent. Existing description text, including trailing spaces,
is preserved before the appended correction.

The only write RPC is UpdateDatasetMetadata. A durable intent is fsynced before
the call, and the actual response is saved privately before interpretation. An
existing intent permits read-only reconciliation only, including after a lost
response or explicit rejection. The helper never creates another Dataset
version, uploads files, reads the file tree, saves a Notebook or submits code.
GetDataset checks before and after require the same private version2 identity;
GetMetadata readback must prove the corrected description and every other
setting unchanged. The full390-file inventory remains the code controller's
separate readiness check.

Root can explicitly execute the correction from the control host after the
Dataset is READY, using its private latest-auth driver. Plan/status do not
authenticate; API errors leave a private unverified state and do not gate the
Notebook or competition flow. The original version-note text remains unchanged.
Local fake-API/native-DTO tests do not assert a real metadata update succeeded.
