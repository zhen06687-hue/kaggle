# Direct Kaggle blob staging probe

This is an optional bandwidth experiment using only the first 16 MiB of a
previously downloaded official PyTorch wheel. It creates no Dataset, submits
nothing, and does not satisfy the existing Cloud asset-return gate.

## Verified local SDK interface

Installed packages are `kaggle==2.2.5`, `kagglesdk==0.1.39`. The following were
verified without network access or importing Kaggle's auto-authenticating
top-level package:

* `ApiStartBlobUploadRequest()` is a zero-argument object. Assign `type =
  ApiBlobType.DATASET`, `name`, `content_type`, `content_length`, and
  `last_modified_epoch_seconds` as attributes. Its serialized enum is
  `"type": "DATASET"` and the byte-count field is `contentLength`.
* `BlobApiClient.start_blob_upload(request)` dispatches the request to
  `blobs.BlobApiService/StartBlobUpload` and returns
  `ApiStartBlobUploadResponse` with `token` and `create_url`.
* `KaggleApi.authenticate()` and `KaggleApi.build_kaggle_client()` are present;
  `build_kaggle_client()` takes no arguments beyond `self`.
* The existing SDK uploader uses an unauthenticated fresh HTTP session to PUT
  bytes directly to `create_url`. HTTP 200/201 indicates acceptance. There is no
  separate completion RPC before a subsequent CreateDataset call.
* **Raw `ApiCreateDatasetRequest().is_private` is False.** A future Dataset
  creation implementation must explicitly set it to True and verify it through
  GetDataset. The present probe never calls CreateDataset.

No server URL/token lifetime is promised. SDK resume state has a six-day local
cutoff and a comment cites one-week GCS upload sessions. The response schema has
no expiry field. An unattached blob is capability-protected upload staging; it
is not proof that a ready private Dataset exists or will remain available.

## Concrete execution sequence

Use a fresh owner-only directory and fresh output names for each attempt. Do
not put upload URLs or blob tokens in shell arguments, logs, notebooks, or Git.
The two scripts below are siblings in `scripts/`; copy only the standalone
worker script to AutoDL. The Cloud helper needs the existing Kaggle venv and
existing Cloud-side Kaggle credentials. The worker needs only stdlib + requests.

1. Confirm from the existing acquisition record that the source wheel came from
   the official PyTorch index. This probe hashes a prefix; its prefix SHA-256 is
   not the complete wheel's release SHA-256. Use a public wheel, never a model
   archive, for the initial experiment.
2. On AutoDL, inspect exactly the first 16 MiB:

   ```sh
   python stage3_kaggle_blob_upload_worker.py describe \
     --source /absolute/path/to/official-torch.whl \
     --offset 0 --length 16777216 --output /private/probe/source.json
   ```

   The output contains the absolute source path, file identity, selected range,
   SHA-256 and base64 MD5. It is created mode 0600. Download this small manifest
   to the Cloud private directory through the existing authenticated executor;
   explicitly chmod the downloaded copy to 0600 if using the legacy download
   method. The source stays on AutoDL.
3. On Cloud, first run the plan by omitting `--execute`. When executing the
   authorized probe, add it:

   ```sh
   /workspace/kaggle-api-venv/bin/python scripts/probe_stage3_kaggle_upload.py \
     --source-manifest /private/probe/source.json \
     --name torch-public-16mib-probe.bin \
     --cloud-state /private/probe/cloud-state.json \
     --worker-config /private/probe/worker.json --execute
   ```

   Both output JSON files are create-once mode 0600. `cloud-state.json` contains
   the blob token and URL and must stay on Cloud. `worker.json` contains only
   the temporary URL and hash/size/manifest bindings, with no Kaggle credentials
   or blob token. Never print either file. The stdout report contains no URL,
   token, account name or source path.
4. Upload **only** `worker.json` to AutoDL using the existing authenticated
   executor's file upload method; its final destination is chmodded 0600 by
   that method. Do not paste its contents into a terminal command. Retain the
   original AutoDL `source.json`, then execute:

   ```sh
   python stage3_kaggle_blob_upload_worker.py upload \
     --manifest /private/probe/source.json --config /private/probe/worker.json \
     --report /private/probe/upload-report.json --execute
   ```

   Without `--execute`, this is a local plan only. On execution the worker
   prehashes the selected source range, verifies unchanged inode/device/size/
   mtime/ctime, streams exactly 16 MiB with Content-Length, and hashes exactly
   the bytes handed to HTTP. It uses HTTPS, denies redirects, disables ambient
   auth/netrc/proxies, and rechecks the file entity after upload. Direct egress
   to the returned URL must therefore be available without an ambient proxy.
5. Retrieve the small `upload-report.json` to Cloud, chmod 0600, and check:
   status is `KAGGLE_BLOB_UPLOAD_ACCEPTED`, `execute` is true, `http_status` is
   200 or 201, `body_bytes == 16777216`, source SHA/MD5 equal the original
   manifest, `request_body_verified` and `source_entity_unchanged` are true,
   and timing/rate are positive finite numbers. A failed execution exits 1 and
   does not write an acceptance report. Do not reuse an old report path.

The report captures validated `x-goog-hash`/JSON MD5 and CRC32C metadata when
present. A returned MD5 must match the streamed source MD5 or the probe fails.
Missing MD5 is honestly `server_md5_verified: false`. CRC32C is recorded but not
recomputed; its verification remains false. Server SHA-256 is unverified. No
remote response body, unknown exception text, URL or token is printed.

The measured `elapsed_seconds` includes source prehashing and the upload, so it
is a conservative end-to-end rate. A 16 MiB acceptance tests this route's small
transfer performance; it does not prove 17 GB quota, throughput or retention.

## Asset-return contract recommendation

Keep the current gate unchanged until a real probe establishes useful
throughput and a final destination has been selected. Direct Kaggle upload is
not a Cloud copy, so it must not generate the existing signed receipt claiming
`cloud_copy_sha256`/`cloud_copy_bytes` for bytes that never reached Cloud.

A later explicit alternate destination contract could name
`kaggle_private_dataset` and require the exact AutoDL source SHA/size, upload
body SHA/size, actual server MD5 evidence when available, Cloud-side private
Dataset creation and GetDataset privacy verification, ready processing status,
and expected file names/sizes. It must record `cloud_copy_verified: false` and
not invent Cloud-copy hashes. Upload acceptance alone, or merely retaining an
unattached blob token, should not satisfy that final handoff gate.

Kaggle processing may extract/repackage ZIPs; validate the actual processed file
layout and manifest. A subsequent Kaggle Notebook should independently hash the
stored archive, or the individual manifest-bound bundle files if extracted,
before inference. Until that happens, `kaggle_runtime_sha256_verified` must
remain false. This destination change and its shutdown ordering need a concrete
validated implementation; this document and the probe do not change them.
