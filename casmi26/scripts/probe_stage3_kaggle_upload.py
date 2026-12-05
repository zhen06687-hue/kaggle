#!/usr/bin/env python3
"""Cloud control plane for an opt-in Kaggle private blob staging probe.

This creates no Dataset. The opaque blob token stays in owner-only Cloud state;
only the upload URL and source hash/size bindings are exported for the worker.
Without --execute no Kaggle package is imported and no network/auth occurs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

try:
    from stage3_kaggle_blob_upload_worker import (
        CONFIG_FORMAT, ProbeError, checked_url, manifest_sha256, private_json,
        read_private_json, validate_manifest,
    )
except ModuleNotFoundError:
    from scripts.stage3_kaggle_blob_upload_worker import (
        CONFIG_FORMAT, ProbeError, checked_url, manifest_sha256, private_json,
        read_private_json, validate_manifest,
    )


def start_probe(manifest, *, name, cloud_state, worker_config, execute=False, api_factory=None):
    validate_manifest(manifest)
    if (not isinstance(name, str) or not 1 <= len(name) <= 200 or name in {".", ".."}
            or any(ord(c) < 32 or c in "/\\" for c in name)):
        raise ProbeError("Blob name must be a simple bounded file name")
    cloud_state, worker_config = Path(cloud_state), Path(worker_config)
    if cloud_state.resolve() == worker_config.resolve():
        raise ProbeError("Cloud state and worker capability must use separate paths")
    if cloud_state.exists() or cloud_state.is_symlink() or worker_config.exists() or worker_config.is_symlink():
        raise ProbeError("Refusing to overwrite existing upload capability state")
    report = {"status": "KAGGLE_BLOB_STAGING_PLANNED", "execute": False, "bytes": manifest["bytes"],
              "source_sha256": manifest["sha256"], "dataset_created": False, "cloud_copy_verified": False}
    if not execute:
        return report
    from kagglesdk.blobs.types.blob_api_service import ApiBlobType, ApiStartBlobUploadRequest
    if api_factory is None:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api_factory = KaggleApi
    api = api_factory()
    api.authenticate()  # Cloud only; never export this API's config or credentials.
    request = ApiStartBlobUploadRequest()
    request.type = ApiBlobType.DATASET
    request.name = name
    request.content_type = "application/octet-stream"
    request.content_length = manifest["bytes"]
    request.last_modified_epoch_seconds = manifest["entity"]["mtime_ns"] // 1_000_000_000
    with api.build_kaggle_client() as client:
        response = client.blobs.blob_api_client.start_blob_upload(request)
    checked_url(response.create_url)
    if not isinstance(response.token, str) or not response.token or len(response.token) > 32768:
        raise ProbeError("Control plane returned an invalid blob token")
    private_json(cloud_state, {"format": "casmi26-kaggle-blob-cloud-v1", "token": response.token,
        "create_url": response.create_url, "source_manifest": manifest,
        "source_manifest_sha256": manifest_sha256(manifest), "blob_name": name,
        "dataset_created": False, "cloud_copy_verified": False})
    private_json(worker_config, {"format": CONFIG_FORMAT, "create_url": response.create_url,
        "expected_bytes": manifest["bytes"], "source_sha256": manifest["sha256"],
        "source_md5_base64": manifest["md5_base64"], "source_manifest_sha256": manifest_sha256(manifest)})
    return {**report, "status": "KAGGLE_BLOB_STAGING_CAPABILITY_CREATED", "execute": True,
            "blob_token_retained_in_cloud": True, "worker_has_kaggle_credentials": False,
            "capability_expiry_known": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--cloud-state", required=True)
    parser.add_argument("--worker-config", required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = start_probe(read_private_json(args.source_manifest), name=args.name,
            cloud_state=args.cloud_state, worker_config=args.worker_config, execute=args.execute)
        print(json.dumps(report, sort_keys=True))
        return 0
    except Exception as error:
        detail = str(error) if isinstance(error, ProbeError) else type(error).__name__
        print(json.dumps({"status": "KAGGLE_BLOB_PROBE_FAILED", "reason": detail}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
