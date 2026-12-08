#!/usr/bin/env python3
"""Offline Stage5 Dataset inventory preparation and scoped publisher factories.

No import, CLI action or factory below authenticates by itself. Root supplies an
already authenticated official API only after actual formal assets are prepared.
The original SHA-pinned publisher/blob implementation and endpoint14 policy are
loaded into a new Stage5-only module/journal scope. No Stage4 state is changed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
from importlib import metadata
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
PUBLISHER_SHA256 = "cd2df7dc41ae185377dc6c8fc707d307f01fcfeb8ccbbc9febf8545f1bfea9d5"
POLICY_SHA256 = "2f97f86ab3a091be826052f50af263a555da548ffdb0828e347dbb11bc855e9a"
FORMAT = "casmi26-stage5-stream-publisher-v1"
DEFAULT_REF = "zgs6666/casmi26-stage5-clean-gpu-assets"
SHA = re.compile(r"[0-9a-f]{64}")
EXPECTED_SDK = {"kaggle": "2.2.5", "kagglesdk": "0.1.39", "requests": "2.34.2"}
PRIVATE_NAMES = {"kaggle.json", "environment.json", "publisher.json", "submission.csv",
    "training_state.pt", "retriever_training_state.pt", "formula_training_state.pt",
    "rankings.json", "ground_truth.parquet", "train_indices.parquet", "oof_hmac_key"}


def need(value, category):
    if not value:
        raise ValueError(category)


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    path = Path(path)
    need(path.is_file() and not path.is_symlink(), "regular_evidence_required")
    return json.loads(path.read_text())


def write_new_exact(path, value):
    path = Path(path)
    if path.exists():
        need(read(path) == value, "preserve_existing_different_stage5_intent_choose_new_work")
        return
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix="." + path.name + ".")
    try:
        with os.fdopen(fd, "w") as handle:
            os.fchmod(handle.fileno(), 0o600)
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
        try:
            os.link(name, path)
        except FileExistsError:
            need(read(path) == value, "concurrent_preparation_requires_root_reconciliation")
        directory_fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        Path(name).unlink(missing_ok=True)


def module_at(path, name, expected_sha256=None):
    path = Path(path)
    need(path.is_file() and not path.is_symlink()
        and (expected_sha256 is None or sha(path) == expected_sha256), "pinned_publisher_source_changed")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def valid_ref(value):
    need(isinstance(value, str) and re.fullmatch(r"zgs6666/casmi26-stage5-[a-z0-9-]+", value),
        "new_private_stage5_dataset_ref_required")
    need(6 <= len(value.split("/")[1]) <= 50, "stage5_dataset_slug_length_invalid")
    return value


def scoped_publisher(publisher_source, policy_source, dataset_ref):
    """Keep original transfer/API methods; replace only Stage4 manifest scope."""
    dataset_ref = valid_ref(dataset_ref)
    name = "_stage5_scoped_dataset_publisher_" + hashlib.sha256(dataset_ref.encode()).hexdigest()[:16]
    publisher = module_at(publisher_source, name, PUBLISHER_SHA256)
    policy = module_at(policy_source, name + "_endpoint_policy", POLICY_SHA256)
    policy_binding = policy.install(publisher)
    publisher.FORMAT = FORMAT
    publisher.DEFAULT_REF = dataset_ref

    def normalize(raw):
        publisher.require(isinstance(raw, dict) and raw.get("dataset_ref") == dataset_ref,
            "pinned_new_stage5_ref_required")
        publisher.require(raw.get("public") is False and raw.get("license_name") == "other",
            "private_mixed_license_other_required")
        title = raw.get("title")
        publisher.require(isinstance(title, str) and 6 <= len(title) <= 50, "dataset_title_invalid")
        bundle_sha = raw.get("bundle_manifest_sha256")
        publisher.require(isinstance(bundle_sha, str) and SHA.fullmatch(bundle_sha), "bundle_manifest_sha256_required")
        source = raw.get("assets")
        publisher.require(isinstance(source, list) and 1 <= len(source) <= 10000, "asset_inventory_invalid")
        assets = []
        for item in source:
            path = publisher.asset_path(item.get("path"))
            size, digest = item.get("size_bytes"), item.get("sha256")
            publisher.require(type(size) is int and size >= 0 and isinstance(digest, str)
                and SHA.fullmatch(digest), "asset_metadata_invalid")
            assets.append({"path": path, "size_bytes": size, "sha256": digest})
        assets.sort(key=lambda item: item["path"])
        names = {item["path"] for item in assets}
        publisher.require(len(names) == len(assets) and not any(
            "/".join(PurePosixPath(name).parts[:i]) in names for name in names
            for i in range(1, len(PurePosixPath(name).parts))), "duplicate_or_colliding_asset_path")
        publisher.require(bundle_sha in {item["sha256"] for item in assets}, "bundle_manifest_asset_not_in_inventory")
        return {"format": FORMAT, "dataset_ref": dataset_ref, "title": title,
            "license_name": "other", "description": str(raw.get("description", "Private Stage5 CASMI inference assets; source-specific terms remain in force. See bundled compliance and licenses.")),
            "bundle_manifest_sha256": bundle_sha, "assets": assets, "public": False,
            "license_metadata_does_not_relicense_sources": True}

    publisher.normalize_manifest = normalize
    return publisher, {"original_publisher_source_sha256": PUBLISHER_SHA256,
        "endpoint_policy_source_sha256": POLICY_SHA256, "endpoint_policy_binding": policy_binding,
        "stage5_scope_adapter_sha256": sha(Path(__file__)),
        "stage4_transfer_and_native_api_methods_unchanged": True,
        "new_manifest_scope": FORMAT, "dataset_ref": dataset_ref,
        "old_stage4_work_or_sessions_reused": False}


def safe_bundle_file(bundle, relative):
    value = PurePosixPath(relative)
    need(not value.is_absolute() and value.as_posix() == relative and value.parts
        and all(part not in {".", "..", "raw", "private", "private_features"} for part in value.parts)
        and value.name not in PRIVATE_NAMES, "private_or_unsafe_asset_forbidden")
    path = Path(bundle).joinpath(*value.parts)
    need(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(Path(bundle).resolve()),
        "actual_contained_bundle_leaf_required")
    return path


def formal_release_gate(bundle, manifest):
    """Run the actual SHA-bound packaged formal evidence validator, without API."""
    rows = {row["path"]: row for row in manifest["files"]}
    relative = "src/inference/stage5_bundle.py"
    need(relative in rows, "packaged_stage5_release_validator_required")
    module = module_at(safe_bundle_file(bundle, relative), "_stage5_packaged_release_gate", rows[relative]["sha256"])
    value = module.validate_release_evidence(Path(bundle), manifest)
    need(value.get("validated") is True, "actual_formal_release_evidence_not_validated")
    return value


def prepare_inputs(*, bundle_root, bundle_manifest_sha256, work, publisher_source, policy_source,
        dataset_ref=DEFAULT_REF, release_validator=None):
    bundle, work = Path(bundle_root).resolve(), Path(work).resolve()
    need(any("stage5" in part for part in work.parts) and not any("stage4" in part for part in work.parts)
        and not work.is_relative_to(bundle) and not bundle.is_relative_to(work), "isolated_new_stage5_work_required")
    publisher, source_binding = scoped_publisher(publisher_source, policy_source, dataset_ref)
    publisher.private_dir(work)
    manifest_path = bundle / "stage5_bundle_manifest.json"
    need(SHA.fullmatch(bundle_manifest_sha256 or "") and sha(manifest_path) == bundle_manifest_sha256,
        "actual_bundle_manifest_pin_required")
    manifest = read(manifest_path)
    need(manifest.get("format") == "casmi26-stage5-loose-offline-v1"
        and manifest.get("release_stage") == "formal" and manifest.get("formal_release_evidence_verified") is True
        and manifest.get("model_scope") == "5fold_ensemble" and manifest.get("python_target") == "3.13"
        and manifest.get("torch_provider") == "system_cuda" and manifest.get("candidate_count", 0) >= 4230315,
        "actual_formal_stage5_bundle_required_before_network")
    files = manifest.get("files")
    need(isinstance(files, list) and 1 <= len(files) < 10000, "explicit_actual_bundle_files_required")
    assets, entities = [], {}
    for row in files:
        relative = publisher.asset_path(row.get("path"))
        path = safe_bundle_file(bundle, relative)
        before = path.stat()
        before_entity = [before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns]
        need(relative != "stage5_bundle_manifest.json" and type(row.get("size_bytes")) is int
            and row["size_bytes"] == path.stat().st_size and sha(path) == row.get("sha256"),
            "actual_bundle_leaf_full_sha256_required")
        info = path.stat()
        actual_entity = [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]
        need(before_entity == actual_entity, "bundle_leaf_changed_during_full_hash")
        entities[relative] = actual_entity
        assets.append({"path": relative, "size_bytes": row["size_bytes"], "sha256": row["sha256"]})
    gate = (formal_release_gate if release_validator is None else release_validator)(bundle, manifest)
    need(gate.get("validated") is True, "formal_release_gate_failed")
    need(sha(manifest_path) == bundle_manifest_sha256, "bundle_manifest_changed_during_prepare")
    assets.append({"path": "stage5_bundle_manifest.json", "size_bytes": manifest_path.stat().st_size,
        "sha256": bundle_manifest_sha256})
    info = manifest_path.stat()
    entities["stage5_bundle_manifest.json"] = [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]
    inventory = publisher.normalize_manifest({"dataset_ref": dataset_ref, "title": "CASMI26 Stage5 Mixed-source GPU Assets",
        "license_name": "other", "public": False, "bundle_manifest_sha256": bundle_manifest_sha256,
        "assets": assets})
    receipt = {"status": "STAGE5_ACTUAL_SOURCE_INVENTORY_PREPARED_NO_API", "bundle_root": str(bundle),
        "dataset_ref": dataset_ref, "expected_new_dataset_version": 1,
        "bundle_manifest_sha256": bundle_manifest_sha256, "inventory_binding_sha256": publisher.binding(inventory),
        "source_binding": source_binding, "asset_entities": entities, "formal_release_validation": gate,
        "source_local_full_sha256_verified": True, "network_or_api_action_performed": False,
        "assets": len(assets), "total_bytes": sum(row["size_bytes"] for row in assets),
        "maximum_leaf_bytes": max(row["size_bytes"] for row in assets),
        "cloud_large_payload_bytes_required": 0, "remote_transit_reserve_bytes": 256 * 1024**2}
    write_new_exact(work / "inventory.json", inventory)
    write_new_exact(work / "prepared_inputs_private.json", receipt)
    return {key: receipt[key] for key in ("status", "dataset_ref", "expected_new_dataset_version", "assets",
        "total_bytes", "maximum_leaf_bytes", "cloud_large_payload_bytes_required", "network_or_api_action_performed")}


def load_prepared(work, publisher_source, policy_source, *, expected_inventory_sha256):
    work = Path(work).resolve()
    receipt, inventory_path = read(work / "prepared_inputs_private.json"), work / "inventory.json"
    need(sha(inventory_path) == expected_inventory_sha256, "actual_prepared_inventory_sha_pin_required")
    publisher, binding = scoped_publisher(publisher_source, policy_source, receipt["dataset_ref"])
    need(receipt.get("source_binding") == binding, "publisher_scope_source_changed_choose_new_phase")
    inventory = publisher.normalize_manifest(read(inventory_path))
    need(receipt.get("status") == "STAGE5_ACTUAL_SOURCE_INVENTORY_PREPARED_NO_API"
        and receipt.get("inventory_binding_sha256") == publisher.binding(inventory), "prepared_inventory_binding_changed")
    bundle = Path(receipt["bundle_root"])
    for relative, expected in receipt["asset_entities"].items():
        info = safe_bundle_file(bundle, relative).stat()
        need([info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns] == expected,
            "prepared_source_entity_changed_reverify_in_new_phase")
    need(sha(bundle / "stage5_bundle_manifest.json") == receipt["bundle_manifest_sha256"], "prepared_bundle_manifest_changed")
    return publisher, inventory, receipt


class StrictCompletionBackend:
    """Independent GCS size/MD5 proof remains mandatory; never claims server SHA."""
    def __init__(self, publisher, backend, dataset_ref):
        self.publisher, self.backend, self.ref = publisher, backend, valid_ref(dataset_ref)

    def checked(self, proof, size):
        self.publisher.require(isinstance(proof, dict) and proof.get("state") == "COMPLETE"
            and proof.get("completion_protocol_verified") is True and type(proof.get("http_status")) is int
            and proof.get("http_status") in (200, 201)
            and proof.get("server_size_metadata_verified") is True and proof.get("server_reported_size_bytes") == size
            and proof.get("server_md5_verified") is True, "independent_gcs_size_md5_required")
        return proof

    def upload_leaf(self, path, asset, *, resume, pending, on_started, on_confirmed):
        md5 = self.publisher.digests(path)["md5_base64"]
        def confirmed(proof):
            self.checked(proof, asset["size_bytes"])
            self.publisher.require(proof.get("local_md5_base64") == md5, "gcs_local_md5_mismatch")
            on_confirmed(proof)
        return self.backend.upload_leaf(path, asset, resume=resume, pending=pending,
            on_started=on_started, on_confirmed=confirmed)

    def probe_blob(self, proof, size, md5):
        self.publisher.require(isinstance(md5, str) and bool(md5), "original_local_md5_required")
        return self.checked(self.backend.probe_blob(proof, size, md5), size)

    def dataset_info(self, ref):
        self.publisher.require(ref == self.ref, "only_the_new_stage5_dataset_may_be_read")
        return self.backend.dataset_info(ref)

    def publish_tokens(self, manifest, leaves, *, mode, version_notes=None):
        self.publisher.require(mode == "create" and manifest["dataset_ref"] == self.ref
            and manifest["public"] is False and manifest["license_name"] == "other", "new_private_stage5_create_v1_only")
        return self.backend.publish_tokens(manifest, leaves, mode=mode, version_notes=version_notes)


def remote_source_copy(publisher, bundle_root):
    """One owned remote transit copy only; original bundle/cache is never removed."""
    bundle = Path(bundle_root).resolve()
    def download(asset, destination):
        source = safe_bundle_file(bundle, asset["path"])
        partial = destination.with_name(destination.name + ".parallel.partial")
        need(not partial.is_symlink(), "owned_transit_partial_symlink_forbidden")
        with source.open("rb") as src, partial.open("wb") as dst:
            os.chmod(partial, 0o600)
            shutil.copyfileobj(src, dst, 8 * 1024**2)
            dst.flush(); os.fsync(dst.fileno())
        os.replace(partial, destination)
        publisher.fsync_directory(destination.parent)
    return download


def verify_loaded_sdk(expected_sdk_site):
    """Check actual imported SDK origins/versions without importing or authenticating.

    Directory metadata alone is insufficient: the science venv may already have
    imported an older SDK. Every loaded child module must be in the explicit
    overlay, and the three root packages must already be loaded by Root's own
    authentication process. This function itself performs no network operation.
    """
    site = Path(expected_sdk_site).resolve()
    need(site.is_dir(), "explicit_isolated_sdk_site_required")
    found = {}
    for distribution in metadata.distributions(path=[str(site)]):
        name = distribution.metadata.get("Name", "").lower().replace("_", "-")
        if name in EXPECTED_SDK:
            need(name not in found, "ambiguous_sdk_distribution_metadata")
            found[name] = distribution.version
    need(found == EXPECTED_SDK, "exact_reviewed_sdk_versions_required")
    origins, counts = {}, {}
    for package in EXPECTED_SDK:
        need(package in sys.modules, "root_must_load_and_authenticate_official_sdk_explicitly")
        count = 0
        for name, module in list(sys.modules.items()):
            if name != package and not name.startswith(package + "."):
                continue
            path = getattr(module, "__file__", None)
            need(isinstance(path, str) and Path(path).is_file()
                and Path(path).resolve().is_relative_to(site), "loaded_sdk_outside_explicit_isolated_site")
            count += 1
        origins[package] = str(Path(sys.modules[package].__file__).resolve())
        counts[package] = count
    return {"versions": found, "sdk_site": str(site), "loaded_package_origins": origins,
        "checked_loaded_module_counts": counts, "authentication_or_network_performed_by_check": False}


def bind_authenticated_api(*, work, publisher_source, policy_source, expected_inventory_sha256,
        expected_sdk_site, api):
    """Root-only explicit boundary; supplied api is opaque and never logged.

    Calling this function does not start a blob or publish a Dataset. It does
    not authenticate; Root must have explicitly constructed the official api in
    an isolated private process after actual input preparation.
    """
    work = Path(work).resolve()
    publisher, inventory, receipt = load_prepared(work, publisher_source, policy_source,
        expected_inventory_sha256=expected_inventory_sha256)
    sdk_binding = verify_loaded_sdk(expected_sdk_site)
    need(api.get_config_value("username") == inventory["dataset_ref"].split("/")[0],
        "actual_authenticated_owner_mismatch")
    backend = publisher.OfficialBackend(work / "publisher", api=api)
    wrapped = StrictCompletionBackend(publisher, backend, inventory["dataset_ref"])
    instance = publisher.Publisher(work / "publisher", inventory, backend=wrapped,
        reserve_bytes=receipt["remote_transit_reserve_bytes"])
    instance._stage5_loaded_sdk_binding = sdk_binding
    return instance, remote_source_copy(publisher, receipt["bundle_root"]), publisher


def export_ready_receipt(publisher_instance, publisher, *, prepared_work, output):
    """Read-only reconcile, then project safe actual READY facts.

    Unlike plan/prepare this function does use the explicit Root-bound backend
    for fresh Dataset metadata reads. It never starts/retries Create or blobs.
    """
    work = Path(prepared_work)
    prepared, inventory = read(work / "prepared_inputs_private.json"), read(work / "inventory.json")
    need(prepared["inventory_binding_sha256"] == publisher.binding(inventory)
        == publisher.binding(publisher_instance.manifest), "ready_inventory_binding_changed")
    status = publisher_instance.reconcile()
    publisher.require(status.get("status") == "DATASET_READY_INVENTORY_VERIFIED"
        and status.get("dataset_version") == 1 and status.get("private") is True
        and status.get("dataset_ref") == inventory["dataset_ref"]
        and status.get("server_file_sizes_verified") is True
        and status.get("local_manifest_asset_sha256_verified") is True
        and status.get("server_sha256_verified") is False,
        "actual_new_stage5_ready_v1_receipt_required")
    state = publisher_instance._load()
    for relative, expected in prepared["asset_entities"].items():
        info = safe_bundle_file(prepared["bundle_root"], relative).stat()
        need([info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns] == expected,
            "original_bundle_assets_must_remain_retained_and_unchanged")
    checker = StrictCompletionBackend(publisher, None, inventory["dataset_ref"])
    for asset in inventory["assets"]:
        entry = state["assets"][asset["path"]]
        blob = entry.get("blob", {})
        publisher.require(entry.get("status") == "LOCAL_RELEASED"
            and entry.get("local_sha256") == blob.get("local_sha256") == asset["sha256"]
            and isinstance(entry.get("md5_base64"), str) and bool(entry["md5_base64"])
            and blob.get("local_md5_base64") == entry["md5_base64"], "all_actual_leaf_sha_md5_receipts_required")
        checker.checked(blob, asset["size_bytes"])
    receipt = {**status, "format": "casmi26-stage5-private-dataset-ready-receipt-v1",
        "bundle_manifest_sha256": prepared["bundle_manifest_sha256"],
        "inventory_raw_sha256": sha(work / "inventory.json"),
        "inventory_binding_sha256": publisher.binding(inventory),
        "publisher_journal_sha256": sha(publisher_instance.journal),
        "independent_gcs_size_md5_verified_for_all_leaves": True,
        "source_local_full_sha256_verified_for_all_leaves": True,
        "source_bundle_leaves_retained_and_unchanged": True,
        "remote_caches_not_deleted_by_this_operator": True,
        "remote_cache_contents_reverified": False,
        "fresh_dataset_metadata_reconciliation_performed": True,
        "dataset_ready_verified_at_utc": state["publication"]["ready_at_utc"],
        "cloud_large_payload_bytes_required": 0,
        "license_name": "other", "license_metadata_does_not_relicense_sources": True,
        "notebook_or_competition_action_performed": False}
    if hasattr(publisher_instance, "_stage5_loaded_sdk_binding"):
        receipt["actual_loaded_sdk_binding"] = publisher_instance._stage5_loaded_sdk_binding
    write_new_exact(output, receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "prepare"))
    parser.add_argument("--bundle-root", type=Path)
    parser.add_argument("--bundle-manifest-sha256")
    parser.add_argument("--work", type=Path)
    parser.add_argument("--publisher-source", type=Path)
    parser.add_argument("--policy-source", type=Path)
    parser.add_argument("--dataset-ref", default=DEFAULT_REF)
    args = parser.parse_args(argv)
    if args.command == "plan":
        print(json.dumps({"status": "OFFLINE_STAGE5_DATASET_DEPLOYMENT_PLAN", "dataset_ref": valid_ref(args.dataset_ref),
            "new_dataset_version_expected": 1, "license_name": "other", "public": False,
            "cloud_large_payload_bytes_required": 0, "requires_actual_formal_bundle_before_api": True,
            "old_stage4_state_reused": False, "network_or_api_action_performed": False})); return 0
    need(all((args.bundle_root, args.bundle_manifest_sha256, args.work, args.publisher_source, args.policy_source)),
        "prepare_requires_all_actual_paths_and_sha")
    os.umask(0o077)
    print(json.dumps(prepare_inputs(bundle_root=args.bundle_root, bundle_manifest_sha256=args.bundle_manifest_sha256,
        work=args.work, publisher_source=args.publisher_source, policy_source=args.policy_source,
        dataset_ref=args.dataset_ref), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
