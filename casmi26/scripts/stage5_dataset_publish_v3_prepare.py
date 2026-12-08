#!/usr/bin/env python3
"""Offline Stage5 Dataset inventory preparation and scoped publisher factories.

No import, CLI action or factory below authenticates by itself. Root supplies an
already authenticated official API only after actual formal assets are prepared.
The original SHA-pinned publisher/blob implementation and endpoint14 policy are
loaded into a new Stage5-only module/journal scope. No Stage4 state is changed.
"""
from __future__ import annotations

import argparse
import base64
import copy
import time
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
FORMAT = "casmi26-stage5-stream-publisher-v2"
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
    name = "_stage5_version2_scoped_dataset_publisher_" + hashlib.sha256(dataset_ref.encode()).hexdigest()[:16]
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
        dataset_ref=DEFAULT_REF, release_validator=None, old_work=None,
        old_inventory_sha256=None, old_journal_sha256=None, old_prepared_sha256=None):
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
    assets, entities, source_md5 = [], {}, {}
    for row in files:
        relative = publisher.asset_path(row.get("path"))
        need(not relative.lower().endswith((".gz",".zip",".tar",".bz2",".xz",".7z")),
            "archive_suffix_would_trigger_Kaggle_transformation_use_opaque_asset")
        path = safe_bundle_file(bundle, relative)
        before = path.stat()
        before_entity = [before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns]
        need(relative != "stage5_bundle_manifest.json" and type(row.get("size_bytes")) is int
            and row["size_bytes"] == path.stat().st_size and sha(path) == row.get("sha256"),
            "actual_bundle_leaf_full_sha256_required")
        with path.open("rb") as stream:
            source_md5[relative] = base64.b64encode(hashlib.file_digest(stream,"md5").digest()).decode()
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
        "dataset_ref": dataset_ref, "expected_new_dataset_version": 2, "expected_base_version": 1,
        "bundle_manifest_sha256": bundle_manifest_sha256, "inventory_binding_sha256": publisher.binding(inventory),
        "source_binding": source_binding, "asset_entities": entities, "formal_release_validation": gate,
        "source_local_full_sha256_verified": True, "asset_md5_base64": source_md5, "network_or_api_action_performed": False,
        "assets": len(assets), "total_bytes": sum(row["size_bytes"] for row in assets),
        "maximum_leaf_bytes": max(row["size_bytes"] for row in assets),
        "cloud_large_payload_bytes_required": 0, "remote_transit_reserve_bytes": 256 * 1024**2}
    with manifest_path.open("rb") as stream:
        source_md5["stage5_bundle_manifest.json"] = base64.b64encode(hashlib.file_digest(stream,"md5").digest()).decode()
    receipt["original_v1_reference_inputs"] = verify_old_reference_inputs(publisher, old_work,
        old_inventory_sha256, old_journal_sha256, old_prepared_sha256)
    receipt["original_v1_retained_source_audit"] = verify_original_unchanged(publisher,
        receipt["original_v1_reference_inputs"],new_prepared=receipt,new_inventory=inventory)
    need(Path(receipt["original_v1_reference_inputs"]["work"]) != work, "v2_work_must_not_equal_original_v1_work")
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
            on_confirmed({**proof,"newly_uploaded_by_version2_operator":True,"imported_reference":False})
        return self.backend.upload_leaf(path, asset, resume=resume, pending=pending,
            on_started=on_started, on_confirmed=confirmed)

    def probe_blob(self, proof, size, md5):
        self.publisher.require(isinstance(md5, str) and bool(md5), "original_local_md5_required")
        return self.checked(self.backend.probe_blob(proof, size, md5), size)

    def dataset_info(self, ref):
        self.publisher.require(ref == self.ref, "only_the_new_stage5_dataset_may_be_read")
        return read_metadata_retry(lambda: self.backend.dataset_info(ref))

    def publish_tokens(self, manifest, leaves, *, mode, version_notes=None):
        self.publisher.require(mode == "version" and bool(version_notes) and manifest["dataset_ref"] == self.ref
            and manifest["public"] is False and manifest["license_name"] == "other", "only_explicit_private_Stage5_version2_base1_publication_allowed")
        active=getattr(self,"publisher_instance",None)
        self.publisher.require(active is not None,"version_write_requires_actual_new_publisher_transaction")
        tx=active._load().get("publication",{})
        self.publisher.require(tx.get("mode")=="version" and tx.get("expected_version")==2
            and tx.get("expected_base_version")==1 and tx.get("delete_old_versions") is False,
            "only_new_version2_base1_transaction_may_write")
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
    wrapped.publisher_instance = instance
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
        and status.get("dataset_version") == 2 and status.get("private") is True
        and status.get("dataset_ref") == inventory["dataset_ref"]
        and status.get("server_file_sizes_verified") is True
        and status.get("local_manifest_asset_sha256_verified") is True
        and status.get("server_sha256_verified") is False,
        "actual_new_stage5_ready_version2_receipt_required")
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
    receipt = {**status, "format": "casmi26-stage5-private-dataset-ready-receipt-v2",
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
        "notebook_or_competition_action_performed": False,
        "expected_base_version": 1, "delete_old_versions": False,
        "original_v1_failure_and_journal_preserved": True,
        "original_v1_reference_inputs": prepared["original_v1_reference_inputs"],
        "original_v1_transformation_actual_safe": evidence(work/"original_v1_transformation_actual_safe.json")}
    tx=state.get("publication",{})
    need(tx.get("mode")=="version" and tx.get("expected_version")==2 and tx.get("expected_base_version")==1
        and tx.get("delete_old_versions") is False,"actual_version2_base1_write_intent_required_for_READY")
    imported_receipt=read(work/"reference_import_actual_private.json")
    need(imported_receipt.get("original_v1_transformation_actual_safe")==evidence(work/"original_v1_transformation_actual_safe.json"),
        "actual_original_v1_safe_projection_changed_after_import")
    counts = reference_counts(state, inventory)
    receipt.update(counts)
    receipt["original_v1_retained_source_final_audit"] = verify_original_unchanged(publisher, prepared["original_v1_reference_inputs"],new_prepared=prepared,new_inventory=inventory)
    receipt["original_v1_source_inputs_still_unchanged"] = True
    if hasattr(publisher_instance, "_stage5_loaded_sdk_binding"):
        receipt["actual_loaded_sdk_binding"] = publisher_instance._stage5_loaded_sdk_binding
    write_new_exact(output, receipt)
    return receipt


def evidence(path):
    path=Path(path)
    need(path.is_file() and not path.is_symlink(), "regular_original_evidence_required")
    return {"path":str(path.resolve()),"sha256":sha(path),"size_bytes":path.stat().st_size}


def read_metadata_retry(call, *, attempts=3, sleep=time.sleep):
    """Only transient read-side HTTP/network exceptions are retried, finitely."""
    for attempt in range(attempts):
        try:return call()
        except Exception as exc:
            code=getattr(getattr(exc,"response",None),"status_code",getattr(exc,"status",None))
            if isinstance(code,str) and code.isdigit():code=int(code)
            network=type(exc).__name__ in {"ReadTimeout","ConnectTimeout","Timeout","ConnectionError"}
            if not (code==499 or type(code) is int and 500<=code<=599 or network) or attempt+1>=attempts:raise
            sleep(min(30,10*(attempt+1)))


def verify_old_reference_inputs(publisher, old_work, inventory_sha, journal_sha, prepared_sha):
    need(old_work is not None and all(isinstance(x,str) and SHA.fullmatch(x) for x in
        (inventory_sha,journal_sha,prepared_sha)),"explicit_original_v1_reference_evidence_pins_required")
    work=Path(old_work).resolve();need(work.is_dir(),"actual_original_v1_work_required")
    paths={"inventory":work/"inventory.json","journal":work/"publisher/publisher.json",
        "prepared":work/"prepared_inputs_private.json"}
    pins={"inventory":inventory_sha,"journal":journal_sha,"prepared":prepared_sha}
    descriptors={}
    for name,path in paths.items():
        descriptors[name]=evidence(path);need(descriptors[name]["sha256"]==pins[name],"original_v1_evidence_SHA_mismatch")
    inv,journal,prepared=(read(paths[name]) for name in ("inventory","journal","prepared"))
    need(inv.get("dataset_ref")==DEFAULT_REF and inv.get("public") is False
        and inv.get("format")=="casmi26-stage5-stream-publisher-v1"
        and journal.get("dataset_ref")==DEFAULT_REF
        and prepared.get("bundle_manifest_sha256")==inv.get("bundle_manifest_sha256")
        and prepared.get("expected_new_dataset_version")==1,"original_v1_exact_private_scope_required")
    original_binding=publisher.binding(inv)
    need(journal.get("manifest_sha256")==prepared.get("inventory_binding_sha256")==original_binding,
        "original_v1_inventory_prepared_journal_binding_mismatch")
    assets=inv.get("assets");need(isinstance(assets,list) and len({a["path"] for a in assets})==len(assets),"original_assets_unique_required")
    need(set(journal.get("assets",{}))=={a["path"] for a in assets},"original_v1_journal_assets_differ")
    need(journal.get("publication",{}).get("mode")=="create"
        and journal["publication"].get("expected_version")==1,"original_v1_create_intent_required")
    for a in assets:
        e=journal["assets"][a["path"]]
        need(e.get("status")=="LOCAL_RELEASED" and e.get("local_sha256")==e.get("blob",{}).get("local_sha256")==a["sha256"]
            and e.get("md5_base64")==e.get("blob",{}).get("local_md5_base64")
            and isinstance(e.get("md5_base64"),str) and bool(e["md5_base64"]),"original_v1_all_uploaded_source_SHA_MD5_required")
        StrictCompletionBackend(publisher,None,DEFAULT_REF).checked(e["blob"],a["size_bytes"])
    result={"work":str(work),**descriptors,"bundle_root":prepared["bundle_root"],
        "bundle_manifest_sha256":inv["bundle_manifest_sha256"],"original_assets":len(assets),
        "original_publication_status":journal["publication"].get("status"),
        "original_publication_marked_success_by_this_operator":False}
    return result


def verify_original_unchanged(publisher, original, *, new_prepared, new_inventory):
    """Old ctime is historical: allow only proven new hardlink topology changes.

    A new source alias must have the same inode and an actual full-SHA/MD5
    preparation proof with an unchanged current entity. Otherwise the old file
    is freshly hashed and any unexplained ctime change is rejected.
    """
    for name in ("inventory","journal","prepared"):
        need(sha(original[name]["path"])==original[name]["sha256"],"original_v1_reference_input_changed")
    old_prepared=read(original["prepared"]["path"])
    old_inventory=read(original["inventory"]["path"])
    old_assets={a["path"]:a for a in old_inventory["assets"]}
    aliases={}
    for a in new_inventory["assets"]:
        p=safe_bundle_file(new_prepared["bundle_root"],a["path"]);info=p.stat()
        observed=[info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns]
        need(observed==new_prepared["asset_entities"][a["path"]],"new_prepared_source_entity_changed")
        need(a["path"] in new_prepared["asset_md5_base64"] and new_prepared.get("source_local_full_sha256_verified") is True,
            "new_source_actual_full_SHA_MD5_proof_required")
        aliases.setdefault((info.st_dev,info.st_ino),[]).append((a,observed))
    variations=[];alias_verified=fresh_reads=0;observed_entities={}
    for relative,expected in old_prepared["asset_entities"].items():
        p=safe_bundle_file(old_prepared["bundle_root"],relative);info=p.stat()
        observed=[info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns]
        need(observed[:4]==expected[:4],"original_v1_source_identity_size_mtime_changed")
        asset=old_assets[relative]
        valid=[(a,e) for a,e in aliases.get((info.st_dev,info.st_ino),[])
            if a["sha256"]==asset["sha256"] and a["size_bytes"]==asset["size_bytes"] and e==observed]
        if observed[4]!=expected[4]:
            need(observed[4]>=expected[4] and info.st_nlink>=2 and valid,
                "original_v1_ctime_change_not_proven_by_new_verified_hardlink_alias")
            variations.append({"path":relative,"historical_ctime_ns":expected[4],"current_ctime_ns":observed[4],
                "current_nlink":info.st_nlink,"verified_new_bundle_alias":valid[0][0]["path"],
                "historical_nlink_was_not_recorded":True})
        if valid:alias_verified+=1
        else:
            need(sha(p)==asset["sha256"],"original_v1_retained_source_actual_SHA_changed")
            need(observed==[p.stat().st_dev,p.stat().st_ino,p.stat().st_size,p.stat().st_mtime_ns,p.stat().st_ctime_ns],
                "original_source_changed_during_fresh_SHA")
            fresh_reads+=1
        observed_entities[relative]={"historical_entity":expected,"current_entity":observed,"current_nlink":info.st_nlink}
    return {"all_original_bytes_verified":True,"original_identity_size_mtime_preserved":True,
        "original_source_rows":len(old_assets),"same_inode_new_actual_full_SHA_MD5_source_rows":alias_verified,
        "fresh_original_source_SHA_reads":fresh_reads,"expected_hardlink_ctime_variations":variations,
        "original_historical_entity_snapshots_rewritten":False,"observed_entities":observed_entities}


def reference_counts(state, inventory):
    imported=[a for a in inventory["assets"] if state["assets"][a["path"]].get("imported_from_actual_original_blob_reference") is True]
    uploaded=[a for a in inventory["assets"] if a not in imported
        and state["assets"][a["path"]].get("status") in {"GCS_CONFIRMED","LOCAL_RELEASED"}]
    pending=[a for a in inventory["assets"] if a not in imported and a not in uploaded]
    return {"imported_original_blob_reference_assets":len(imported),
        "imported_original_blob_reference_bytes":sum(a["size_bytes"] for a in imported),
        "newly_uploaded_assets":len(uploaded),"newly_uploaded_bytes":sum(a["size_bytes"] for a in uploaded),
        "pending_new_upload_assets":len(pending),"pending_new_upload_bytes":sum(a["size_bytes"] for a in pending),
        "old_token_reuse_acceptance_proven_by_actual_version2_READY":bool(imported) and state.get("publication",{}).get("status")=="DATASET_READY_INVENTORY_VERIFIED"}


def observe_base1_mismatch(pub, *, prepared_work):
    """Actual read-only v1 projection; no SDK envelope/token/URL is retained."""
    work=Path(prepared_work);path=work/"original_v1_transformation_actual_safe.json"
    if path.exists():return read(path)
    prepared=read(work/"prepared_inputs_private.json");origin=prepared["original_v1_reference_inputs"]
    original=read(origin["inventory"]["path"])
    info=pub.backend.dataset_info(pub.manifest["dataset_ref"])
    need(info is not None and info.get("ref")==DEFAULT_REF and info.get("version")==1
        and info.get("is_private") is True and info.get("status")=="READY", "actual_private_base1_READY_projection_required_before_version2")
    actual={}
    for row in info["files"]:
        name=pub.backend.publisher.asset_path(row["name"]);size=row["bytes"]
        if isinstance(size,str) and size.isdigit():size=int(size)
        need(name not in actual and type(size) is int and size>=0,"actual_base1_unique_path_size_required")
        actual[name]=size
    expected={a["path"]:a for a in original["assets"]}
    transformed=[]
    for name,a in expected.items():
        if name.endswith('.gz') and name not in actual and name[:-3] in actual:
            transformed.append({"original_compressed_path":name,"original_compressed_sha256":a["sha256"],
                "original_compressed_bytes":a["size_bytes"],"actual_server_expanded_path":name[:-3],
                "actual_server_expanded_bytes":actual[name[:-3]]})
    unchanged=[name for name,a in expected.items() if actual.get(name)==a["size_bytes"]]
    failures=[]
    for f in sorted((Path(origin["work"])/"attempts").glob('*.exit.json')):
        record=read(f);failures.append({k:record[k] for k in ('attempt','exit_code','status','finished_at_utc') if k in record})
    receipt={"format":"stage5-original-v1-transformation-actual-safe-v1", "status":"ACTUAL_BASE1_READY_PATH_SIZE_TRANSFORMATION_OBSERVED",
        "dataset_ref":DEFAULT_REF,"dataset_version":1,"private":True,"original_v1_reference_inputs":origin,
        "original_assets":len(expected),"actual_server_assets":len(actual),
        "original_total_bytes":sum(a["size_bytes"] for a in expected.values()),"actual_server_total_bytes":sum(actual.values()),
        "unchanged_path_size_assets":len(unchanged),"transformed_gzip_assets":transformed,
        "missing_original_paths":sorted(set(expected)-set(actual)),"additional_server_paths":sorted(set(actual)-set(expected)),
        "original_attempt_exit_projections":failures,"original_v1_declared_success_by_this_operator":False,
        "raw_SDK_journal_token_or_signed_URL_included":False}
    write_new_exact(path,receipt);return receipt


def original_request_content_length(request, asset, blob, local_md5):
    """Honor the native protobuf zero default only for proven empty objects.

    The original request is never rewritten. Explicit nulls, bools, nonzero
    omitted sizes and unproven empty hashes remain invalid. A fresh GCS size/
    MD5 probe is still mandatory in the caller after this metadata check.
    """
    if "contentLength" not in request and "content_length" not in request:
        empty_sha = hashlib.sha256(b"").hexdigest()
        empty_md5 = base64.b64encode(hashlib.md5(b"").digest()).decode()
        need(type(asset.get("size_bytes")) is int and asset["size_bytes"] == 0
            and asset.get("sha256") == blob.get("local_sha256") == empty_sha
            and local_md5 == blob.get("local_md5_base64") == empty_md5
            and type(blob.get("expected_content_length")) is int
            and blob["expected_content_length"] == 0
            and blob.get("server_size_metadata_verified") is True
            and type(blob.get("server_reported_size_bytes")) is int
            and blob["server_reported_size_bytes"] == 0
            and blob.get("server_md5_verified") is True,
            "omitted_native_length_requires_exact_verified_empty_object")
        return 0
    length = request.get("contentLength", request.get("content_length"))
    if isinstance(length, str) and length.isdigit():
        length = int(length)
    need(type(length) is int and length >= 0, "original_native_request_length_invalid")
    return length


def import_uploaded_references(pub, *, prepared_work):
    """Root executes actual fresh GCS probes; old journals are always read-only.

    This is a new, explicit provenance-preserving import transaction. It never
    claims an imported blob was uploaded again. Renames and changed bytes are
    excluded. Partial imports remain durable in the new journal for an explicit
    resume. A failed/expired token is a hard failure requiring Root review.
    """
    work=Path(prepared_work);prepared=read(work/"prepared_inputs_private.json")
    original=prepared["original_v1_reference_inputs"]
    P=pub.backend.publisher
    verify_original_unchanged(P,original,new_prepared=prepared,new_inventory=pub.manifest)
    old_inv=read(original["inventory"]["path"]);old_state=read(original["journal"]["path"])
    old_assets={a["path"]:a for a in old_inv["assets"]}
    new_entities=prepared["asset_entities"];md5s=prepared["asset_md5_base64"]
    with pub._lock():
        state=pub._load()
        need(not state.get("publication"),"cannot_import_references_after_version_publication_intent")
        for a in pub.manifest["assets"]:
            old=old_assets.get(a["path"])
            if old!=a:continue
            entry=state["assets"][a["path"]]
            old_entry=old_state["assets"][a["path"]]
            if entry.get("status")!="WAITING":
                if entry.get("imported_from_actual_original_blob_reference"):
                    need(entry.get("original_reference_inputs")==original and entry.get("local_sha256")==a["sha256"]
                        and entry.get("blob")==old_entry.get("blob")
                        and entry.get("md5_base64")==md5s[a["path"]]
                        and entry.get("original_entry_canonical_sha256")==P.binding(old_entry),
                        "existing_import_reference_changed")
                continue
            old_entry=old_state["assets"][a["path"]];blob=copy.deepcopy(old_entry.get("blob",{}))
            need(old_entry.get("status")=="LOCAL_RELEASED" and old_entry.get("local_sha256")==blob.get("local_sha256")==a["sha256"]
                and blob.get("expected_content_length")==a["size_bytes"]
                and isinstance(blob.get("token"),str) and bool(blob["token"])
                and blob.get("local_md5_base64")==old_entry.get("md5_base64")==md5s[a["path"]],
                "original_blob_SHA_size_MD5_reference_mismatch")
            pending=old_entry.get("pending_blob",{})
            need(all(blob.get(k)==pending.get(k) for k in ("token","create_url","request","path"))
                and blob.get("path")==str(Path(original["work"])/"publisher/transit"/a["path"]),
                "original_start_pending_confirmed_identity_mismatch")
            pub.backend.checked(blob,a["size_bytes"])
            P.gcs_session_url(blob.get("create_url"))
            request=blob.get("request",{})
            length=original_request_content_length(request,a,blob,md5s[a["path"]])
            need(request.get("name")==Path(a["path"]).name and length==a["size_bytes"]
                and request.get("type") in (1,"DATASET"),"original_blob_name_type_size_cannot_be_overridden")
            current=safe_bundle_file(prepared["bundle_root"],a["path"]).stat()
            need([current.st_dev,current.st_ino,current.st_size,current.st_mtime_ns,current.st_ctime_ns]==new_entities[a["path"]],
                "new_full_SHA_source_entity_changed_before_reference_import")
            # No StartBlob or data PUT occurs: verify the original signed session
            # remains COMPLETE with its original exact content length and MD5.
            fresh=pub.backend.probe_blob(blob,a["size_bytes"],md5s[a["path"]])
            pub.backend.checked(fresh,a["size_bytes"])
            entry.update(status="LOCAL_RELEASED",local_sha256=a["sha256"],md5_base64=md5s[a["path"]],
                blob=blob,imported_from_actual_original_blob_reference=True,newly_uploaded=False,
                original_reference_inputs=original,original_entry_canonical_sha256=P.binding(old_entry),
                original_transport_entity=old_entry.get("local_entity"),
                actual_new_bundle_source_entity=new_entities[a["path"]],
                fresh_original_blob_size_MD5_probe=fresh,reference_imported_at_utc=P.now())
            pub._save(state)
        verify_original_unchanged(P,original,new_prepared=prepared,new_inventory=pub.manifest)
        counts=reference_counts(state,pub.manifest)
        # This receipt does not assert the server will accept consumed token
        # reuse. Only actual successful version2 publication/READY can prove it.
        receipt={"status":"ACTUAL_ORIGINAL_BLOB_REFERENCES_IMPORTED_NOT_VERSION2_SUCCESS",
            "new_inventory_binding_sha256":pub.manifest_sha,"original_reference_inputs":original,
            **counts,"original_v1_transformation_actual_safe":evidence(work/"original_v1_transformation_actual_safe.json"),
            "fresh_import_GCS_size_MD5_probes_performed":True,
            "StartBlob_or_body_upload_performed_by_import":False,
            "server_token_reuse_acceptance_claimed":False,"publisher_journal_sha256":sha(pub.journal)}
        import_path=work/"reference_import_actual_private.json"
        if import_path.exists():
            previous=read(import_path)
            need(previous.get("original_reference_inputs")==original
                and previous.get("new_inventory_binding_sha256")==pub.manifest_sha
                and previous.get("imported_original_blob_reference_assets")==counts["imported_original_blob_reference_assets"]
                and previous.get("imported_original_blob_reference_bytes")==counts["imported_original_blob_reference_bytes"]
                and previous.get("original_v1_transformation_actual_safe")==evidence(work/"original_v1_transformation_actual_safe.json"),
                "different_existing_reference_import_receipt_requires_review")
            return previous
        write_new_exact(import_path,receipt)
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
    parser.add_argument("--old-work", type=Path)
    for name in ("old-inventory-sha256","old-journal-sha256","old-prepared-sha256"):
        parser.add_argument("--"+name)
    args = parser.parse_args(argv)
    if args.command == "plan":
        print(json.dumps({"status": "OFFLINE_STAGE5_DATASET_DEPLOYMENT_PLAN", "dataset_ref": valid_ref(args.dataset_ref),
            "new_dataset_version_expected": 2, "license_name": "other", "public": False,
            "cloud_large_payload_bytes_required": 0, "requires_actual_formal_bundle_before_api": True,
            "old_stage4_state_reused": False, "network_or_api_action_performed": False})); return 0
    need(all((args.bundle_root, args.bundle_manifest_sha256, args.work, args.publisher_source, args.policy_source)),
        "prepare_requires_all_actual_paths_and_sha")
    os.umask(0o077)
    print(json.dumps(prepare_inputs(bundle_root=args.bundle_root, bundle_manifest_sha256=args.bundle_manifest_sha256,
        work=args.work, publisher_source=args.publisher_source, policy_source=args.policy_source,
        dataset_ref=args.dataset_ref,old_work=args.old_work,old_inventory_sha256=args.old_inventory_sha256,
        old_journal_sha256=args.old_journal_sha256,old_prepared_sha256=args.old_prepared_sha256), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
