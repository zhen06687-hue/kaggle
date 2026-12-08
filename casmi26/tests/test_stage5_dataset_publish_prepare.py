"""Offline source/scope/protocol tests with FakeBackend; no real auth or API."""
import importlib.util
import hashlib
import json
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT / "scripts/stage5_dataset_publish_prepare.py"
spec = importlib.util.spec_from_file_location("stage5_dataset_prepare", SCRIPT)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
PUBLISHER = PROJECT / "scripts/publish_stage4_kaggle.py"
POLICY = PROJECT / "src/utils/kaggle_gcs_endpoint14_policy.py"


def publisher():
    return M.scoped_publisher(PUBLISHER, POLICY, M.DEFAULT_REF)[0]


def manifest(p, source):
    assets = [{"path": path.name, "size_bytes": path.stat().st_size, "sha256": M.sha(path)}
        for path in sorted(source.iterdir())]
    return p.normalize_manifest({"dataset_ref": M.DEFAULT_REF, "public": False, "license_name": "other",
        "title": "Stage5 authored offline unit fixture", "bundle_manifest_sha256": assets[0]["sha256"], "assets": assets})


def test_scope_is_new_private_other_license_and_never_changes_original_source():
    before = PUBLISHER.read_bytes()
    p = publisher()
    raw = {"dataset_ref": M.DEFAULT_REF, "public": False, "license_name": "other", "title": "Stage5 test fixture",
        "bundle_manifest_sha256": "a" * 64, "assets": [{"path": "fixture.json", "size_bytes": 5, "sha256": "a" * 64}]}
    assert p.normalize_manifest(raw)["format"] == M.FORMAT
    for changed in ({"license_name": "CC0-1.0"}, {"dataset_ref": "zgs6666/casmi26-stage4-private-gpu-assets"},
        {"public": True}, {"assets": raw["assets"] * 2}):
        with pytest.raises(Exception):
            p.normalize_manifest({**raw, **changed})
    assert PUBLISHER.read_bytes() == before
    assert M.sha(PUBLISHER) == M.PUBLISHER_SHA256


def test_plan_import_never_imports_kaggle_or_contacts_services(monkeypatch, capsys):
    import socket
    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: pytest.fail("network used"))
    assert M.main(["plan"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["network_or_api_action_performed"] is False and result["cloud_large_payload_bytes_required"] == 0
    assert result["license_name"] == "other"


def prepare_fixture(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "actual_fixture.txt").write_text("authored test bytes, not real CASMI assets\n")
    asset = bundle / "actual_fixture.txt"
    doc = {"format": "casmi26-stage5-loose-offline-v1", "release_stage": "formal",
        "formal_release_evidence_verified": True, "model_scope": "5fold_ensemble", "python_target": "3.13",
        "torch_provider": "system_cuda", "candidate_count": 4230315,
        "files": [{"path": asset.name, "size_bytes": asset.stat().st_size, "sha256": M.sha(asset)}]}
    path = bundle / "stage5_bundle_manifest.json"
    path.write_text(json.dumps(doc))
    options = dict(bundle_root=bundle, bundle_manifest_sha256=M.sha(path), work=tmp_path / "stage5-publisher-unit",
        publisher_source=PUBLISHER, policy_source=POLICY,
        release_validator=lambda *a: {"validated": True, "authored_unit_fixture_not_actual_science": True})
    return options, path


def test_prepare_actual_leaf_bytes_and_bindings_then_detect_changed_entity(tmp_path):
    options, _ = prepare_fixture(tmp_path)
    result = M.prepare_inputs(**options)
    assert result["status"] == "STAGE5_ACTUAL_SOURCE_INVENTORY_PREPARED_NO_API"
    assert result["network_or_api_action_performed"] is False
    work = options["work"]
    inventory_sha = M.sha(work / "inventory.json")
    p, inventory, receipt = M.load_prepared(work, PUBLISHER, POLICY, expected_inventory_sha256=inventory_sha)
    assert inventory["license_name"] == "other" and receipt["assets"] == 2
    original = (work / "prepared_inputs_private.json").read_bytes()
    M.prepare_inputs(**options)
    assert (work / "prepared_inputs_private.json").read_bytes() == original
    (options["bundle_root"] / "actual_fixture.txt").write_text("changed after prepare")
    with pytest.raises(ValueError, match="source_entity_changed"):
        M.load_prepared(work, PUBLISHER, POLICY, expected_inventory_sha256=inventory_sha)


def test_development_or_bad_sha_bundle_never_prepares_api_inventory(tmp_path):
    options, path = prepare_fixture(tmp_path)
    with pytest.raises(ValueError, match="actual_bundle_manifest_pin"):
        M.prepare_inputs(**{**options, "bundle_manifest_sha256": "b" * 64})
    doc = json.loads(path.read_text())
    doc["release_stage"] = "development_rehearsal"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="formal_stage5_bundle"):
        M.prepare_inputs(**{**options, "bundle_manifest_sha256": M.sha(path)})
    assert not (options["work"] / "inventory.json").exists()


def test_private_leaf_and_old_work_rejected(tmp_path):
    options, _ = prepare_fixture(tmp_path)
    for work in (tmp_path / "stage4-v10-state", options["bundle_root"] / "stage5-state"):
        with pytest.raises(ValueError, match="isolated_new_stage5"):
            M.prepare_inputs(**{**options, "work": work})
    for relative in ("../escape", "submission.csv", "private/secret.txt", "/absolute"):
        with pytest.raises(ValueError):
            M.safe_bundle_file(options["bundle_root"], relative)


class FakeBackend:
    def __init__(self, p, inventory):
        self.p, self.inventory, self.info = p, inventory, None
        self.create_calls = 0
        self.ambiguous = False

    def upload_leaf(self, path, asset, *, resume, pending, on_started, on_confirmed):
        local = self.p.digests(path)
        start = {"path": str(path), "token": "unit-fake-not-a-real-token", "create_url": "https://storage.googleapis.com/unit-fixture",
            "request": {"name": path.name, "contentLength": asset["size_bytes"]}}
        on_started(start)
        proof = {**start, **self.probe_blob({}, asset["size_bytes"], local["md5_base64"]),
            "local_sha256": local["sha256"], "local_md5_base64": local["md5_base64"],
            "expected_content_length": asset["size_bytes"]}
        on_confirmed(proof)

    def probe_blob(self, proof, size, md5):
        return {"state": "COMPLETE", "completion_protocol_verified": True, "http_status": 200,
            "server_size_metadata_verified": True, "server_reported_size_bytes": size,
            "server_md5_verified": True, "server_sha256_verified": False}

    def dataset_info(self, ref):
        return self.info

    def publish_tokens(self, inventory, leaves, *, mode, version_notes=None):
        self.create_calls += 1
        self.info = {"ref": inventory["dataset_ref"], "version": 1, "is_private": True, "status": "READY",
            "files": [{"name": row["path"], "bytes": row["size_bytes"]} for row in inventory["assets"]]}
        if self.ambiguous:
            raise RuntimeError("authored lost response after accepted request")
        return {"ref": inventory["dataset_ref"], "status": "accepted"}


def test_actual_source_copy_is_remote_one_leaf_only_and_originals_retained(tmp_path):
    p = publisher()
    source = tmp_path / "source"
    source.mkdir()
    (source / "one.txt").write_text("one source")
    (source / "two.txt").write_text("two source")
    inventory = manifest(p, source)
    fake = FakeBackend(p, inventory)
    instance = p.Publisher(tmp_path / "stage5-pub", inventory,
        backend=M.StrictCompletionBackend(p, fake, M.DEFAULT_REF), reserve_bytes=0)
    copy = M.remote_source_copy(p, source)
    before = {row.name: row.read_bytes() for row in source.iterdir()}
    while not instance.status().get("ready_to_publish"):
        instance.upload_next(copy)
    assert instance.status()["local_transit_files"] == 0
    assert {row.name: row.read_bytes() for row in source.iterdir()} == before
    assert not list((tmp_path / "stage5-pub/transit").rglob("*.txt"))


def test_ambiguous_create_never_repeats_and_ready_projection_is_truthful(tmp_path):
    options, _ = prepare_fixture(tmp_path)
    M.prepare_inputs(**options)
    work = options["work"]
    p, inventory, _ = M.load_prepared(work, PUBLISHER, POLICY, expected_inventory_sha256=M.sha(work / "inventory.json"))
    fake = FakeBackend(p, inventory)
    fake.ambiguous = True
    instance = p.Publisher(work / "publisher", inventory,
        backend=M.StrictCompletionBackend(p, fake, M.DEFAULT_REF), reserve_bytes=0)
    copy = M.remote_source_copy(p, options["bundle_root"])
    while not instance.status().get("ready_to_publish"):
        instance.upload_next(copy)
    with pytest.raises(p.PublishError, match="ambiguous"):
        instance.publish(mode="create")
    assert fake.create_calls == 1 and instance.status()["status"] == "PUBLICATION_AMBIGUOUS"
    ready = instance.reconcile()
    assert ready["status"] == "DATASET_READY_INVENTORY_VERIFIED" and ready["dataset_version"] == 1
    instance.publish(mode="create")
    assert fake.create_calls == 1
    receipt = M.export_ready_receipt(instance, p, prepared_work=work, output=work / "safe_ready.json")
    serialized = json.dumps(receipt)
    assert "unit-fake-not-a-real-token" not in serialized and "create_url" not in serialized
    assert receipt["server_sha256_verified"] is False
    assert receipt["independent_gcs_size_md5_verified_for_all_leaves"] is True


def test_ready_requires_exact_version_names_and_sizes():
    p = publisher()
    inventory = p.normalize_manifest({"dataset_ref": M.DEFAULT_REF, "title": "Stage5 test inventory", "public": False,
        "license_name": "other", "bundle_manifest_sha256": "a" * 64,
        "assets": [{"path": "a.txt", "size_bytes": 8, "sha256": "a" * 64}]})
    info = {"ref": M.DEFAULT_REF, "version": 1, "is_private": True, "status": "READY", "files": [{"name": "a.txt", "bytes": 8}]}
    assert p.verify_ready(info, inventory, 1)["server_sha256_verified"] is False
    for bad in ({**info, "version": 2}, {**info, "files": [{"name": "a.txt", "bytes": 7}]}, {**info, "status": "PROCESSING"}):
        with pytest.raises(p.PublishError):
            p.verify_ready(bad, inventory, 1)


def test_sdk_check_requires_exact_loaded_origins_and_versions(tmp_path, monkeypatch):
    import sys
    import types
    site = tmp_path / "sdk-site"
    site.mkdir()
    class Distribution:
        def __init__(self, name, version):
            self.metadata, self.version = {"Name": name}, version
    distributions = [Distribution(name, version) for name, version in M.EXPECTED_SDK.items()]
    for name in list(sys.modules):
        if any(name == package or name.startswith(package + ".") for package in M.EXPECTED_SDK):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(M.metadata, "distributions", lambda **kw: iter(distributions))
    for name in M.EXPECTED_SDK:
        folder = site / name
        folder.mkdir()
        path = folder / "__init__.py"
        path.write_text("# authored SDK origin fixture only\n")
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(__file__=str(path)))
    checked = M.verify_loaded_sdk(site)
    assert checked["versions"] == M.EXPECTED_SDK
    assert checked["authentication_or_network_performed_by_check"] is False
    outside = tmp_path / "older_sdk.py"
    outside.write_text("# authored shadow fixture\n")
    monkeypatch.setitem(sys.modules, "kagglesdk.shadow", types.SimpleNamespace(__file__=str(outside)))
    with pytest.raises(ValueError, match="loaded_sdk_outside"):
        M.verify_loaded_sdk(site)
    monkeypatch.delitem(sys.modules, "kagglesdk.shadow")
    distributions[1].version = "0.1.38"
    with pytest.raises(ValueError, match="exact_reviewed_sdk"):
        M.verify_loaded_sdk(site)


def test_ready_export_refuses_stale_ready_when_fresh_server_not_ready(tmp_path):
    options, _ = prepare_fixture(tmp_path)
    M.prepare_inputs(**options)
    work = options["work"]
    p, inventory, _ = M.load_prepared(work, PUBLISHER, POLICY, expected_inventory_sha256=M.sha(work / "inventory.json"))
    fake = FakeBackend(p, inventory)
    instance = p.Publisher(work / "publisher", inventory,
        backend=M.StrictCompletionBackend(p, fake, M.DEFAULT_REF), reserve_bytes=0)
    copy = M.remote_source_copy(p, options["bundle_root"])
    while not instance.status().get("ready_to_publish"):
        instance.upload_next(copy)
    assert instance.publish(mode="create")["status"] == "DATASET_READY_INVENTORY_VERIFIED"
    fake.info = {**fake.info, "status": "PROCESSING"}
    with pytest.raises(p.PublishError, match="no_longer_ready"):
        M.export_ready_receipt(instance, p, prepared_work=work, output=work / "never_written.json")
    assert not (work / "never_written.json").exists()
