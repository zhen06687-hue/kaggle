"""Small synthetic fixtures for the metadata transport boundary."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(tmp_path, suffix=".json"):
    evidence = tmp_path / ("producer" + suffix)
    evidence.write_bytes(b'{"recorded_input_sha256":"' + b"a" * 64 + b'"}\n')
    context = tmp_path / "context.json"
    context.write_text(json.dumps({
        "source_registry": {"unit-only": {
            "actual_payload": {"path": str(tmp_path / "not-transported-library.parquet"),
                               "sha256": "b" * 64, "size_bytes": 999},
            "receipt": {"path": str(evidence), "sha256": digest(evidence)},
        }},
        "producers": [{"receipt": {"path": str(evidence), "sha256": digest(evidence)}}],
    }))
    args = SimpleNamespace(context=context, output=tmp_path / "packet", code=[])
    return evidence, context, args


def mapped_args(packet, result, tmp_path):
    return SimpleNamespace(packet_root=packet,
                           packet_manifest_sha256=result["packet_manifest_sha256"],
                           output=tmp_path / "mapped-context.json")


def test_transports_original_receipt_bytes_and_remaps_only_context(tmp_path):
    pack = load("package_stage5_source_context")
    mapper = load("remap_stage5_source_context_packet")
    evidence, _, args = fixture(tmp_path)
    result = pack.run(args)
    receipt_bytes = evidence.read_bytes()
    mapped = mapper.run(mapped_args(args.output, result, tmp_path))
    context = json.loads(Path(mapped["context_path"]).read_text())
    transported = Path(context["producers"][0]["receipt"]["path"])
    assert transported.read_bytes() == receipt_bytes
    assert mapped["actual_evidence_files_verified"] == 1
    assert mapped["formal_compliance_receipt_created"] is False
    assert mapped["actual_dev_bundle_verified"] is False
    source = context["source_registry"]["unit-only"]
    assert "actual_payload" not in source
    assert source["original_verified_payload_location"]["not_copied_in_metadata_packet"] is True
    assert not list(args.output.rglob("*.parquet"))


def test_rejects_model_and_table_payloads_before_archive_creation(tmp_path):
    pack = load("package_stage5_source_context")
    _, _, args = fixture(tmp_path, ".ckpt")
    with pytest.raises(ValueError, match="payload/model/table"):
        pack.run(args)
    assert not args.output.with_suffix(".tar.gz").exists()


def test_deployed_member_byte_drift_cannot_create_mapped_context(tmp_path):
    pack = load("package_stage5_source_context")
    mapper = load("remap_stage5_source_context_packet")
    _, _, args = fixture(tmp_path)
    result = pack.run(args)
    manifest = json.loads((args.output / "source_context_packet_manifest.json").read_text())
    (args.output / manifest["evidence"][0]["path"]).write_bytes(b"different actual bytes")
    mapped = mapped_args(args.output, result, tmp_path)
    with pytest.raises(ValueError, match="delivered evidence bytes differ"):
        mapper.run(mapped)
    assert not mapped.output.exists()


def test_pinned_manifest_drift_cannot_create_mapped_context(tmp_path):
    pack = load("package_stage5_source_context")
    mapper = load("remap_stage5_source_context_packet")
    _, _, args = fixture(tmp_path)
    result = pack.run(args)
    with (args.output / "source_context_packet_manifest.json").open("a") as stream:
        stream.write(" ")
    mapped = mapped_args(args.output, result, tmp_path)
    with pytest.raises(ValueError, match="manifest SHA differs"):
        mapper.run(mapped)
    assert not mapped.output.exists()


def test_unverified_artifact_reference_and_unsafe_paths_are_rejected(tmp_path):
    mapper = load("remap_stage5_source_context_packet")
    with pytest.raises(ValueError, match="explicitly verified"):
        mapper.remap({"path": str(tmp_path / "unknown.json"), "sha256": "a" * 64}, {})
    for path in ("../outside.json", "/absolute.json", "a\\b.json"):
        with pytest.raises(ValueError, match="Unsafe packet path"):
            mapper.safe(tmp_path, path)


def test_output_context_is_exclusive_and_existing_receipt_is_preserved(tmp_path):
    pack = load("package_stage5_source_context")
    mapper = load("remap_stage5_source_context_packet")
    _, _, args = fixture(tmp_path)
    result = pack.run(args)
    mapped = mapped_args(args.output, result, tmp_path)
    mapped.output.write_text("existing audit record\n")
    with pytest.raises(FileExistsError):
        mapper.run(mapped)
    assert mapped.output.read_text() == "existing audit record\n"
