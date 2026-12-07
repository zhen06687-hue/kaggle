"""Canonical properties packaging gates; metadata fixtures are not GPU proof."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from src.inference import stage4_bundle as b
from stage4_properties_fixture import attach_properties_overlay, BASE_SHA, FINGERPRINT_SHA


def row():
    old = bytes(533); new = b"\x01" + bytes(532)
    return dict(catalog_row_id=2, key="A" * 14, old_mass=358.1922, new_mass=359.1897,
        smiles_sha256=hashlib.sha256(b"synthetic serialized candidate").hexdigest(),
        old_fingerprint_sha256=hashlib.sha256(old).hexdigest(),
        new_fingerprint_sha256=hashlib.sha256(new).hexdigest(), new_fingerprint_hex=new.hex(),
        fingerprint_bit_difference=1, old_np_likeness=1., new_np_likeness=1.25,
        old_formula="C17H27FO6", new_formula="C17H27FO6")


def fixture(tmp_path):
    manifest = {"files": []}
    description = attach_properties_overlay(tmp_path, manifest, rows=[row()])
    wrapper = tmp_path / description["path"]
    return wrapper, manifest, description


def collect(wrapper, manifest):
    return b.collect_catalogue_properties_overlay(wrapper, b.file_sha256(wrapper),
        catalog_sha256=manifest["catalog_manifest_sha256"],
        embedding_sha256=manifest["embedding_manifest_sha256"], candidate_count=manifest["candidate_rows"],
        checkpoint_sha256_by_fold={fold: "a" * 64 for fold in range(5)},
        mechanical_fingerprints_sha256=FINGERPRINT_SHA)


def update_proof(wrapper, change):
    document = json.loads(wrapper.read_text())
    proof_path = wrapper.parent / document["producer_proof"]["path"]
    proof = json.loads(proof_path.read_text()); change(proof)
    proof_path.write_text(json.dumps(proof, sort_keys=True))
    document["producer_proof"]["sha256"] = b.file_sha256(proof_path)
    wrapper.write_text(json.dumps(document, sort_keys=True))


def test_audit_plain_fingerprint_difference_does_not_force_model_or_vector_replacement(tmp_path):
    wrapper, manifest, description = fixture(tmp_path)
    sentinel = tmp_path / "original_large_vectors"; sentinel.write_bytes(b"keep original vector bytes")
    before = b.file_sha256(sentinel)
    metadata, assets = collect(wrapper, manifest)
    assert metadata["corrected_rows"] == 1
    assert metadata["fingerprint_policy"] == "frozen_model_mechanics_retained_v1"
    assert metadata["embedding_patches"] == {}
    assert metadata["base_catalog_manifest_sha256"] == BASE_SHA
    assert len(assets) == 3
    assert b.file_sha256(sentinel) == before
    assert b.verify_catalogue_properties_overlay(tmp_path, manifest)["base_artifacts_rewritten"] is False
    assert description["properties_sha256"] != description["sha256"]


@pytest.mark.parametrize("change", [
    lambda p: p.update(actual_checked_rows=0),
    lambda p: p.update(native_fingerprint_equal_index_rows=0),
    lambda p: p.update(graph_components_equal_original_producer_rows=0),
    lambda p: p.update(index_mechanical_fingerprints_full_sha_verified_this_run=False),
    lambda p: p.update(all_base_vectors_retained=False),
    lambda p: p.update(all_base_index_files_unmodified=False),
    lambda p: p.update(trained_weights_unmodified=False),
    lambda p: p.update(molecular_forward_executed=True),
    lambda p: p.update(cuda_inference_executed=True),
    lambda p: p.update(vector_patch_required=True),
    lambda p: p.update(property_audit_overlay_sha256="f" * 64),
    lambda p: p.update(index_mechanical_fingerprints_sha256="a" * 64),
    lambda p: p["row_checks"][0].update(native_fp_equals_original_index=False),
    lambda p: p["row_checks"][0].update(graph_components_equal_original_producer=False),
    lambda p: p["row_checks"][0].update(smiles_sha256="f" * 64),
    lambda p: p["row_checks"][0].update(index_fingerprint_sha256="f" * 64),
])
def test_retained_policy_rejects_rehashed_but_incomplete_or_mismatched_actual_mechanics_proof(tmp_path, change):
    wrapper, manifest, _ = fixture(tmp_path)
    update_proof(wrapper, change)
    with pytest.raises(ValueError): collect(wrapper, manifest)


def test_overlay_closure_requires_the_actual_three_assets_in_the_file_inventory(tmp_path):
    _, manifest, _ = fixture(tmp_path)
    assert b.verify_catalogue_properties_overlay(tmp_path, manifest)["embedding_patch_files"] == 0
    bad = deepcopy(manifest)
    bad["files"] = [record for record in bad["files"] if not record["path"].endswith("producer.json")]
    with pytest.raises(ValueError, match="actual bound bundle asset"):
        b.verify_catalogue_properties_overlay(tmp_path, bad)
    bad = deepcopy(manifest); bad["catalogue_mass_overlay_sha256"] = "a" * 64
    with pytest.raises(ValueError): b.verify_catalogue_properties_overlay(tmp_path, bad)


def test_overlay_relative_references_cannot_escape_or_follow_symlinks(tmp_path):
    wrapper, manifest, _ = fixture(tmp_path)
    document = json.loads(wrapper.read_text())
    document["properties"]["path"] = "../outside.json"
    wrapper.write_text(json.dumps(document))
    with pytest.raises(ValueError): collect(wrapper, manifest)
    wrapper, manifest, _ = fixture(tmp_path)
    document = json.loads(wrapper.read_text())
    original = wrapper.parent / "properties.json"
    (wrapper.parent / "linked.json").symlink_to(original)
    document["properties"]["path"] = "linked.json"
    wrapper.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="Symlink"): collect(wrapper, manifest)


def test_overlay_spec_requires_one_unambiguous_source_and_sha(tmp_path):
    wrapper, manifest, description = fixture(tmp_path)
    expected = (wrapper, description["sha256"])
    assert b._overlay_spec({"mass_overlay": str(wrapper), "mass_overlay_sha256": description["sha256"]}) == expected
    assert b._overlay_spec({"candidate_catalog": {"mass_overlay": str(wrapper), "mass_overlay_sha256": description["sha256"]}}) == expected
    with pytest.raises(ValueError, match="Conflicting"):
        b._overlay_spec({"mass_overlay": str(wrapper), "mass_overlay_sha256": description["sha256"],
            "candidate_catalog": {"mass_overlay": str(wrapper), "mass_overlay_sha256": "f" * 64}})
    with pytest.raises(ValueError): b._overlay_spec({})


def test_cv_correction_digest_cannot_be_replaced_by_an_unmatched_production_artifact():
    from test_stage4_bundle import release_fixture
    evidence, kwargs = release_fixture()
    evidence["feature_algorithm_config"]["catalogue_mass_overlay_sha256"] = "a" * 64
    evidence["feature_algorithm_config_sha256"] = b._algorithm_digest(evidence["feature_algorithm_config"])
    with pytest.raises(ValueError): b.validate_release_evidence(evidence, **kwargs, mass_overlay_sha256="b" * 64)
    assert b.validate_release_evidence(evidence, **kwargs, mass_overlay_sha256="a" * 64) is evidence
