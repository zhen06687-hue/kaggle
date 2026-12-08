"""Concrete pool/row/ancestry boundaries; no fixture claims actual NN training."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.inference import stage5_membership_ancestry as A
from src.pipeline.stage4_evaluation import PUBLIC_MEMBERSHIP_FORMAT, TRAIN_MEMBERSHIP_POLICY
from src.retrieval.stage4_catalog import OnceSHA256Verifier


def pool(rows=(1, 2, 3), *, key="A" * 14, child=False):
    return [{"key": key, "smiles": "CCO", "formula": "C2H6O", "exact_mass": 46.04186,
        "row_ids": list(rows), "domain_row_ids": [1], "natural_row_ids": [2]}]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    return A.sha(path)


def test_actual_pool_digest_and_row_subset_do_not_accept_changed_identity_rows_or_digest():
    parent, child = pool(), pool((1, 2), child=True)
    proof = A.verify_subset(parent, child, parent_digest=A.pool_digest(A.canonical_pool(parent)),
        child_digest=A.pool_digest(A.canonical_pool(child, child=True)))
    assert proof["parent_spectra"] == 3 and proof["child_spectra"] == 2
    for mutated in [pool((1, 2), key="B" * 14), [{**child[0], "smiles": "CCC"}],
            [{**child[0], "row_ids": [1, 99], "natural_row_ids": [99]}]]:
        with pytest.raises(ValueError, match="actual parent|inherited"):
            A.verify_subset(parent, mutated, parent_digest=A.pool_digest(A.canonical_pool(parent)),
                child_digest=A.pool_digest(A.canonical_pool(mutated, child=True)))
    with pytest.raises(ValueError, match="digest changed"):
        A.verify_subset(parent, child, parent_digest="e" * 64, child_digest=A.pool_digest(A.canonical_pool(child, child=True)))


def _bundle(tmp_path):
    root = tmp_path
    ancestry = root / "membership_ancestry"; ancestry.mkdir()
    parent_pool, child_pool = pool(), pool((1, 2), child=True)
    parent_digest, child_digest = A.pool_digest(A.canonical_pool(parent_pool)), A.pool_digest(A.canonical_pool(child_pool, child=True))
    files, folds, provenance, bindings, sources = {}, [], [], {}, []
    def register(name, body=None):
        path = ancestry / name
        if body is not None:
            save(path, body)
        files[name] = {"sha256": A.sha(path), "size_bytes": path.stat().st_size}
        return files[name]["sha256"]
    for fold in range(5):
        base = {"metadata_sha256": "d" * 64, "raw_train_sha256": "e" * 64,
            "observed_cache_manifest_sha256": "f" * 64, "train_indices_sha256": "b" * 64,
            "excluded_training_folds": [fold]}
        parent_audit = f"fold_{fold}/parent_audit.json"; child_audit = f"fold_{fold}/child_audit.json"
        ps = register(parent_audit, {"fold": fold, "kind": "parent-fixture"})
        cs = register(child_audit, {"fold": fold, "kind": "child-fixture"})
        parent_sha, child_sha = format(fold + 1, "x") * 64, format(fold + 6, "x") * 64
        parent_report = {"formal_training_completed": True, "checkpoint_sha256": parent_sha,
            "training_provenance": {**base, "stage": 4, "training_audit_sha256": ps},
            "molecule_pool_sha256": parent_digest, "training_molecules": 1,
            "training_pool_verification": {"audited_spectra": 3, "provided_spectra": 3, "provided_molecules": 1,
                "formal_full_pool_verified": True}}
        audit = {"eligible_spectra": 2, "eligible_molecules": 1, "np_membership": {"candidate_manifest_sha256": "c" * 64}}
        initialization = {"parent_checkpoint_sha256": parent_sha}
        child_report = {"formal_training_completed": True, "checkpoint_sha256": child_sha,
            "training_provenance": {**base, "stage": 5, "training_audit_sha256": cs},
            "molecule_pool_sha256": child_digest, "training_molecules": 1,
            "pool_selection_audit": audit, "pool_selection_audit_sha256": A.digest(audit), "initialization": initialization}
        pn, cn = f"fold_{fold}/parent_report.json", f"fold_{fold}/child_report.json"
        pr, cr = register(pn, parent_report), register(cn, child_report)
        pp, cp = f"fold_{fold}/parent_pool.json.gz", f"fold_{fold}/child_pool.json.gz"
        A.write_pool(ancestry / pp, A.canonical_pool(parent_pool)); A.write_pool(ancestry / cp, A.canonical_pool(child_pool, child=True))
        register(pp); register(cp)
        folds.append({"fold": fold, "parent_checkpoint_sha256": parent_sha, "child_checkpoint_sha256": child_sha,
            "parent_checkpoint_actual_sha_verified_by_producer": True, "parent_report": pn, "child_report": cn,
            "parent_audit": parent_audit, "child_audit": child_audit, "parent_pool": pp, "child_pool": cp})
        provenance.append({"fold": fold, "retriever": {"checkpoint_sha256": child_sha, "training_provenance": child_report["training_provenance"]},
            "formula": {"training_provenance": {"metadata_sha256": "d" * 64}}})
        bindings[fold] = {"checkpoint_sha256": child_sha, "report_sha256": cr,
            "training_provenance": child_report["training_provenance"], "initialization": initialization,
            "pool_selection_audit_sha256": A.digest(audit)}
        sources.append({"fold": fold, "checkpoint_sha256": parent_sha, "training_report_sha256": pr,
            "training_audit_sha256": ps, "train_indices_sha256": "b" * 64,
            "actual_pool_digest_recomputed": True, "molecule_pool_sha256": parent_digest, "training_molecules": 1, "training_spectra": 3})
    np.save(ancestry / "reference_official_keys.npy", np.asarray(["C" * 14], dtype="S14")); register("reference_official_keys.npy")
    old_root = root / "public_train_membership"; old_root.mkdir()
    np.save(old_root / "keys.npy", np.asarray(["A" * 14, "C" * 14], dtype="S14"))
    index = {"inputs": {"clean_meta": {"sha256": "d" * 64}},
        "files": [{"name": "metadata.parquet", "sha256": "a" * 64, "size_bytes": 1}]}
    index_sha = save(root / "stage2/manifest.json", index)
    old = {"format": PUBLIC_MEMBERSHIP_FORMAT, "policy": TRAIN_MEMBERSHIP_POLICY,
        "metadata_sha256": "d" * 64, "identity_cache_manifest_sha256": "1" * 64, "identity_records_sha256": "2" * 64,
        "reference_index_manifest_sha256": index_sha, "reference_metadata_sha256": "a" * 64,
        "keys_sha256": A.sha(old_root / "keys.npy"), "keys_size_bytes": (old_root / "keys.npy").stat().st_size,
        "key_count": 2, "nn_training_union_molecules": 1, "allowed_reference_molecules": 1,
        "reference_rows": 1, "contains_all_public_reference_rows": True, "query_labels_used": False,
        "nn_training_sources": sources}
    old_sha = save(old_root / "manifest.json", old)
    document = {"format": A.FORMAT, "producer_source_sha256": A.sha(A.__file__), "folds": folds, "files": files,
        "old_membership_manifest_sha256": old_sha, "old_membership_keys_sha256": old["keys_sha256"],
        "metadata_sha256": "d" * 64, "identity_cache_manifest_sha256": "1" * 64, "identity_records_sha256": "2" * 64,
        "baseline_reference_manifest_sha256": index_sha, "baseline_reference_metadata_sha256": "a" * 64,
        "np_selector_catalog_manifest_sha256": "c" * 64, "reference_official_keys": "reference_official_keys.npy"}
    ancestry_sha = save(ancestry / "manifest.json", document)
    layout = {"training_membership_ancestry": {"root": "membership_ancestry", "manifest_sha256": ancestry_sha},
        "public_train_membership": {"root": "public_train_membership", "manifest_sha256": old_sha,
            **{key: old[key] for key in ("keys_sha256", "metadata_sha256", "identity_cache_manifest_sha256", "identity_records_sha256", "key_count")}},
        "reference_official_keys": "membership_ancestry/reference_official_keys.npy", "stage2_index": "stage2"}
    return layout, {"folds": provenance}, index, bindings, document


def test_runtime_adopts_actual_parent_sources_without_relabelling_or_modifying_old_bytes(tmp_path):
    layout, provenance, index, bindings, document = _bundle(tmp_path)
    old_bytes = {p.name: p.read_bytes() for p in (tmp_path / "public_train_membership").iterdir()}
    new_provenance = deepcopy(provenance)
    context = A.load_inherited_membership(tmp_path, layout, provenance, index, reference_rows=1,
        verifier=OnceSHA256Verifier(), child_bindings=bindings)
    assert context.training_keys == frozenset({"A" * 14, "C" * 14})
    proof = context.provenance["stage5_inherited_membership"]
    assert proof["old_nn_source_rows_relabelled"] is False
    assert [r["checkpoint_sha256"] for r in context.provenance["nn_training_sources"]] == [row["parent_checkpoint_sha256"] for row in document["folds"]]
    assert provenance == new_provenance
    assert {p.name: p.read_bytes() for p in (tmp_path / "public_train_membership").iterdir()} == old_bytes


@pytest.mark.parametrize("mutation", ["child", "parent", "report", "report_declaration", "pool_digest", "subset", "old_keys"])
def test_wrong_actual_child_parent_report_digest_subset_or_old_keys_are_rejected(tmp_path, mutation):
    layout, provenance, index, bindings, document = _bundle(tmp_path)
    directory = tmp_path / "membership_ancestry"
    if mutation == "child":
        bindings[0]["checkpoint_sha256"] = "f" * 64
    elif mutation == "parent":
        document["folds"][0]["parent_checkpoint_sha256"] = "f" * 64
    elif mutation == "report":
        (directory / "fold_0/parent_report.json").write_text("{}")
    elif mutation == "report_declaration":
        provenance["folds"][0]["retriever"]["source_report_sha256"] = "f" * 64
    elif mutation in {"pool_digest", "subset"}:
        name = "fold_0/child_pool.json.gz"
        path = directory / name; path.unlink()
        rows = pool((1, 2), child=True)
        if mutation == "subset":
            rows[0].update(row_ids=[1, 99], natural_row_ids=[99])
            report_path = directory / "fold_0/child_report.json"
            report = json.loads(report_path.read_text()); report["molecule_pool_sha256"] = A.pool_digest(A.canonical_pool(rows, child=True))
            save(report_path, report)
            document["files"]["fold_0/child_report.json"] = {"sha256": A.sha(report_path), "size_bytes": report_path.stat().st_size}
            bindings[0]["report_sha256"] = A.sha(report_path)
        else:
            rows[0]["exact_mass"] += .1
        A.write_pool(path, A.canonical_pool(rows, child=True))
        document["files"][name] = {"sha256": A.sha(path), "size_bytes": path.stat().st_size}
    elif mutation == "old_keys":
        np.save(tmp_path / "public_train_membership/keys.npy", np.asarray(["A" * 14, "B" * 14], dtype="S14"))
    if mutation not in {"report", "old_keys"}:
        layout["training_membership_ancestry"]["manifest_sha256"] = save(directory / "manifest.json", document)
    with pytest.raises(ValueError):
        A.load_inherited_membership(tmp_path, layout, provenance, index, reference_rows=1,
            verifier=OnceSHA256Verifier(), child_bindings=bindings)


def test_parent_pool_is_rebuilt_from_actual_metadata_and_rowset_before_child_selection(tmp_path):
    indices = tmp_path / "allowed_rows.parquet"
    pl.DataFrame({"row_id": [1, 2, 3]}).write_parquet(indices)
    frame = pl.DataFrame({"row_id": [1, 2, 3], "official_key": ["A" * 14] * 3,
        "normalized_smiles": ["CCO"] * 3, "formula": ["C2H6O"] * 3, "exact_mass": [46.04186] * 3,
        "ingest_lib": ["enveda-180", "riken", "unselected"], "instrument_type": ["timsTOF", "QTOF", "QTOF"], "is_clean": [True] * 3})
    expected = pool()
    report = {"formal_training_completed": True, "training_provenance": {"train_indices_sha256": A.sha(indices), "excluded_training_folds": [0]},
        "molecule_pool_sha256": A.pool_digest(A.canonical_pool(expected)), "training_molecules": 1,
        "training_pool_verification": {"audited_spectra": 3, "provided_spectra": 3, "formal_full_pool_verified": True}}
    molecules, keys = A.rebuild_parent_molecules(frame, indices, report, fold=0)
    assert keys == frozenset({"A" * 14}) and A.canonical_pool(molecules) == A.canonical_pool(expected)
    from src.pipeline.stage5_training import build_stage5_pool
    selected, audit = build_stage5_pool(molecules, frame.iter_rows(named=True), np_membership_keys=set())
    assert selected[0].row_ids == [1, 2] and audit["eligible_spectra"] == 2
    with pytest.raises(ValueError):
        A.rebuild_parent_molecules(frame.filter(pl.col("row_id") != 3), indices, report, fold=0)


def ppm_fixture(tmp_path, *, purpose="production_all_clean", excluded=()):
    from src.reranker.metfrag_shield import AsymmetricPPMModel
    model = AsymmetricPPMModel(location_ppm=.1, sigma_left_ppm=.5, sigma_right_ppm=.8, empirical_mean_ppm=.1,
        molecules=250, excluded_folds=tuple(excluded), purpose=purpose, training_manifest_sha256="c" * 64,
        training_keys_sha256="d" * 64, by_polarity={}, diagnostics={})
    path = tmp_path / "ppm_model.json"; save(path, model.report())
    manifest = {"layout": {"ppm_model": {"path": path.name, "training_manifest_sha256": "c" * 64,
        "purpose": "production_all_clean", "molecules": 250}},
        "files": [{"path": path.name, "role": "config", "sha256": A.sha(path), "size_bytes": path.stat().st_size}]}
    return model, path, manifest


def test_production_ppm_loads_real_same_physical_model_and_all_clean_population(tmp_path):
    from src.inference.stage5_bundle import load_production_ppm
    original, path, manifest = ppm_fixture(tmp_path)
    ppm, proof = load_production_ppm(tmp_path, manifest, OnceSHA256Verifier())
    assert ppm.report() == original.report() and proof["report_sha256"] == A.sha(path)
    assert ppm.log_likelihood(1.2) == original.log_likelihood(1.2)
    assert proof["molecules"] == 250 and proof["excluded_folds"] == []


@pytest.mark.parametrize("failure", ["cv_scope", "excluded_fold", "report_hash", "training_hash", "population"])
def test_production_ppm_rejects_wrong_scope_hash_or_population(tmp_path, failure):
    from src.inference.stage5_bundle import load_production_ppm
    _, path, manifest = ppm_fixture(tmp_path, purpose="cv" if failure == "cv_scope" else "production_all_clean",
        excluded=(0,) if failure in {"cv_scope", "excluded_fold"} else ())
    if failure == "report_hash":
        path.write_text(path.read_text() + " ")
    elif failure == "training_hash":
        manifest["layout"]["ppm_model"]["training_manifest_sha256"] = "b" * 64
    elif failure == "population":
        manifest["layout"]["ppm_model"]["molecules"] = 249
    with pytest.raises(ValueError):
        load_production_ppm(tmp_path, manifest, OnceSHA256Verifier())
