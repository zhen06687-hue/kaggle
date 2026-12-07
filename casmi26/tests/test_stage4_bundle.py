"""Release gates and the fresh full-test bootstrap, without fake GPU claims."""
from copy import deepcopy
import errno
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import shutil
import zipfile

import pytest

from src.inference import stage4_bundle as b
from src.retrieval.stage4_catalog import OnceSHA256Verifier
from stage4_properties_fixture import attach_properties_overlay

SHA = "a" * 64
AUDIT = "b" * 64


def bound(fold=0):
    return {**{k: AUDIT if k == "training_audit_sha256" else SHA for k in b.BINDING_KEYS},
            "excluded_training_folds": [fold]}


def nn_report():
    config = dict(batch_size=256, pretrain_epochs=6, finetune_epochs=3, max_spectra=8,
        smoke_seconds=None, smoke_steps=None, fingerprint_pos_weight=20., fingerprint_weight=1.,
        fingerprint_bce_weight=1., fingerprint_tanimoto_weight=1., fingerprint_cosine_weight=0.)
    targets = {p: {"molecules": 100, "spectra": 300, "windows": 120} for p in ("pretrain", "domain_finetune")}
    rows = [{"phase": p, "epoch": e, "all_molecules_covered": True, "all_spectra_covered": True,
        "expected": targets[p], "molecules_covered": 100, "spectra_covered": 300,
        "training_windows": 120} for p, n in (("pretrain", 6), ("domain_finetune", 3)) for e in range(1, n + 1)]
    return dict(kind="stage4_retriever_training_completed", formal_training_completed=True,
        training_provenance=bound(), checkpoint_sha256=SHA, config=config, molecule_pool_sha256=SHA,
        completed_phases=["pretrain", "domain_finetune"],
        training_progress={"phase_index": 2, "epoch_index": 0, "next_batch": 0}, optimizer_steps=9,
        training_pool_verification=dict(scope="full_audited_fold", formal_full_pool_verified=True,
            audited_spectra=300, provided_spectra=300, provided_molecules=100,
            audit_sha256=AUDIT, train_indices_sha256=SHA), training_molecules=100,
        epoch_coverage=rows, phase_targets=targets,
        implementation_binding={name: SHA for name in b.NN_IMPLEMENTATION_SOURCES})


def cf_report():
    cache = dict(truth_candidate_injection=False, legacy_cache_modified=False,
        eligible_training_molecules=65, audited_training_molecules=100,
        example_manifest_sha256=SHA, sqlite_sha256=SHA, eligible_pool_sha256=SHA,
        sqlite_entity=[1, 2, 3], adopted_preparation_fields={"scope": "source_metadata"})
    binding = bound()
    binding["stage4_formula_cache_binding"] = {k: v for k, v in cache.items() if k not in ("sqlite_entity", "adopted_preparation_fields")}
    return dict(kind="stage4_formula_epoch_training", formal_training_completed=True,
        complete_schedule=True, execution_mode="cuda_bf16", training_provenance=binding,
        checkpoint_sha256=SHA, stage4_config={"epochs": 5, "batch_size": 64, "smoke_seconds": None},
        actual_batch_size=64, eligible_training_molecules=65, training_candidate_coverage=cache,
        formula_examples_manifest_sha256=SHA, config={"steps": 10, "smoke_seconds": None},
        optimizer_steps=10, progress={"phase_index": 1, "epoch_index": 0, "next_batch": 0, "optimizer_steps": 10},
        completed_epochs=[dict(epoch=i, molecules_optimized=65, optimizer_batches=2,
            replacement_sampling=False, eligible_pool_sha256=SHA, tail_batch_size=1) for i in range(5)])


def check_nn(report):
    return b.validate_retriever_report(report, fold=0, checkpoint_sha256=SHA, audit_sha256=AUDIT)


def check_cf(report):
    return b.validate_formula_report(report, fold=0, checkpoint_sha256=SHA, audit_sha256=AUDIT)


def test_complete_epochs_are_not_cv_or_gpu_proofs():
    nn, cf = check_nn(nn_report()), check_cf(cf_report())
    assert nn["complete_molecule_epochs"] == {"pretrain": 6, "domain_finetune": 3}
    assert nn["config"]["max_spectra"] == 8
    assert cf["completed_molecular_epochs"] == 5
    assert cf["eligible_training_molecules"] == 65
    assert cf["exporter_rehashed_training_sqlite"] is False
    assert "full_five_fold_cv_completed" not in nn


@pytest.mark.parametrize("change", [
    lambda r: r.update(formal_training_completed=False),
    lambda r: r["config"].update(smoke_seconds=30),
    lambda r: r["config"].update(pretrain_epochs=5),
    lambda r: r["config"].update(batch_size=128),
    lambda r: r["config"].update(fingerprint_pos_weight=1),
    lambda r: r["training_pool_verification"].update(provided_spectra=30),
    lambda r: r["epoch_coverage"][-1].update(all_spectra_covered=False),
    lambda r: r["epoch_coverage"].pop(),
    lambda r: r["training_provenance"].update(excluded_training_folds=[]),
    lambda r: r["training_progress"].update(next_batch=1),
    lambda r: r.update(implementation_binding={}),
])
def test_nn_rejects_incomplete_or_subset_training(change):
    report = nn_report(); change(report)
    with pytest.raises(ValueError): check_nn(report)


@pytest.mark.parametrize("change", [
    lambda r: r["stage4_config"].update(epochs=4),
    lambda r: r.update(execution_mode="cpu"),
    lambda r: r["training_candidate_coverage"].update(truth_candidate_injection=True),
    lambda r: r["training_candidate_coverage"].update(sqlite_sha256="c"*64),
    lambda r: r["completed_epochs"][-1].update(molecules_optimized=64),
    lambda r: r["completed_epochs"][-1].update(replacement_sampling=True),
    lambda r: r["progress"].update(optimizer_steps=9),
])
def test_cf_rejects_incomplete_or_wrong_cache(change):
    report = cf_report(); change(report)
    with pytest.raises(ValueError): check_cf(report)


def release_fixture():
    from src.pipeline.stage4_features import source_membership_policy
    metric = lambda n: dict(molecules=n, mrr_at_25=.2, recall_at_1=.1, recall_at_25=.4)
    models = [{"fold": f, "retriever": {"checkpoint_sha256": SHA}, "formula": {"checkpoint_sha256": AUDIT}} for f in range(5)]
    ranker = {k: SHA for k in ("model_sha256", "metadata_sha256", "feature_schema_sha256")}
    algorithm = dict(format="casmi26-stage4-feature-algorithm-config-v2", engine_options={}, stage2_config={},
        virtual_np={"enabled": True, "policy": "deterministic_bounded_work_v1", "max_parent_rows": 8,
            "max_reaction_calls": 64, "round_robin_rules": True},
        execution_reuse_policy={"query_formula": "observed_digest_once",
            "neural_scores": "query_observation_and_candidate_representation_once",
            "view_sensitive_evidence": "recomputed_under_actual_reference_mask",
            "metfrag": "unique_union_of_each_view_top80"},
        metfrag={"enabled": True}, fingerprint_calibration={"pos_weight": 20.},
        catalogue_mass_overlay_policy=b.PROPERTIES_OVERLAY_POLICY, catalogue_mass_overlay_sha256=None,
        source_membership_policy=source_membership_policy())
    evidence = dict(format="casmi26-stage4-release-evidence-v1", status="STAGE4_FIVE_FOLD_EVALUATED",
        full_five_fold_cv_completed=True, synthetic=False, candidate_db_manifest_sha256=SHA,
        embedding_manifest_sha256=AUDIT, nn_checkpoint_sha256_by_fold={str(f): SHA for f in range(5)},
        formula_checkpoint_sha256_by_fold={str(f): AUDIT for f in range(5)},
        expanded_cv={"overall": metric(1250), "by_fold": {str(f): metric(250) for f in range(5)}},
        np_views={**{key: {**metric(250), "by_fold": {str(f): metric(50) for f in range(5)}}
            for key in ("np_class1", "np_class2", "np_class3")}, "realistic_np_mrr_at_25": .2,
            "weights": {"NP_CLASS_1": .17, "NP_CLASS_2": .5, "NP_CLASS_3": .33},
            "weights_origin": "user_hypothesis_not_verified_hidden_distribution"},
        ranker=ranker, evaluation_mode="exploratory_level2_crossfit", strict_nested=False,
        level2_crossfit_unbiased=False, source_evaluation_summary_sha256=SHA,
        feature_algorithm_config=algorithm, feature_algorithm_config_sha256=b._algorithm_digest(algorithm))
    return evidence, dict(model_proofs=models, catalog_sha256=SHA, embedding_sha256=AUDIT, ranker_manifest=ranker)


def test_real_cv_requires_exact_models_counts_and_honest_stacking_label():
    evidence, kwargs = release_fixture()
    assert b.validate_release_evidence(evidence, **kwargs) is evidence
    for mutate in (lambda e: e.update(synthetic=True),
                   lambda e: e["expanded_cv"]["overall"].update(molecules=1249),
                   lambda e: e["nn_checkpoint_sha256_by_fold"].update({"2": "c"*64}),
                   lambda e: e.update(level2_crossfit_unbiased=True),
                   lambda e: e.update(evaluation_mode="strict_nested", strict_nested=True),
                   lambda e: e["np_views"].update(weights_origin="confirmed_hidden_truth"),
                   lambda e: e.update(source_evaluation_summary_sha256=None),
                   lambda e: e["feature_algorithm_config"]["engine_options"].update(enable_network=False),
                   lambda e: e.update(feature_algorithm_config_sha256="c"*64)):
        broken = deepcopy(evidence); mutate(broken)
        with pytest.raises(ValueError): b.validate_release_evidence(broken, **kwargs)


def test_new_index_manifest_requires_cv_binding_and_five_separate_latent_spaces():
    models = {f: {"retriever": {"checkpoint_sha256": SHA}} for f in range(5)}
    catalog = {"rows": 4, "files": {"keys.npy": {"sha256": SHA}}}
    embedded = dict(format="casmi26-stage4-fold-catalogue-v1", purpose="fold_bound_cv_and_deployment",
        cv_use_allowed=True, latent_vectors_averaged=False, rows=4, shape=[4, 256], row_keys_sha256=SHA,
        folds=[dict(fold=f, checkpoint_sha256=SHA, normalized=True,
            training_provenance={"excluded_training_folds": [f]}) for f in range(5)])
    assert len(b.validate_embedding_manifest(embedded, catalog, models)) == 5
    for mutate in (lambda e: e.update(purpose="test_deployment_only", cv_use_allowed=False),
                   lambda e: e.update(dimension=128),
                   lambda e: e.update(shape=[4]),
                   lambda e: e.update(latent_vectors_averaged=True),
                   lambda e: e["folds"][2]["training_provenance"].update(excluded_training_folds=[1])):
        broken = deepcopy(embedded); mutate(broken)
        with pytest.raises(ValueError): b.validate_embedding_manifest(broken, catalog, models)


def producer_fixture():
    import inspect
    from src.retrieval import stage4_embeddings as encoder
    from src.data.stage3_graph_cache import source_bindings
    project = Path(__file__).resolve().parents[1]
    models = {f: {"retriever": {"checkpoint_sha256": SHA, "training_provenance": bound(f),
        "source_report_sha256": SHA}} for f in range(5)}
    folds = [dict(fold=f, checkpoint_sha256=SHA, training_audit_sha256=AUDIT,
        training_report_sha256=SHA, training_provenance=bound(f), stage4_formal_evidence={"formal_training_completed": True})
        for f in range(5)]
    producer = dict(format="casmi26-stage4-fold-catalogue-v1", candidate_db_cv_manifest_sha256=SHA,
        row_keys_sha256=SHA, rows=4, precision="bf16", mechanical_graph=source_bindings(), folds=folds,
        mechanical_fingerprints_sha256=SHA, fold_models_manifest_sha256=SHA,
        implementation_sha256=b.file_sha256(project / "src/retrieval/stage4_embeddings.py"),
        new_numeric_graph_source_sha256=hashlib.sha256(inspect.getsource(encoder.catalogue_graph_record).encode()).hexdigest())
    embedded = {k: deepcopy(producer[k]) for k in ("format", "candidate_db_cv_manifest_sha256", "row_keys_sha256", "rows", "precision", "mechanical_graph", "folds")}
    embedded.update(binding_sha256=b._algorithm_digest(producer), complete=True, actual_cuda=True,
        formal_five_fold_models_verified=True, new_weights_encoded=True, old_learned_vectors_reused=False,
        mechanical_fingerprints={"sha256": SHA})
    return producer, embedded, models, project


def test_encoder_source_and_producer_receipt_are_bound_after_shard_pruning():
    producer, embedded, models, project = producer_fixture()
    result = b.validate_embedding_producer(producer, embedded, models, project_root=project)
    assert result["producer_receipt_verified"] and not result["redundant_shard_data_required"]
    # The real producer changes only final pruning observations; the immutable
    # receipt and final array hashes remain the release's source/model binding.
    embedded.update(shard_pruning_complete=True, new_shard_data_bytes_pruned_this_run=4096)
    assert b.validate_embedding_producer(producer, embedded, models, project_root=project) == result


@pytest.mark.parametrize("change", [
    lambda p: p.update(implementation_sha256="c"*64),
    lambda p: p.update(new_numeric_graph_source_sha256="c"*64),
    lambda p: p["mechanical_graph"].update(helper_source_sha256="c"*64),
    lambda p: p["folds"][1].update(training_report_sha256="c"*64),
    lambda p: p["folds"][2]["training_provenance"].update(excluded_training_folds=[1]),
])
def test_encoder_receipt_cannot_relabel_another_source_or_weights(change):
    producer, embedded, models, project = producer_fixture()
    change(producer)
    embedded["binding_sha256"] = b._algorithm_digest(producer)
    embedded["folds"] = deepcopy(producer["folds"])
    embedded["mechanical_graph"] = deepcopy(producer["mechanical_graph"])
    with pytest.raises(ValueError): b.validate_embedding_producer(producer, embedded, models, project_root=project)


def test_encoder_receipt_and_actual_cuda_completion_are_both_required():
    producer, embedded, models, project = producer_fixture()
    for field, value in (("complete", False), ("actual_cuda", False), ("binding_sha256", "c"*64)):
        bad = deepcopy(embedded); bad[field] = value
        with pytest.raises(ValueError): b.validate_embedding_producer(producer, bad, models, project_root=project)


def test_final_checkpoint_cannot_diverge_from_its_report_or_include_optimizer(tmp_path):
    import torch
    from src.models.jestr_mist_retriever import GRAPH_FEATURE_SCHEMA_VERSION
    nn = nn_report(); proof = check_nn(nn)
    payload = dict(formal_training_completed=True, training_provenance=proof["training_provenance"],
        spectrum={"x": torch.ones(1)}, molecular={"x": torch.ones(1)},
        completed_phases=nn["completed_phases"], stage4_epoch_coverage=nn["epoch_coverage"],
        implementation_binding=nn["implementation_binding"], graph_feature_schema=GRAPH_FEATURE_SCHEMA_VERSION,
        config={**nn["config"], "pretrain_steps": 6, "finetune_steps": 3, "batch_size": 128})
    path = tmp_path / "weights.pt"; torch.save(payload, path)
    with pytest.raises(ValueError, match="epoch report"): b._validate_checkpoint(path, nn, "retriever", proof)
    payload["optimizer"] = {}; torch.save(payload, path)
    with pytest.raises(ValueError, match="optimizer state"): b._validate_checkpoint(path, nn, "retriever", proof)
    cf = cf_report(); cf_proof = check_cf(cf)
    payload = dict(formal_training_completed=True, training_provenance=cf_proof["training_provenance"],
        formula={"x": torch.ones(1)}, version="obsolete")
    torch.save(payload, path)
    with pytest.raises(ValueError, match="epoch/cache binding"): b._validate_checkpoint(path, cf, "formula", cf_proof)


def test_explicit_source_closure_compiles_without_executing_old_stage3_builder():
    project = Path(__file__).resolve().parents[1]
    names = b._source_allowlist(project)
    assert set(b.STAGE4_SOURCES).issubset(names)
    assert "src/denovo/__init__.py" in names
    assert len(names) == len(set(names))
    for name in names:
        if name.endswith(".py"): compile((project / name).read_bytes(), name, "exec")


@pytest.mark.parametrize("name", ["../escape", "./x", "/x", "dir//x", "dir/../x", "dir\\x", ""])
def test_asset_rejects_noncanonical_paths(tmp_path, name):
    with pytest.raises(ValueError): b._asset(tmp_path, name, must_exist=False)


def test_asset_rejects_symlink_components(tmp_path):
    (tmp_path / "real").mkdir(); (tmp_path / "real/x").write_text("x")
    (tmp_path / "link").symlink_to(tmp_path / "real", target_is_directory=True)
    with pytest.raises(ValueError, match="Symlink"): b._asset(tmp_path, "link/x")


def tiny_release(tmp_path):
    asset = tmp_path / "asset.bin"; asset.write_bytes(b"actual data bytes")
    from src.pipeline.stage4_features import dataset_feature_contract
    contract = dataset_feature_contract()
    manifest = dict(format=b.FORMAT, manifest_version=2, python_target=b.PYTHON_TARGET, rdkit_runtime=b.EXPECTED_RDKIT_VERSION,
        torch_provider="system_cuda", model_scope=b.MODEL_SCOPE, formal_training_and_cv_verified=True,
        public_commit_shortcut_allowed=False, fallback_predictions_allowed=False, candidate_rows=5,
        feature_schema_version=contract['schema_version'],feature_schema_sha256=contract['schema_sha256'],
        source_membership_policy_sha256=contract['source_membership_policy_sha256'],
        files=[dict(path=asset.name, sha256=b.file_sha256(asset), size_bytes=asset.stat().st_size, role="catalog")])
    attach_properties_overlay(tmp_path, manifest)
    path = tmp_path / b.MANIFEST_NAME; path.write_text(json.dumps(manifest))
    return asset, path


def test_exact_bytes_once_per_fresh_verifier_and_changed_entity_rehash(tmp_path):
    asset, path = tiny_release(tmp_path); verifier = OnceSHA256Verifier()
    expected_hash_reads = len(json.loads(path.read_text())["files"])
    proof = b.verify_bundle(tmp_path, expected_manifest_sha256=b.file_sha256(path), verifier=verifier)
    assert proof["verified"] and verifier.report()["hash_reads"] == expected_hash_reads
    verifier.verify(asset, b.file_sha256(asset), expected_bytes=asset.stat().st_size)
    assert verifier.report()["hash_reads"] == expected_hash_reads
    assert verifier.report()["same_process_cache_hits"] == 1
    asset.write_bytes(b"wrong data bytes!")
    with pytest.raises(ValueError): b.verify_bundle(tmp_path, expected_manifest_sha256=b.file_sha256(path), verifier=verifier)
    # A fresh process/object never consumes an unsigned persistent receipt.
    fresh = OnceSHA256Verifier()
    with pytest.raises(ValueError): b.verify_bundle(tmp_path, expected_manifest_sha256=b.file_sha256(path), verifier=fresh)
    asset.write_bytes(b"actual data bytes")
    b.verify_bundle(tmp_path, expected_manifest_sha256=b.file_sha256(path), verifier=fresh)
    assert fresh.report()["hash_reads"] == expected_hash_reads


def test_large_export_is_hardlinked_and_cross_filesystem_copy_refused(tmp_path, monkeypatch):
    source = tmp_path / "source"; source.write_bytes(b"immutable")
    target = tmp_path / "bundle" / "asset"
    b._materialize(source, target, expected_sha256=b.file_sha256(source), verifier=OnceSHA256Verifier())
    assert source.stat().st_ino == target.stat().st_ino
    def exdev(*args): raise OSError(errno.EXDEV, "different filesystem")
    monkeypatch.setattr(b.os, "link", exdev)
    with pytest.raises(OSError, match="no duplicate ZIP/copy"):
        b._materialize(source, tmp_path / "other", expected_sha256=b.file_sha256(source),
            verifier=OnceSHA256Verifier(), small_copy_limit=1)


def wheel(tmp_path, name, version, tags="cp313-cp313-manylinux_2_28_x86_64"):
    filename = f"{name.replace('-', '_')}-{version}-{tags}.whl"
    path = tmp_path / filename
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{name}-{version}.dist-info/METADATA", f"Name: {name}\nVersion: {version}\n")
    return path


def test_official_rdkit_abi3_supported_and_cuda_torch_wheels_refused(tmp_path):
    assert b._wheel_record(wheel(tmp_path, "rdkit", "2026.3.3", "cp311-abi3-manylinux_2_28_x86_64"))["name"] == "rdkit"
    for path in (wheel(tmp_path, "torch", "2.8.0"),
                 wheel(tmp_path, "rdkit", "2026.3.3", "cp314-cp314-manylinux_2_28_x86_64"),
                 wheel(tmp_path, "lightgbm", "4.5.0", "py3-none-manylinux_2_28_x86_64")):
        with pytest.raises(ValueError): b._wheel_record(path)


def test_dependency_plan_preserves_existing_system_cuda_and_science(tmp_path):
    rows = []
    for name, version in b.REQUIRED_PINS.items():
        path = wheel(tmp_path, name, version, "py3-none-any")
        rows.append({**b._wheel_record(path), "path": path.name})
    plan = b.select_dependency_wheels(tmp_path, {"wheels": rows}, module_available=lambda n: True,
        installed_version=lambda n: "0" if n in ("rdkit", "lightgbm") else "arbitrary_system_version")
    assert plan["distributions"] == ["lightgbm", "rdkit"]
    assert not plan["torch_installation_allowed"] and len(plan["wheel_paths"]) == 2


def bootstrap_fixture(tmp_path):
    root = tmp_path / "input" / "formal"
    source = root / "src/inference/stage4_bundle.py"
    source.parent.mkdir(parents=True)
    source.write_bytes(Path(b.__file__).read_bytes())
    rows = [dict(path="src/inference/stage4_bundle.py", role="source",
        sha256=b.file_sha256(source), size_bytes=source.stat().st_size)]
    wheels, directory = [], root / "wheels"
    directory.mkdir()
    for name, version in b.REQUIRED_PINS.items():
        path = wheel(directory, name, version, "py3-none-any")
        record = {**b._wheel_record(path), "path": "wheels/" + path.name}
        wheels.append(record); rows.append({**record, "role": "wheel"})
    large = root / "large-index.npy"
    large.write_bytes(b"Synthetic sentinel. This is not a real 4230315-row catalogue.")
    rows.append(dict(path=large.name, role="index", sha256=b.file_sha256(large), size_bytes=large.stat().st_size))
    manifest = dict(format=b.FORMAT, manifest_version=2, feature_schema_version='casmi26-stage4-continuous-ranker-v2',
        python_target=b.PYTHON_TARGET, torch_provider="system_cuda",
        model_scope=b.MODEL_SCOPE, formal_training_and_cv_verified=True, public_commit_shortcut_allowed=False,
        fallback_predictions_allowed=False, files=rows, wheels=wheels)
    attach_properties_overlay(root, manifest)
    path = root / b.MANIFEST_NAME; path.write_text(json.dumps(manifest))
    return root, source, large, b.file_sha256(path)


def test_direct_cli_small_source_integrity_runs_before_any_large_asset_read(tmp_path, monkeypatch):
    root, source, large, digest = bootstrap_fixture(tmp_path)
    read = []
    original = Path.open
    def tracking(self, *args, **kwargs):
        read.append(self.resolve())
        return original(self, *args, **kwargs)
    monkeypatch.setattr(Path, "open", tracking)
    proof = b.verify_small_assets_stdlib(root, expected_manifest_sha256=digest)
    assert proof["verified_small_assets"] == 14 and proof["large_asset_sha_reads"] == 0
    assert large.resolve() not in read and source.resolve() in read
    source.write_text("raise RuntimeError('tampered source must never execute')")
    with pytest.raises(ValueError, match="integrity failure"):
        b.verify_small_assets_stdlib(root, expected_manifest_sha256=digest)


def test_notebook_bootstrap_executes_small_first_and_does_not_read_index(tmp_path, monkeypatch):
    root, source, large, digest = bootstrap_fixture(tmp_path)
    monkeypatch.setattr(b.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(b.importlib.metadata, "version", lambda name: b.REQUIRED_PINS.get(name, "1"))
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: calls.append((a, k)))
    read, original = [], Path.open
    def tracking(self, *args, **kwargs):
        read.append(self.resolve()); return original(self, *args, **kwargs)
    monkeypatch.setattr(Path, "open", tracking)
    code = b.NOTEBOOK_BOOTSTRAP.replace('Path("/kaggle/input")', 'Path(' + repr(str(tmp_path / "input")) + ')')
    code = code.replace('Path("/kaggle/working")', 'Path(' + repr(str(tmp_path / "working")) + ')')
    code = code.replace('Path("/kaggle/temp")', 'Path(' + repr(str(tmp_path / "temp")) + ')')
    namespace = {"EXPECTED_STAGE4_MANIFEST_SHA256": digest}
    exec(code, namespace)
    assert namespace["BUNDLE_ROOT"] == root.resolve()
    assert large.resolve() not in read
    assert namespace["plan"]["distributions"] == [] and calls == []
    assert namespace["ready"].is_file()
    source.write_text("raise RuntimeError('tampered source must never execute')")
    with pytest.raises(AssertionError, match="integrity failure"): exec(code, namespace)


def test_gpu_inventory_is_actual_and_t4x2_is_not_one_device():
    assert b.validate_cuda_inventory(["NVIDIA RTX PRO 6000"], require_t4x2=False)
    assert b.validate_cuda_inventory(["Tesla T4", "Tesla T4"], require_t4x2=True)
    for names in ([], ["Tesla T4"], ["NVIDIA A100", "NVIDIA A100"], ["Tesla T40", "Tesla T40"]):
        with pytest.raises(ValueError): b.validate_cuda_inventory(names, require_t4x2=True)


def test_notebook_is_unbound_safe_template_or_exact_full_test_worker(tmp_path):
    template = b.stage4_notebook()
    namespace = {}
    exec("".join(template["cells"][1]["source"]), namespace)
    with pytest.raises(AssertionError, match="Bind the formal"):
        exec("".join(template["cells"][2]["source"]), namespace)
    notebook = b.stage4_notebook(SHA)
    code = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
    compile(code, "notebook", "exec")
    assert "--require-t4x2" in code and '"-I", "-B"' in code
    assert "--expected-molecules" not in code
    assert "KAGGLE_IS_COMPETITION_RERUN" not in code
    assert "PUBLIC_PLACEHOLDER" not in code and "397" not in code
    assert "torch_installation_allowed" in code and "--no-deps" in code
    assert "copytree" not in code and "extractall" not in code
    assert "whole_notebook_elapsed_seconds=wall" in code
    assert "whole_notebook_budget_seconds=9*3600" in code
    assert 'stage4_offline_inference_report.json").write_text' in code
    path = tmp_path / "notebook.ipynb"
    assert b.write_stage4_notebook(path, manifest_sha256=SHA)["publication_ready_identity_bound"]
    assert json.loads(path.read_text())["metadata"]["gpu"]


def test_module_stdlib_top_level_import_and_network_guard_in_fresh_process():
    project = Path(__file__).resolve().parents[1]
    code = """import sys,socket
from src.inference.stage4_bundle import block_python_ip_network
assert 'torch' not in sys.modules and 'numpy' not in sys.modules
proof=block_python_ip_network()
assert proof['native_network_isolation_verified'] is False
try: socket.getaddrinfo('example.invalid',443)
except PermissionError: pass
else: raise AssertionError('DNS allowed')
try: socket.socket(socket.AF_INET,socket.SOCK_STREAM)
except PermissionError: pass
else: raise AssertionError('IP allowed')
s=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);s.close()
"""
    subprocess.run([sys.executable, "-c", code], cwd=project, check=True, timeout=20)


def import_order_fixture(tmp_path, *, override=True, module_version="2.5.5", metadata_version="2.5.5"):
    """Authored import-only modules, not an actual CUDA or NumPy ABI test."""
    system, target = tmp_path / "system", tmp_path / "selected"
    system.mkdir(); target.mkdir()
    def distribution(root, name, version):
        info = root / f"{name}-{version}.dist-info"; info.mkdir()
        (info / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n")
    def package(root, name, version):
        directory = root / name; directory.mkdir()
        (directory / "__init__.py").write_text("__version__=" + repr(version) + "\n")
    package(system, "numpy", "1.0.0"); distribution(system, "numpy", "1.0.0")
    if override:
        package(target, "numpy", module_version); distribution(target, "numpy", metadata_version)
    (system / "torch").mkdir()
    (system / "torch/__init__.py").write_text("from types import SimpleNamespace\nimport numpy\n"
        "numpy_version_at_torch_import=numpy.__version__\n__version__='import-only-fixture'\n"
        "version=SimpleNamespace(cuda='fixture-no-actual-CUDA')\ncuda=SimpleNamespace(is_available=lambda:True)\n")
    return system, target, distribution, package


def import_order_child(system, target, body):
    code = '''import importlib.util,sys,json
from pathlib import Path
system,target,source=map(Path,sys.argv[1:])
sys.path.insert(0,str(system))
spec=importlib.util.spec_from_file_location('bundle_order_fixture',source)
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
module.MODULES={'numpy':'numpy'}
''' + body
    executable = shutil.which("python3.13") or sys.executable
    run = subprocess.run([executable, "-I", "-c", code, str(system), str(target), str(Path(b.__file__).resolve())],
        capture_output=True, text=True, timeout=20)
    assert run.returncode == 0, (run.stdout, run.stderr)
    return json.loads(run.stdout.strip().splitlines()[-1])


def test_selected_numpy_is_loaded_before_original_torch_in_fresh_python(tmp_path):
    system, target, _, _ = import_order_fixture(tmp_path)
    result = import_order_child(system, target, '''
baseline=module._system_cuda_snapshot(target)
import numpy,torch
origins,providers,versions,metadata=module._checked_scientific_modules(target,baseline)
print(json.dumps({'python':sys.version.split()[0], 'numpy_version':numpy.__version__,
 'torch_first_numpy':torch.numpy_version_at_torch_import,'selected_numpy':Path(numpy.__file__).is_relative_to(target),
 'torch_original':Path(torch.__file__).is_relative_to(system),'provider':providers['numpy'],
 'actual_version':versions['numpy'],'metadata_version':metadata['numpy'],'actual_cuda_test':False}))
''')
    assert result["selected_numpy"] and result["torch_original"]
    assert result["numpy_version"] == result["torch_first_numpy"] == "2.5.5"
    assert result["actual_version"] == result["metadata_version"] == "2.5.5"
    assert result["provider"] == "offline_override" and result["actual_cuda_test"] is False
    if shutil.which("python3.13"): assert result["python"].startswith("3.13.")


def test_working_system_science_is_preserved_when_no_override_was_selected(tmp_path):
    system, target, _, _ = import_order_fixture(tmp_path, override=False)
    result = import_order_child(system, target, '''
baseline=module._system_cuda_snapshot(target)
import numpy,torch
_,providers,versions,metadata=module._checked_scientific_modules(target,baseline)
print(json.dumps({'numpy':versions['numpy'],'metadata':metadata['numpy'],'provider':providers['numpy'],
 'torch_original':Path(torch.__file__).is_relative_to(system)}))
''')
    assert result == {"numpy": "1.0.0", "metadata": "1.0.0", "provider": "system", "torch_original": True}


def test_preloaded_wrong_science_provider_requires_fresh_worker_without_reloading(tmp_path):
    system, target, _, _ = import_order_fixture(tmp_path)
    result = import_order_child(system, target, '''
import numpy
before=numpy
try: module._system_cuda_snapshot(target)
except ValueError as error:
 print(json.dumps({'error':str(error),'same_cached_module':sys.modules['numpy'] is before,'torch_loaded':'torch' in sys.modules}))
else: raise AssertionError('Cached wrong science provider accepted')
''')
    assert "fresh worker" in result["error"] and result["same_cached_module"]
    assert result["torch_loaded"] is False


@pytest.mark.parametrize("kind", ["file", "directory", "namespace"])
def test_dependency_torch_shadow_is_rejected_before_module_code_executes(tmp_path, kind):
    system, target, _, _ = import_order_fixture(tmp_path)
    code = "from pathlib import Path\nPath(" + repr(str(tmp_path / "executed")) + ").write_text('forbidden')\n"
    if kind == "file": (target / "torch.py").write_text(code)
    else:
        (target / "torch").mkdir()
        if kind == "directory": (target / "torch/__init__.py").write_text(code)
    result = import_order_child(system, target, '''
try: module._system_cuda_snapshot(target)
except ValueError as error: print(json.dumps({'error':str(error),'torch_loaded':'torch' in sys.modules}))
else: raise AssertionError('Dependency Torch shadow was accepted')
''')
    assert "never shadow system CUDA Torch" in result["error"]
    assert result["torch_loaded"] is False and not (tmp_path / "executed").exists()


@pytest.mark.parametrize("override", [True, False])
def test_numpy_module_and_distribution_metadata_cannot_silently_disagree(tmp_path, override):
    system, target, distribution, _ = import_order_fixture(tmp_path, override=override,
        module_version="1.0.0", metadata_version="2.5.5")
    if not override: distribution(target, "numpy", "2.5.5")  # A partial/stale metadata-only install.
    result = import_order_child(system, target, '''
baseline=module._system_cuda_snapshot(target)
try: module._checked_scientific_modules(target,baseline)
except ValueError as error: print(json.dumps({'error':str(error)}))
else: raise AssertionError('Module/metadata version mixture accepted')
''')
    assert "module and distribution versions disagree" in result["error"]


def test_rdkit_leading_zero_and_pillow_alias_versions_are_consistent(tmp_path):
    system, target, distribution, package = import_order_fixture(tmp_path)
    for name, version, dist, metadata in (("rdkit", "2026.03.3", "rdkit", "2026.3.3"),
            ("PIL", "13.0.0", "pillow", "13.0.0"), ("polars", "2.2.0", "polars", "2.2.0")):
        package(target, name, version); distribution(target, dist, metadata)
    distribution(target, "polars_runtime_32", "2.2.0")  # Distribution has no invented versioned Python module.
    result = import_order_child(system, target, '''
module.MODULES={'rdkit':'rdkit','pillow':'PIL','polars':'polars'}
baseline=module._system_cuda_snapshot(target)
_,providers,versions,metadata=module._checked_scientific_modules(target,baseline)
print(json.dumps({'providers':providers,'versions':versions,'metadata':metadata}))
''')
    assert set(result["providers"].values()) == {"offline_override"}
    assert result["versions"]["rdkit"] == "2026.03.3" and result["metadata"]["rdkit"] == "2026.3.3"
    assert result["versions"]["PIL"] == result["metadata"]["PIL"] == "13.0.0"


def test_actual_installed_cpu_science_versions_match_their_distribution_providers(tmp_path):
    # Uses the actual control-environment science packages, not the authored
    # import-order modules above. No Torch/CUDA snapshot or GPU claim is made.
    origins = {}
    for name in b.MODULES.values():
        spec = b.importlib.util.find_spec(name)
        if spec is None or not spec.origin: pytest.skip("Complete scientific control environment is unavailable")
        origins[name] = str(Path(spec.origin).resolve())
    checked, providers, versions, metadata = b._checked_scientific_modules(tmp_path, {"origins": origins})
    assert set(checked) == set(b.MODULES.values()) and all(checked.values())
    assert set(providers.values()) == {"system"}
    assert all(b._version(versions[name]) == b._version(metadata[name]) for name in checked)


def membership_bundle_fixture(tmp_path):
    """Actual molecular joins/pool digests, authored reports, no trained GPU claim."""
    import polars as pl
    from src.data.stage3_identity_cache import _mechanical_identity, _source_bindings, CACHE_VERSION
    from src.pipeline.stage3 import TrainingMolecule
    from src.pipeline.stage4_training import molecule_pool_sha256
    texts = ['CCO', 'OCC', 'CCN', 'CCC', 'CCCC', 'CCF']
    libs = ['enveda-np-examples', 'riken', 'gnps', 'enveda-180', 'other', 'other']
    instruments = ['timsTOF', 'orbitrap', 'qtof', 'TIMS-TOF', 'qtof', 'qtof']
    metadata, cache, index = tmp_path/'metadata.parquet', tmp_path/'cache', tmp_path/'index'
    cache.mkdir(); index.mkdir()
    pl.DataFrame(dict(row_id=list(range(6)), is_clean=[True]*6, normalized_smiles=texts,
        ingest_lib=libs, instrument_type=instruments)).write_parquet(metadata)
    attrs = {text: _mechanical_identity(text) for text in set(texts)}
    pl.DataFrame(list(attrs.values())).write_parquet(cache/'identities.parquet')
    cache_manifest = {'version':CACHE_VERSION, **_source_bindings(), 'metadata_sha256':b.file_sha256(metadata),
        'rows':len(attrs), 'identities_sha256':b.file_sha256(cache/'identities.parquet'),
        'identities_size_bytes':(cache/'identities.parquet').stat().st_size}
    (cache/'manifest.json').write_text(json.dumps(cache_manifest))
    proofs, sources = {}, []
    training_sets = [[0, 1, 2], [2, 3], [0], [3], [2]]
    for fold, ids in enumerate(training_sets):
        folder=tmp_path/f'fold_{fold}'; folder.mkdir()
        train = folder/'train.parquet'; pl.DataFrame({'row_id':ids[::-1]}).write_parquet(train)
        audit = {'training_indices_path':str(train), 'metadata_sha256':b.file_sha256(metadata),
            'train_indices_sha256':b.file_sha256(train), 'excluded_training_folds':[fold],
            'official_identity_overlap':0, 'legacy_identity_overlap':0, 'exact_spectrum_overlap':0}
        audit_path=folder/'audit.json'; audit_path.write_text(json.dumps(audit))
        molecules={}
        for rid,text in enumerate(texts):
            if rid not in ids: continue
            value=attrs[text];key=value['official_key']
            if key not in molecules: molecules[key]=TrainingMolecule(key,text,[],[],[],value['exact_mass'],value['formula'])
            molecule=molecules[key];molecule.row_ids.append(rid)
            if libs[rid].startswith('enveda') and 'tims' in instruments[rid].lower():molecule.domain_row_ids.append(rid)
            if libs[rid] in {'riken','gnps'}:molecule.natural_row_ids.append(rid)
        pool_sha=molecule_pool_sha256(sorted(molecules.values(),key=lambda row:row.key))
        binding={**bound(fold),'metadata_sha256':b.file_sha256(metadata),'train_indices_sha256':b.file_sha256(train),
            'training_audit_sha256':b.file_sha256(audit_path)}
        pool=dict(formal_full_pool_verified=True,audited_spectra=len(ids),provided_spectra=len(ids),provided_molecules=len(molecules))
        report={'synthetic_fixture':True,'formal_training_completed':True,'checkpoint_sha256':str(fold+1)*64,
            'training_provenance':binding,'molecule_pool_sha256':pool_sha,'training_molecules':len(molecules),
            'training_pool_verification':pool}
        report_path=folder/'report.json';report_path.write_text(json.dumps(report))
        proof=dict(checkpoint_sha256=report['checkpoint_sha256'],training_provenance=binding,
            molecule_pool_sha256=pool_sha,source_report_sha256=b.file_sha256(report_path),training_pool_verification=pool)
        proofs[fold]={'fold':fold,'retriever':proof,'formula':{'training_provenance':binding}}
        sources.append(dict(fold=fold,report=str(report_path),audit=str(audit_path),train_indices=str(train),
            checkpoint_sha256=report['checkpoint_sha256']))
    pl.DataFrame({'row_id':[2,4],'normalized_smiles':['CCN','CCCC']}).write_parquet(index/'metadata.parquet')
    manifest={'inputs':{'clean_meta':{'sha256':b.file_sha256(metadata)}},'files':[{'name':'metadata.parquet',
        'sha256':b.file_sha256(index/'metadata.parquet'),'size_bytes':(index/'metadata.parquet').stat().st_size}]}
    (index/'manifest.json').write_text(json.dumps(manifest))
    spec={'metadata':str(metadata),'identity_cache':str(cache),'identity_cache_manifest_sha256':b.file_sha256(cache/'manifest.json'),
        'stage2_index':str(index)}
    root=tmp_path/'bundle';root.mkdir()
    return root,spec,proofs,sources,manifest,attrs


def test_public_membership_assets_bind_actual_nn_union_and_references_and_keep_unused_clean_absent(tmp_path):
    import numpy as np
    from src.pipeline.stage4_features import build_query_features
    root,spec,proofs,sources,index,attrs=membership_bundle_fixture(tmp_path)
    bindings=b._membership_input_bindings(spec)
    verifier=OnceSHA256Verifier()
    description,files=b._export_membership_assets(spec,root,proofs,sources,index,bindings,verifier=verifier)
    assert [row[1] for row in files]==['public_train_membership/manifest.json','public_train_membership/keys.npy']
    assert all(row[3]=='training_membership' for row in files)
    manifest=json.loads((root/'public_train_membership/manifest.json').read_text())
    assert manifest['nn_training_union_molecules']==3 and manifest['allowed_reference_molecules']==2
    assert manifest['key_count']==4 and manifest['clean_keys_equals_actual_union'] is False
    target=root/'stage2_index';target.mkdir()
    for name in ('manifest.json','metadata.parquet'):os.link(Path(spec['stage2_index'])/name,target/name)
    layout={'public_train_membership':description,'stage2_index':'stage2_index'}
    # Mimic the complete bundle pass before the production loader: exact bytes
    # have real proofs in the SAME live object, so its key lookup does not rehash.
    consumer=OnceSHA256Verifier()
    consumer.verify(target/'metadata.parquet',index['files'][0]['sha256'])
    consumer.verify(root/'public_train_membership/keys.npy',description['keys_sha256'])
    reads=consumer.hash_reads
    context=b._load_membership_context(root,layout,{'folds':list(proofs.values())},index,reference_rows=2,verifier=consumer)
    assert consumer.hash_reads==reads
    available,audit=context.available_keys(np.asarray([True,True]))
    assert attrs['CCF']['official_key'] not in available
    assert attrs['CCCC']['official_key'] in available  # Reference-only availability is legitimate.
    assert audit['audited_nn_training_molecules']==3 and audit['allowed_reference_molecules']==2
    records=build_query_features([
        {'key':attrs['CCF']['official_key'],'smiles':'CCF','exact_mass':attrs['CCF']['exact_mass'],'source_flags':1|64},
        {'key':attrs['CCF']['official_key'],'smiles':'CCF','exact_mass':attrs['CCF']['exact_mass'],'source_flags':1|128},
        {'key':attrs['CCCC']['official_key'],'smiles':'CCCC','exact_mass':attrs['CCCC']['exact_mass'],'source_flags':0}],
        training_membership_keys=available)
    values={r['key']:r['features'] for r in records['candidates']}
    assert values[attrs['CCF']['official_key']]['in_train']==0
    assert values[attrs['CCF']['official_key']]['source_count']==2
    assert values[attrs['CCCC']['official_key']]['in_train']==1
    with pytest.raises(ValueError,match='cannot substitute'):context.available_keys(np.asarray([False,True]))


def test_membership_source_pins_and_real_model_pool_bindings_cannot_be_relabelled(tmp_path):
    root,spec,proofs,sources,index,_=membership_bundle_fixture(tmp_path)
    bad=dict(spec,identity_cache_manifest_sha256='f'*64)
    with pytest.raises(ValueError,match='manifest pin'):b._membership_input_bindings(bad)
    bindings=b._membership_input_bindings(spec)
    wrong=deepcopy(index);wrong['inputs']['clean_meta']['sha256']='f'*64
    with pytest.raises(ValueError,match='same public training metadata'):
        b._export_membership_assets(spec,root,proofs,sources,wrong,bindings)
    description,_=b._export_membership_assets(spec,root,proofs,sources,index,bindings)
    manifest=json.loads((root/'public_train_membership/manifest.json').read_text())
    for field,value in [('checkpoint_sha256','f'*64),('training_report_sha256','f'*64),
            ('train_indices_sha256','f'*64),('molecule_pool_sha256','f'*64),('actual_pool_digest_recomputed',False)]:
        altered=deepcopy(manifest);altered['nn_training_sources'][0][field]=value
        with pytest.raises(ValueError,match='another NN pool'):
            b._validate_membership_sources(altered,{'folds':list(proofs.values())},
                stage2_manifest_sha256=b.file_sha256(Path(spec['stage2_index'])/'manifest.json'),
                reference_metadata_sha256=index['files'][0]['sha256'])


def test_old_schema_header_and_unbound_source_policy_fail_before_asset_integrity_pass(tmp_path):
    _,manifest_path=tiny_release(tmp_path)
    original=json.loads(manifest_path.read_text())
    for key,value in [('manifest_version',1),('manifest_version',2.0),('feature_schema_version','casmi26-stage4-continuous-ranker-v1'),
            ('source_membership_policy_sha256','f'*64)]:
        manifest=deepcopy(original);manifest[key]=value;manifest_path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError,match='Old or unbound source-membership'):
            b.verify_bundle(tmp_path,expected_manifest_sha256=b.file_sha256(manifest_path),verifier=OnceSHA256Verifier())


@pytest.mark.parametrize('list_records',[True,False])
def test_actual_directory_manifest_proof_formats_preserve_original_bytes(tmp_path,list_records):
    source=tmp_path/'index';source.mkdir()
    asset=source/'metadata.parquet';asset.write_bytes(b'actual serialized proof sentinel')
    record={'sha256':b.file_sha256(asset),'size_bytes':asset.stat().st_size}
    manifest={'files':[{'name':asset.name,**record}] if list_records else {asset.name:record},'producer':'unchanged'}
    path=source/'manifest.json';path.write_text(json.dumps(manifest,indent=3)+'\n')
    original=path.read_bytes();original_sha=b.file_sha256(path)
    observed,files=b._collect_directory(source,'stage2_index')
    assert observed==manifest and path.read_bytes()==original
    assert files==[(path,'stage2_index/manifest.json',original_sha),(asset,'stage2_index/metadata.parquet',record['sha256'])]
    assert b._directory_entry(observed,'metadata.parquet')['sha256']==record['sha256']


@pytest.mark.parametrize('records',[
    [{'name':'metadata.parquet','sha256':SHA,'size_bytes':1}]*2,
    [{'sha256':SHA,'size_bytes':1}],
    [None],
    [{'name':'../outside','sha256':SHA,'size_bytes':1}],
])
def test_directory_proof_list_rejects_duplicate_missing_and_unsafe_names(tmp_path,records):
    source=tmp_path/'index';source.mkdir()
    (source/'manifest.json').write_text(json.dumps({'files':records}))
    with pytest.raises(ValueError):b._collect_directory(source,'stage2_index')


def test_old_membership_policy_is_rejected_even_with_recomputed_algorithm_digest():
    evidence,kwargs=release_fixture()
    evidence['feature_algorithm_config']['source_membership_policy']['version']='raw_catalogue_train_history'
    evidence['feature_algorithm_config_sha256']=b._algorithm_digest(evidence['feature_algorithm_config'])
    with pytest.raises(ValueError,match='feature algorithm configuration'):b.validate_release_evidence(evidence,**kwargs)


def test_parallel_capacity_is_execution_only_and_kaggle_defaults_to_four():
    configured = {"chemistry_workers": 4, "chemistry_parallel_backend": "spawn"}
    assert b.chemistry_execution_options() == configured
    assert b.chemistry_execution_options(configured, workers=20) == {
        "chemistry_workers": 20, "chemistry_parallel_backend": "spawn"}
    assert configured["chemistry_workers"] == 4
    for bad in (True, False, 0, 21, 4.0, "20"):
        with pytest.raises(ValueError): b.chemistry_execution_options(workers=bad)
    with pytest.raises(ValueError): b.chemistry_execution_options({"chemistry_parallel_backend": "fork"})
    with pytest.raises(ValueError): b.chemistry_execution_options({"unknown_scientific_option": 1})


@pytest.mark.parametrize("change", [
    lambda a: a.update(format="casmi26-stage4-feature-algorithm-config-v1"),
    lambda a: a["virtual_np"].update(policy="wall_clock_budget"),
    lambda a: a["virtual_np"].update(max_parent_rows=9),
    lambda a: a["virtual_np"].update(max_reaction_calls=65),
    lambda a: a["virtual_np"].update(round_robin_rules=False),
    lambda a: a["execution_reuse_policy"].update(view_sensitive_evidence="reuse_unmasked_scores"),
    lambda a: a["engine_options"].update(chemistry_workers=20),
    lambda a: a["engine_options"].update(virtual_options={"max_seconds": 2.}),
])
def test_parallel_release_rejects_old_or_mask_unsafe_policy_with_fresh_digest(change):
    evidence, kwargs = release_fixture()
    change(evidence["feature_algorithm_config"])
    evidence["feature_algorithm_config_sha256"] = b._algorithm_digest(evidence["feature_algorithm_config"])
    with pytest.raises(ValueError): b.validate_release_evidence(evidence, **kwargs)


def test_packaged_bundle_can_be_spawn_imported_without_running_notebook_or_cli():
    project = Path(__file__).resolve().parents[1]
    entry = project / "src/inference/stage4_bundle.py"
    code = """import runpy,sys,json\nnamespace=runpy.run_path(sys.argv[1],run_name='__mp_main__')\nassert callable(namespace['main'])\nassert not any(k=='src' or k.startswith('src.') or k in {'torch','numpy','rdkit'} for k in sys.modules)\nprint(json.dumps({'spawn_main_not_executed':True,'science_not_imported':True}))\n"""
    result = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(entry)],
        capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"spawn_main_not_executed": True, "science_not_imported": True}


def test_notebook_requests_four_spawn_workers_and_keeps_hidden_input_dynamic():
    notebook = b.stage4_notebook(SHA)
    text = "".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
    assert '"--chemistry-workers", "4"' in text
    assert '"--expected-molecules"' not in text
    assert '"--require-t4x2"' in text
    assert '"NUMBA_NUM_THREADS"' in text
    assert '"POLARS_MAX_THREADS"' in text
    assert 'validate_chemistry_execution_report' in text
    assert 'TEMP_ROOT = Path("/kaggle/temp")' in text
    assert '"--chemistry-cache-root", str(TEMP_ROOT / "runtime-cache")' in text


def test_worker_capacity_does_not_fabricate_twenty_observed_busy_workers(tmp_path):
    profile = dict(pid=123, readonly_mmap=True, cuda_initialized=False, python_ip_audit_guard_installed=True,
        module_origin=str(tmp_path / "src/pipeline/stage4_parallel.py"), module_source_sha256=SHA)
    report = {"chemistry_pool": dict(requested_workers=20, max_workers=20, start_method="spawn",
        tasks_submitted=400, tasks_completed=400, failures=0, worker_initializations=[profile],
        actual_initialized_worker_count=1)}
    proof = b.validate_chemistry_execution_report(report, expected_workers=20,
        expected_source_sha256=SHA, bundle_root=tmp_path)
    assert proof["actual_initialized_worker_count"] == 1
    assert proof["requested_workers"] == 20
    assert proof["worker_capacity_is_not_a_core_utilization_measurement"]


def test_failed_full_runtime_still_closes_pool_and_each_replay_gets_fresh_learned_cache(tmp_path, monkeypatch):
    """Exercise lifecycle/namespace wiring; no science or synthetic GPU success."""
    from types import SimpleNamespace
    class BeforeRealInference(Exception): pass
    root = tmp_path / "bundle"; root.mkdir()
    (root / b.MANIFEST_NAME).write_text(json.dumps({"layout": {"runtime_config": "runtime.json"}, "files": []}))
    (root / "runtime.json").write_text("{}")
    test = tmp_path / "test.bytes"; test.write_bytes(b"synthetic bytes; no real spectra")
    captures, closed = [], []
    def load(*args, **kwargs):
        captures.append(kwargs)
        return SimpleNamespace(close=lambda: closed.append(True)), object(), {}
    def stop(*args, **kwargs): raise BeforeRealInference()
    predictor = SimpleNamespace(__file__=str(root / "src/pipeline/stage4_evaluation.py"), predict_stage4=stop)
    original_import = b.importlib.import_module
    monkeypatch.setattr(b.sys, "version_info", (3, 13))
    monkeypatch.setattr(b.sys, "path", list(b.sys.path))
    monkeypatch.setattr(b.sys, "dont_write_bytecode", b.sys.dont_write_bytecode)
    monkeypatch.setenv("NUMBA_CACHE_DIR", "test-reset-on-exit")
    monkeypatch.setattr(b, "verify_small_assets_stdlib", lambda *a, **k: {})
    monkeypatch.setattr(b, "_system_cuda_snapshot", lambda *a, **k: {})
    monkeypatch.setattr(b, "check_execution_environment", lambda *a, **k: {})
    monkeypatch.setattr(b, "verify_bundle", lambda *a, **k: {})
    monkeypatch.setattr(b, "block_python_ip_network", lambda: {})
    monkeypatch.setattr(b, "load_production_engine", load)
    monkeypatch.setattr(b.importlib, "import_module", lambda name, *a, **k:
        predictor if name == "src.pipeline.stage4_evaluation" else original_import(name, *a, **k))
    for _ in range(2):
        with pytest.raises(BeforeRealInference):
            b.run_full_inference(root, test, tmp_path / "out/submission.csv", dependency_root=tmp_path / "deps",
                expected_manifest_sha256=SHA, chemistry_workers=20, chemistry_cache_root=tmp_path / "mutable")
    assert len(closed) == 2
    assert captures[0]["chemistry_workers"] == 20
    assert captures[0]["cache_directory"] == captures[1]["cache_directory"]
    assert captures[0]["score_cache_directory"] != captures[1]["score_cache_directory"]
    assert all(row["score_cache_directory"].is_relative_to(row["cache_directory"]) for row in captures)
