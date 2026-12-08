"""Loose Stage5 assets with an explicit two-level integrity policy.

Upload/build performs actual full SHA256 once for every asset. Runtime pins this
manifest, fully hashes code/config/models/wheels, and checks large mmap assets'
sizes, NPY headers and bounded edge digests. This is deliberately NOT a fresh
full-content SHA proof of the multi-gigabyte catalogue on Kaggle.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import time

FORMAT = "casmi26-stage5-loose-offline-v1"
MANIFEST_NAME = "stage5_bundle_manifest.json"
REPORT_NAME = "stage5_offline_inference_report.json"
BULK_ROLES = frozenset({"catalog", "embedding", "spectral_library", "bulk"})
MAX_SMALL_BYTES = 16 * 1024 * 1024
EDGE_BYTES = 65536
RUNTIME_POLICY = "upload_full_sha256_then_runtime_manifest_sizes_headers_and_small_model_sha256"
PRIVATE_NAMES = frozenset({"optimizer", "resume_state", "query_score_cache", "private_query_cache", "query_chemistry_cache",
    "train_indices", "ground_truth", "rankings.json", "formula_examples.sqlite"})


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _identity(path):
    st = Path(path).stat()
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _asset(root, relative):
    root = Path(root).resolve()
    if not isinstance(relative, str) or "\\" in relative:
        raise ValueError("Safe POSIX asset path required")
    value = PurePosixPath(relative)
    if not relative or value.is_absolute() or value.as_posix() != relative or any(p in {".", "..", ""} for p in value.parts):
        raise ValueError("Unsafe bundle path")
    path, cursor = root.joinpath(*value.parts), root
    for part in value.parts:
        cursor /= part
        if cursor.is_symlink():
            raise ValueError("Symlinked release assets are prohibited")
    if not path.resolve().is_relative_to(root) or not path.is_file():
        raise ValueError("Missing/out-of-root regular asset")
    return path


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + ".pending")
    pending.write_bytes(_json_bytes(value))
    pending.replace(path)


def _edge_digest(path):
    path = Path(path)
    size = path.stat().st_size
    with path.open("rb") as stream:
        prefix = stream.read(EDGE_BYTES)
        stream.seek(max(0, size - EDGE_BYTES))
        suffix = stream.read(EDGE_BYTES)
    return {"edge_bytes": EDGE_BYTES, "prefix_sha256": hashlib.sha256(prefix).hexdigest(),
        "suffix_sha256": hashlib.sha256(suffix).hexdigest()}


def _npy_header(path):
    """Read only the actual header, never materialize the array payload."""
    import numpy as np
    with Path(path).open("rb") as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError("Only portable numeric NPY 1.0/2.0 assets are supported")
        offset = stream.tell()
    if dtype.hasobject:
        raise ValueError("Object arrays cannot be offline mmap assets")
    expected = offset + math.prod(shape) * dtype.itemsize
    if Path(path).stat().st_size != expected:
        raise ValueError("NPY header shape does not account for its actual payload bytes")
    return {"shape": list(shape), "dtype": dtype.str, "fortran_order": bool(fortran), "data_offset": offset}


class TieredAssetVerifier:
    """A pinned deployment manifest is an upload proof, not a full runtime SHA.

    Small mutable masks outside the bundle must still be fully read and hashed.
    Unknown large assets are refused. Reports always expose partial large-asset
    coverage and the actual byte/edge read counts.
    """
    def __init__(self, *, root, expected_manifest_sha256):
        if not _sha(expected_manifest_sha256):
            raise ValueError("An exact Stage5 manifest SHA is required")
        self.root = Path(root).resolve()
        path = _asset(self.root, MANIFEST_NAME)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected_manifest_sha256:
            raise ValueError("Stage5 manifest SHA changed")
        self.document = json.loads(data)
        if self.document.get("format") != FORMAT or self.document.get("integrity_policy") != RUNTIME_POLICY:
            raise ValueError("Unsupported or falsely declared Stage5 integrity policy")
        self.manifest_sha256 = expected_manifest_sha256
        self.rows = {}
        for row in self.document["files"]:
            path = _asset(self.root, row["path"])
            if str(path.resolve()) in self.rows or not _sha(row.get("sha256")):
                raise ValueError("Duplicate/unbound Stage5 assets")
            self.rows[str(path.resolve())] = row
        self._proofs = {}
        self.hash_reads = self.cache_hits = self.bytes_hashed = self.edge_checks = self.bytes_edge_read = 0

    def verify(self, path, expected_sha256, *, expected_bytes=None):
        path = Path(path)
        if path.is_symlink() or not path.is_file() or not _sha(expected_sha256):
            raise ValueError("A regular asset and explicit SHA are required")
        identity = _identity(path)
        if expected_bytes is not None and identity[2] != expected_bytes:
            raise ValueError("Asset size changed")
        key = (str(path.resolve()), expected_sha256)
        if key in self._proofs and self._proofs[key]["entity"] == identity:
            self.cache_hits += 1
            return {**self._proofs[key], "hash_read_this_call": False, "same_process_proof_reused": True}
        row = self.rows.get(str(path.resolve()))
        if row is not None and (row["sha256"] != expected_sha256 or row["size_bytes"] != identity[2]):
            raise ValueError("Asset request differs from the pinned upload manifest")
        is_bulk = row is not None and row["role"] in BULK_ROLES and identity[2] > MAX_SMALL_BYTES
        if is_bulk:
            if row.get("edge_digest") != _edge_digest(path):
                raise ValueError("Bulk asset edge digest changed")
            if row.get("npy_header") is not None and row["npy_header"] != _npy_header(path):
                raise ValueError("Bulk NPY shape/dtype/header changed")
            scope = "upload_sha_binding_plus_runtime_size_header_edges_not_full_runtime_sha"
            self.edge_checks += 1
            self.bytes_edge_read += min(EDGE_BYTES, identity[2]) * 2
        else:
            if row is None and identity[2] > MAX_SMALL_BYTES:
                raise ValueError("Unknown large assets cannot skip a pinned full upload audit")
            if file_sha256(path) != expected_sha256:
                raise ValueError("Asset full SHA256 changed")
            self.hash_reads += 1
            self.bytes_hashed += identity[2]
            scope = "actual_full_runtime_sha256"
        if _identity(path) != identity:
            raise ValueError("Asset changed during integrity checks")
        proof = {"path": str(path.resolve()), "sha256": expected_sha256, "size_bytes": identity[2],
            "entity": identity, "verified": True, "integrity_scope": scope,
            "full_runtime_sha256_verified": not is_bulk, "hash_read_this_call": not is_bulk,
            "same_process_proof_reused": False}
        self._proofs[key] = proof
        return dict(proof)

    def manifest(self, path, expected_sha256=None):
        path = Path(path)
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_SMALL_BYTES:
            raise ValueError("Manifests must be regular small assets")
        before = _identity(path)
        data = path.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        row = self.rows.get(str(path.resolve()))
        expected = expected_sha256 or (row["sha256"] if row is not None else None)
        if expected is not None and actual != expected:
            raise ValueError("Manifest actual bytes differ from the pinned SHA")
        if _identity(path) != before:
            raise ValueError("Manifest changed while reading")
        return json.loads(data), actual

    def report(self):
        return {"policy": RUNTIME_POLICY, "manifest_sha256": self.manifest_sha256,
            "runtime_full_large_asset_sha256_performed": False, "upload_manifest_claims_full_sha256": True,
            "actual_runtime_full_sha_reads": self.hash_reads, "actual_runtime_full_sha_bytes": self.bytes_hashed,
            "large_asset_edge_checks": self.edge_checks, "large_asset_edge_bytes_read": self.bytes_edge_read,
            "same_process_cache_hits": self.cache_hits, "asset_bytes_copied": 0,
            "full_sha_of_bulk_middle_bytes_rechecked_at_runtime": False}


def verify_bundle(root, *, expected_manifest_sha256, small_only=False):
    verifier = TieredAssetVerifier(root=root, expected_manifest_sha256=expected_manifest_sha256)
    for row in verifier.document["files"]:
        if small_only and row["role"] in BULK_ROLES:
            continue
        verifier.verify(_asset(root, row["path"]), row["sha256"], expected_bytes=row["size_bytes"])
    return verifier


def build_runtime_integrity_manifest(root, assets):
    """One full private preflight audit for original readonly mmap locations.

    No copying, linking, training, or publication occurs. A common ancestor root
    contains the small audit manifest; its pinned SHA can then be passed to all
    actual spawn workers. This is not a scientific release/compliance proof.
    """
    root = Path(root).resolve()
    target = root / MANIFEST_NAME
    if target.exists():
        raise FileExistsError("Never overwrite an existing immutable integrity audit")
    rows = []
    for asset in assets:
        path = Path(asset["source"]).resolve()
        if not path.is_relative_to(root) or not path.is_file() or path.is_symlink():
            raise ValueError("Private audit assets must be regular files within one root")
        before = _identity(path)
        row = {"path": path.relative_to(root).as_posix(), "role": asset.get("role", "bulk"),
            "size_bytes": before[2], "sha256": file_sha256(path)}
        if asset.get("sha256") is not None and asset["sha256"] != row["sha256"]:
            raise ValueError("Private preflight asset differs from its producer SHA")
        if row["role"] in BULK_ROLES and before[2] > MAX_SMALL_BYTES:
            row["edge_digest"] = _edge_digest(path)
            if path.suffix == ".npy":
                row["npy_header"] = _npy_header(path)
        if _identity(path) != before:
            raise ValueError("Private mmap asset changed during full audit")
        rows.append(row)
    _atomic_json(target, {"format": FORMAT, "integrity_policy": RUNTIME_POLICY,
        "purpose": "private_runtime_integrity_only_not_release", "full_sha256_per_asset_performed_at_build": True,
        "files": rows})
    return {"root": str(root), "expected_manifest_sha256": file_sha256(target)}


def build_stage5_bundle(spec, output, *, project_root):
    """Materialize only explicit inference assets, then audit every actual byte.

    All proof files are included and SHA-bound; this builder does not infer CV or
    compliance success from file names. Root must supply and independently
    validate the actual run reports before publication. Optimizers/resume/private
    labels remain outside this inference package and are never deleted here.
    """
    output, project_root = Path(output).resolve(), Path(project_root).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("A release cannot overwrite an existing bundle")
    output.mkdir(parents=True, exist_ok=True)
    if spec.get("model_scope") != "5fold_ensemble" or type(spec.get("candidate_count")) is not int or spec["candidate_count"] < 1:
        raise ValueError("An explicit real candidate count and five-fold production scope are required")
    rows, used = [], set()
    assets = list(spec.get("assets", []))
    # Scientific source is small, transparent, and immutable within this export.
    if spec.get("include_project_source", True):
        from src.inference.stage4_bundle import _source_allowlist
        names = set(_source_allowlist(project_root))
        names.update({"src/inference/stage5_runtime.py", "src/inference/stage5_bundle.py",
            "src/pipeline/stage5_features.py", "src/pipeline/stage5_training.py",
            "src/inference/stage5_membership_ancestry.py",
            "src/models/forward_sim_wrapper.py", "src/models/stage5_glacier_tensor.py",
            "src/models/stage5_iceberg_tensor.py", "src/retrieval/stage5_spectral_library.py",
            "src/reranker/stage5_ranker.py"})
        for name in sorted(names):
            path = project_root / name
            if not path.is_file():
                raise ValueError("A required Stage5 runtime implementation is missing: " + name)
            assets.append({"source": str(path), "path": path.relative_to(project_root).as_posix(), "role": "source"})
    for asset in assets:
        source = Path(asset["source"]).resolve()
        relative = asset["path"]
        parts = PurePosixPath(relative).parts
        if any(name in relative.lower() for name in PRIVATE_NAMES):
            raise ValueError("Private labels/optimizer/query caches cannot enter production assets")
        if not source.is_file() or source.is_symlink() or relative in used:
            raise ValueError("Unique regular source assets are required")
        role = asset["role"]
        if role == "wheel" and re.match(r"(?:torch|torchvision|torchaudio|nvidia)[-_]", source.name, re.I):
            raise ValueError("Never ship Torch/CUDA wheels over Kaggle's system CUDA Torch")
        # _asset requires existence; validate syntax and containment before copy.
        name = PurePosixPath(relative)
        if not relative or name.is_absolute() or name.as_posix() != relative or "\\" in relative or any(p in {".", ".."} for p in parts):
            raise ValueError("Unsafe inference asset destination")
        target = output.joinpath(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            if role not in BULK_ROLES and role != "model":
                raise OSError("Small source/config copies must not alias editable producer files")
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)
        before = _identity(target)
        full_sha = file_sha256(target)
        if _identity(target) != before:
            raise ValueError("Source asset changed during full upload audit")
        if asset.get("sha256") is not None and asset["sha256"] != full_sha:
            raise ValueError("Supplied inference asset SHA differs from its real bytes")
        row = {"path": relative, "role": role, "size_bytes": before[2], "sha256": full_sha}
        if role in BULK_ROLES and before[2] > MAX_SMALL_BYTES:
            row["edge_digest"] = _edge_digest(target)
            if target.suffix == ".npy":
                row["npy_header"] = _npy_header(target)
        rows.append(row)
        used.add(relative)
    for name in ("catalog_manifest_sha256", "embedding_manifest_sha256"):
        if not _sha(spec.get(name)):
            raise ValueError("Actual immutable catalogue/index manifest SHA required")
    required = {"catalog", "fold_embeddings", "stage2_index", "model_provenance", "runtime_config", "rankers"}
    if not required.issubset(spec.get("layout", {})):
        raise ValueError("Stage5 inference layout is incomplete")
    stage = spec.get("release_stage", "development_rehearsal")
    if stage not in {"development_rehearsal", "formal"}:
        raise ValueError("An explicit development_rehearsal or formal release stage is required")
    release = {"format": FORMAT, "manifest_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "release_stage": stage, "formal_release_evidence_verified": False,
        "python_target": "3.13", "rdkit_version": "2026.03.3", "model_scope": "5fold_ensemble",
        "candidate_count": spec["candidate_count"], "catalogue_description": "mixed biological/public compliant structures",
        "catalog_manifest_sha256": spec["catalog_manifest_sha256"], "embedding_manifest_sha256": spec["embedding_manifest_sha256"],
        "integrity_policy": RUNTIME_POLICY, "full_sha256_per_asset_performed_at_build": True,
        "runtime_full_large_asset_sha256_required": False, "torch_provider": "system_cuda",
        "layout": spec["layout"], "evidence": spec.get("evidence", {}),
        "files": sorted(rows, key=lambda r: r["path"]), "wheel_policy": "offline_missing_dependencies_only_no_torch_or_cuda_wheels",
        "large_asset_bytes_copied_at_runtime": 0}
    for name in ("catalogue_properties_overlay_sha256", "catalogue_mass_overlay_sha256",
            "catalogue_mass_overlay_policy", "catalogue_fingerprint_policy", "dependencies"):
        if name in spec:
            release[name] = spec[name]
    if stage == "formal":
        validate_release_evidence(output, release)
        release["formal_release_evidence_verified"] = True
    _atomic_json(output / MANIFEST_NAME, release)
    return {"manifest_path": str(output / MANIFEST_NAME), "manifest_sha256": file_sha256(output / MANIFEST_NAME),
        "files": len(rows), "bytes": sum(r["size_bytes"] for r in rows), "integrity_policy": RUNTIME_POLICY}


def validate_release_evidence(root, manifest):
    """Gate publication on actual completed-run receipts, never quality goals.

    The host-approved MassSpecGym checkpoint exception and its historical CE
    caveat are explicit. We neither promise zero indirect historical influence
    nor reject an explicitly allowed author release on that invented condition.
    """
    rows = {r["path"]: r for r in manifest["files"]}
    evidence = manifest.get("evidence", {})
    def load(name):
        relative = evidence.get(name)
        if relative not in rows:
            raise ValueError("Formal release lacks SHA-bound actual evidence: " + name)
        row = rows[relative]
        path = _asset(root, relative)
        if row["role"] != "proof" or path.stat().st_size != row["size_bytes"] or file_sha256(path) != row["sha256"]:
            raise ValueError("Formal evidence bytes/role changed: " + name)
        return json.loads(path.read_text()), row["sha256"]
    cv, _ = load("cv")
    if (cv.get("status") != "STAGE5_OUTER_FOLD_RANKERS_EVALUATED" or cv.get("development") is not False
            or cv.get("full_five_fold_scored") is not True or cv.get("validation_molecules") != 1250
            or cv.get("natural_product_molecules") != 250 or cv.get("five_fold_ensemble_used_in_cv") is not False
            or cv.get("truth_candidate_injection") is not False or cv.get("production_rankers_fitted") is not True):
        raise ValueError("Formal release needs all five real outer folds and production tree fits")
    smoke, _ = load("smoke24")
    full, _ = load("offline400")
    replay, replay_sha = load("offline400_report")
    if smoke.get("status") != "STAGE5_SMOKE24_COMPLETED" or smoke.get("actual_molecules") != 24:
        raise ValueError("A real completed 24-molecule smoke receipt is required")
    checks = replay.get("submission_validation", {})
    environment = replay.get("execution_environment", {})
    if (full.get("status") != "STAGE5_FULL400_REPLAY_COMPLETED" or full.get("actual_molecules") != 400
            or full.get("report_sha256") != replay_sha or replay.get("status") != "STAGE5_FULL_INFERENCE_COMPLETED"
            or replay.get("actual_inference_molecules") != 400 or replay.get("fallback_molecules") != 0
            or replay.get("all_current_test_molecules_inferred") is not True
            or replay.get("actual_cuda_scoring_verified") is not True
            or checks.get("assertions_count") != 10 or checks.get("all_passed") is not True
            or environment.get("python_target_executed") != "3.13"
            or environment.get("system_cuda_torch_preserved") is not True):
        raise ValueError("Formal release needs the actual full400 CUDA/Python3.13 report and ten passed checks")
    compliance, _ = load("compliance")
    required_compliance = {"no_direct_proprietary_nist_assets": True, "host_allowed_msg_exception_verified": True,
        "indirect_ce_label_nist_history_disclosed": True, "absolute_zero_indirect_nist_claim": False}
    if (compliance.get("status") != "STAGE5_COMPLIANCE_AUDITED"
            or any(compliance.get(name) is not value for name, value in required_compliance.items())
            or set(compliance.get("approved_forward_models", [])) != {"iceberg", "glacier"}):
        raise ValueError("Actual final asset/compliance review with the disclosed host exception is required")
    return {"validated": True, "quality_targets_used_as_success_evidence": False,
        "t4_45min_claim_requires_separate_actual_t4_measurement": True,
        "absolute_zero_indirect_nist_claim": False}


@contextmanager
def _tiered_library_initializers(verifier):
    """Confine the compatible verifier factory to loader construction only."""
    from src.retrieval import stage4_catalog
    original = stage4_catalog.OnceSHA256Verifier
    stage4_catalog.OnceSHA256Verifier = lambda: verifier
    try:
        yield
    finally:
        stage4_catalog.OnceSHA256Verifier = original


class FixedTreeEnsemble:
    """Predeclared equal weight LGBM/CatBoost query-z fusion; no test fitting."""
    def __init__(self, models):
        self.models = dict(models)
        if set(self.models) != {"lgbm", "catboost"}:
            raise ValueError("Production requires both actual Stage5 tree models")

    def predict(self, record):
        import numpy as np
        values = []
        for model in self.models.values():
            score = np.asarray(model.predict(record), dtype=np.float64)
            scale = score.std() if len(score) else 0.
            values.append((score - score.mean()) / scale if scale > 1e-12 else np.zeros_like(score))
        return np.mean(values, axis=0)

    def rank(self, record, *, top_k=25, guard_context=None, use_guard=True):
        from src.reranker.stage5_ranker import ordered_indices
        order, audit = ordered_indices(record, self.predict(record), guard_context=guard_context, use_guard=use_guard)
        record["production_ranker_guard_audit"] = audit
        return [record["candidates"][i] for i in order[:top_k]]


def load_production_ppm(root, manifest, verifier):
    """Restore the actual all-clean production calibration, never a CV fold."""
    from src.reranker.metfrag_shield import AsymmetricPPMModel
    description = manifest["layout"].get("ppm_model")
    if not isinstance(description, dict):
        raise ValueError("Stage5 production requires its actually fitted all-clean PPM calibration")
    rows = [row for row in manifest["files"] if row["path"] == description.get("path")]
    if len(rows) != 1:
        raise ValueError("The actual production PPM report must have one immutable asset binding")
    row = rows[0]
    path = _asset(root, row["path"])
    verifier.verify(path, row["sha256"], expected_bytes=row["size_bytes"])
    if description.get("sha256", row["sha256"]) != row["sha256"]:
        raise ValueError("Production PPM descriptor/report SHA mismatch")
    ppm = AsymmetricPPMModel.from_report(json.loads(path.read_text()),
        expected_training_manifest_sha256=description.get("training_manifest_sha256"))
    if (ppm.purpose != "production_all_clean" or ppm.excluded_folds or description.get("purpose") != ppm.purpose
            or description.get("molecules") != ppm.molecules):
        raise ValueError("Production PPM cannot use a mismatched reporting-fold calibration or population")
    return ppm, {"available": True, "report_sha256": row["sha256"],
        "training_manifest_sha256": ppm.training_manifest_sha256, "molecules": ppm.molecules,
        "purpose": ppm.purpose, "excluded_folds": [],
        "scope_difference_from_cv": "CV calibrates within each held-out training fold; production uses the verified all-clean public population"}


def load_production_engine(root, manifest, verifier, *, device="cuda", chemistry_workers=4, cache_directory=None):
    import numpy as np
    import torch
    from src.inference.stage4_bundle import _load_predictors, _load_membership_context, verify_catalogue_properties_overlay
    from src.inference.stage4_runtime import BatchedStage4Retriever
    from src.inference.stage3_ensemble import EnsembleFormula
    from src.inference.stage5_runtime import Stage5FeatureEngine
    from src.retrieval.stage4_catalog import Stage4Catalog
    from src.retrieval.spectral_library import SpectrumLibrary
    from src.pipeline.stage4_evaluation import _SeedCatalogueAdapter
    from src.denovo.virtual_np_expansion import VirtualNPExpander
    from src.pipeline.stage4_parallel import DeterministicVirtualNPExpander
    from src.reranker.metfrag_shield import MetFragShield
    from src.reranker.stage5_ranker import load_ranker
    from src.pipeline.stage5_training import validate_stage5_checkpoint
    root = Path(root).resolve()
    layout = manifest["layout"]
    provenance = json.loads(_asset(root, layout["model_provenance"]).read_text())
    config = json.loads(_asset(root, layout["runtime_config"]).read_text())
    ppm, ppm_loading = load_production_ppm(root, manifest, verifier)
    if len(provenance.get("folds", [])) != 5 or {p["fold"] for p in provenance["folds"]} != set(range(5)):
        raise ValueError("Exactly five completed Stage5 NN/CF folds are required")
    child_bindings = {}
    for row in provenance["folds"]:
        nn = row["retriever"]
        source = next(item for item in manifest["files"] if item["path"] == nn["path"] and item["role"] == "model")
        verifier.verify(_asset(root, nn["path"]), nn["checkpoint_sha256"], expected_bytes=source["size_bytes"])
        checkpoint = torch.load(_asset(root, nn["path"]), map_location="cpu", weights_only=True)
        report = json.loads(_asset(root, nn["report_path"]).read_text())
        validate_stage5_checkpoint(checkpoint, report, checkpoint_sha256=nn["checkpoint_sha256"], fold=row["fold"])
        child_bindings[row["fold"]] = {"checkpoint_sha256": nn["checkpoint_sha256"],
            "report_sha256": file_sha256(_asset(root, nn["report_path"])),
            "training_provenance": checkpoint["training_provenance"], "initialization": checkpoint["initialization"],
            "pool_selection_audit_sha256": checkpoint["pool_selection_audit_sha256"]}
        del checkpoint
    overlay = None
    if manifest.get("catalogue_properties_overlay_sha256") or manifest.get("catalogue_mass_overlay_sha256"):
        overlay = verify_catalogue_properties_overlay(root, manifest)
    catalog = Stage4Catalog(_asset(root, layout["catalog"] + "/manifest.json").parent,
        _asset(root, layout["fold_embeddings"] + "/fold_embeddings_manifest.json").parent,
        {r["fold"]: r["retriever"]["checkpoint_sha256"] for r in provenance["folds"]}, verifier=verifier,
        usage="test_deployment_only", expected_catalog_manifest_sha256=manifest["catalog_manifest_sha256"],
        expected_embedding_manifest_sha256=manifest["embedding_manifest_sha256"],
        mass_overlay=_asset(root, overlay["path"]) if overlay else None, mass_overlay_sha256=overlay["sha256"] if overlay else None)
    predictors, formulas = _load_predictors(root, provenance, verifier, manifest, device)
    retriever = BatchedStage4Retriever(catalog, predictors, device=device,
        query_batch_size=config.get("query_batch_size", 32), candidate_batch_size=config.get("candidate_batch_size", 4096),
        pos_weight=config.get("fingerprint_pos_weight", 30.), temperature=config.get("fingerprint_temperature", 1.))
    formula = EnsembleFormula(formulas, batch_size=config.get("formula_batch_size", 16), workers=config.get("formula_workers", 4))
    library = SpectrumLibrary(_asset(root, layout["stage2_index"] + "/manifest.json").parent)
    if layout.get("training_membership_ancestry"):
        from src.inference.stage5_membership_ancestry import load_inherited_membership
        membership = load_inherited_membership(root, layout, provenance, library.manifest,
            reference_rows=library.metadata.height, verifier=verifier, child_bindings=child_bindings)
    else:
        membership = _load_membership_context(root, layout, provenance, library.manifest,
            reference_rows=library.metadata.height, verifier=verifier)
    external_descriptors = [{"root": str(_asset(root, p["path"] + "/manifest.json").parent),
        "manifest_sha256": p["manifest_sha256"]} for p in layout.get("external_spectral_libraries", [])]
    from src.retrieval.stage5_spectral_library import from_descriptors
    from src.pipeline.stage4_evaluation import TrainingMembershipContext
    # Official row identities are exported as a small aligned asset, avoiding a
    # million-row RDKit loop at Kaggle startup. No truth identities are queried.
    if not layout.get("reference_official_keys"):
        raise ValueError("Stage5 needs the actual aligned official reference IK14 array")
    keys_path = _asset(root, layout["reference_official_keys"])
    reference_keys = np.load(keys_path, mmap_mode="r", allow_pickle=False)
    if reference_keys.shape != (library.metadata.height,) or reference_keys.dtype.kind not in {"S", "U"}:
        raise ValueError("Base reference official IK14 array must align with actual indexed rows")
    library = from_descriptors(library, external_descriptors, verifier=verifier)
    if external_descriptors:
        # External source builder already writes canonical official IK14s.
        external_keys = library.metadata["tautomer_inchikey14"].slice(len(reference_keys)).to_numpy().astype("S14")
        reference_keys = np.concatenate([reference_keys.astype("S14", copy=False), external_keys])
    membership = TrainingMembershipContext(membership.training_keys, reference_keys,
        provenance={**membership.provenance, "stage5_external_sources": external_descriptors,
            "scope": "public_actual_training_and_references"})
    with _tiered_library_initializers(verifier):
        adapter = _SeedCatalogueAdapter(catalog)
        seeds = adapter.seed_index()
    options = {**config.get("options", {}), "stage5_external_libraries": external_descriptors}
    virtual = DeterministicVirtualNPExpander(VirtualNPExpander(seeds, adapter,
        include_composed=options.get("virtual_include_composed", False))) if options.get("enable_virtual_np", True) else None
    forward = {}
    if layout.get("forward_config"):
        from src.models.forward_sim_wrapper import from_deployment_config
        forward = from_deployment_config(json.loads(_asset(root, layout["forward_config"]).read_text()), root)
    if layout.get("pubchem_prior"):
        raise ValueError("Materialize row-aligned PubChem arrays in the NEW catalogue; global JSON key lookup is prohibited")
    from src.inference.stage5_runtime import catalogue_pubchem_prior
    extra_channels = catalogue_pubchem_prior(catalog, verifier=verifier)
    base = {"retriever": {"model_scope": "5fold_ensemble", "folds": [r["retriever"]["training_provenance"] for r in provenance["folds"]]},
        "formula": {"model_scope": "5fold_ensemble", "folds": [r["formula"]["training_provenance"] for r in provenance["folds"]]}}
    if type(chemistry_workers) is not int or not 1 <= chemistry_workers <= 20:
        raise ValueError("Chemistry workers are bounded to 1..20")
    engine = Stage5FeatureEngine(catalog=catalog, retriever=retriever, formula=formula, library=library,
        reference_mask=np.ones(library.metadata.height, dtype=bool), base_model_provenance=base, fold=None,
        virtual_expander=virtual, shield=MetFragShield(), ppm_model=ppm, training_membership_context=membership,
        stage2_config=config.get("stage2_config"), options=options,
        execution_options={"chemistry_workers": chemistry_workers, "chemistry_parallel_backend": "spawn"},
        cache_directory=cache_directory, model_binding=config.get("model_score_binding"), forward_simulators=forward,
        extra_channels=extra_channels, tiered_audit={"root": str(root), "expected_manifest_sha256": verifier.manifest_sha256})
    ranker = FixedTreeEnsemble({kind: load_ranker(_asset(root, relative + "/manifest.json").parent)
        for kind, relative in layout["rankers"].items()})
    return engine, ranker, {"catalogue_mmap": True, "catalogue_asset_bytes_copied": 0,
        "chemistry_workers": chemistry_workers, "chemistry_parallel_backend": "spawn",
        "forward_models_loaded": sorted(forward), "fixed_tree_ensemble": {"lgbm": .5, "catboost": .5},
        "ppm_calibration": ppm_loading,
        "production_feature_distribution": "fivefold_nn_ensemble_scored_by_trees_fit_on_singlefold_oof",
        "distribution_shift_covered_by_outer_cv": False}


def run_full_inference(root, test_path, output_path, *, dependency_root, expected_manifest_sha256,
        expected_molecules=None, require_t4x2=False, chemistry_workers=4, chemistry_cache_root=None):
    started = time.monotonic()
    if sys.version_info[:2] != (3, 13):
        raise RuntimeError("Execute the real Python3.13 interpreter")
    root, dependency_root = Path(root).resolve(), Path(dependency_root).resolve()
    # Verify code/config/wheels/models before importing scientific package code.
    # The SAME live verifier subsequently checks bulk headers/edges; no model
    # SHA or large catalogue payload is rescanned in a second verifier object.
    verifier = verify_bundle(root, expected_manifest_sha256=expected_manifest_sha256, small_only=True)
    from src.inference.stage4_bundle import _system_cuda_snapshot, check_execution_environment, block_python_ip_network
    baseline = _system_cuda_snapshot(dependency_root)
    environment = check_execution_environment(root, dependency_root, baseline, require_t4x2=require_t4x2)
    for row in verifier.document["files"]:
        if row["role"] in BULK_ROLES:
            verifier.verify(_asset(root, row["path"]), row["sha256"], expected_bytes=row["size_bytes"])
    manifest = verifier.document
    guard = block_python_ip_network()
    import tempfile
    cache_root = Path(chemistry_cache_root or Path(tempfile.gettempdir()) / "casmi26-stage5-runtime").resolve()
    if cache_root.is_relative_to(root):
        raise ValueError("Current-input cache must not modify readonly inference assets")
    cache_root.mkdir(parents=True, exist_ok=True)
    test_sha = file_sha256(test_path)
    cache_directory = cache_root / (expected_manifest_sha256[:16] + "-" + test_sha[:16])
    engine, ranker, loading = load_production_engine(root, manifest, verifier, chemistry_workers=chemistry_workers,
        cache_directory=cache_directory)
    cold = time.monotonic() - started
    try:
        from src.inference.stage5_runtime import predict_stage5, FULL_STATUS, performance_report
        result = predict_stage5(test_path, output_path, engine=engine, ranker=ranker,
            expected_molecules=expected_molecules, require_cuda=True)
        parallel = engine.execution_report()
    finally:
        engine.close()
    from src.inference.stage4_bundle import validate_chemistry_execution_report
    source = next(row for row in manifest["files"] if row["path"] == "src/pipeline/stage4_parallel.py")
    chemistry_proof = validate_chemistry_execution_report(parallel, expected_workers=chemistry_workers,
        expected_source_sha256=source["sha256"], bundle_root=root)
    worker_profiles = parallel["chemistry_pool"]["worker_initializations"]
    expected_initializer = next(row["sha256"] for row in manifest["files"] if row["path"] == "src/inference/stage5_runtime.py")
    if any(p.get("stage5_initializer_source_sha256") != expected_initializer
            or p.get("small_global_routing_arrays_readonly") is not True
            or p.get("global_concatenated_peak_array_created") is not False for p in worker_profiles):
        raise ValueError("Actual Stage5 workers did not prove source-bound independent readonly source mmaps")
    count = result["test_molecules"]
    elapsed = time.monotonic() - started
    if (result["status"] != FULL_STATUS or result["actual_inference_molecules"] != count
            or result["fallback_molecules"] != 0 or not result["all_current_test_molecules_inferred"]
            or not result["actual_cuda_scoring_verified"] or not result["submission_validation"]["all_passed"]
            or result["submission_validation"]["assertions_count"] != 10):
        raise RuntimeError("Actual full inference or ten format assertions failed")
    if elapsed >= 9 * 3600:
        raise TimeoutError("The actual run exhausted the competition runtime budget")
    if file_sha256(test_path) != test_sha:
        raise ValueError("Actual test bytes changed during inference")
    result.update(execution_environment=environment, network_guard=guard, production_loading=loading,
        cold_start_seconds=cold, inference_loop_elapsed_seconds=result["elapsed_seconds"], elapsed_seconds=elapsed,
        elapsed_scope="fresh worker verification + model loading + full current input + ten assertions",
        parallel_execution=parallel, bundle_verification=verifier.report(), actual_test_sha256=test_sha,
        chemistry_execution_validation=chemistry_proof,
        submission_sha256=file_sha256(output_path), runtime_full_large_asset_sha256_performed=False,
        timing=performance_report(actual_molecules=count, total_seconds=elapsed, loop_seconds=result["elapsed_seconds"]))
    _atomic_json(Path(output_path).with_name(REPORT_NAME), result)
    return result


def main(argv=None):
    import argparse
    import signal
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle-root", "dependency-root", "test-path", "output-path", "chemistry-cache-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--bundle-manifest-sha256", required=True)
    parser.add_argument("--expected-molecules", type=int)
    parser.add_argument("--chemistry-workers", type=int, default=4)
    parser.add_argument("--require-t4x2", action="store_true")
    parser.add_argument("--timeout-seconds", type=float, default=9 * 3600 - 60)
    args = parser.parse_args(argv)
    if not 0 < args.timeout_seconds < 9 * 3600:
        raise ValueError("Actual runtime deadline must fit the official budget")
    def expired(signum, frame):
        raise TimeoutError("Actual inference deadline expired")
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, args.timeout_seconds)
    sys.path[:0] = [str(args.dependency_root.resolve()), str(args.bundle_root.resolve())]
    result = run_full_inference(args.bundle_root, args.test_path, args.output_path,
        dependency_root=args.dependency_root, expected_manifest_sha256=args.bundle_manifest_sha256,
        expected_molecules=args.expected_molecules, require_t4x2=args.require_t4x2,
        chemistry_workers=args.chemistry_workers, chemistry_cache_root=args.chemistry_cache_root)
    print(json.dumps({"status": result["status"], "actual_inference_molecules": result["actual_inference_molecules"],
        "fallback_molecules": result["fallback_molecules"], "elapsed_seconds": result["elapsed_seconds"],
        "timing": result["timing"], "kaggle_submitted": False}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
