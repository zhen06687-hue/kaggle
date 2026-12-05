"""Audited Stage 3 release packaging and fresh, observed-only offline inference.

Top-level imports are standard-library only, so checksums can be checked before
installing local scientific wheels. Preparation never downloads or installs
packages, publishes a dataset, or submits a competition prediction.
"""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from email.parser import BytesParser
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
import zipfile

BUNDLE_FORMAT = "casmi26-stage3-offline-v1"
MANIFEST_NAME = "stage3_bundle_manifest.json"
FEATURES = ("stage2", "cosine", "fingerprint", "formula", "np_prior")
BINDING_KEYS = ("purpose", "training_scope", "excluded_training_folds", "training_audit_sha256",
    "train_indices_sha256", "metadata_sha256", "raw_train_sha256", "cv_selection_report_sha256",
    "observed_cache_manifest_sha256", "checkpoint_sha256", "training_rows")
CATALOG_FILES = ("manifest.json", "masses.npy", "formula_hashes.npy", "source_flags.npy",
    "np_likeness.npy", "fingerprints.npy", "keys.npy", "smiles_offsets.npy", "smiles.utf8",
    "structures.parquet", "embeddings.npy")
INDEX_FILES = ("manifest.json", "metadata.parquet", "mz.npy", "intensity.npy", "entropy_intensity.npy",
    "offsets.npy", "mass_order.npy", "sorted_masses.npy", "row_id_to_index.npy")
PORTABLE_IDENTITY_FILES = ("manifest.json", "identities.parquet")
SOURCE_ALLOWLIST = (
    "LICENSE", "NOTICE.md", "src/__init__.py", "src/chemistry/__init__.py",
    "src/chemistry/adducts.py", "src/chemistry/mol_utils.py", "src/chemistry/official_identity.py",
    "src/chemistry/mass_triangulation.py", "src/data/__init__.py", "src/data/spectra.py",
    "src/data/parquet.py", "src/data/stage3_identity_cache.py", "src/data/stage3_graph_cache.py",
    "src/data/stage3_portable_identity_cache.py", "src/data/stage3_prepared_graphs.py", "src/analog/__init__.py",
    "src/analog/transformations.py", "src/analog/analog_propagation.py", "src/retrieval/__init__.py",
    "src/retrieval/index.py", "src/retrieval/spectral_library.py", "src/retrieval/candidate_db.py",
    "src/retrieval/catalog_embeddings.py",
    "src/models/__init__.py", "src/models/jestr_mist_retriever.py", "src/models/formula_net.py",
    "src/models/formula_enum_accel.py", "src/models/formula_features.py", "src/pipeline/__init__.py", "src/pipeline/stage2.py",
    "src/pipeline/stage3.py", "src/pipeline/stage3_formula.py", "src/pipeline/stage3_evaluation.py",
    "src/pipeline/stage3_gpu_scoring.py", "src/pipeline/stage3_batched_formula.py",
    "src/evaluation/metrics.py", "src/utils/__init__.py",
    "src/utils/artifacts.py", "src/inference/__init__.py", "src/inference/submission.py",
    "src/inference/stage3_bundle.py", "src/inference/stage3_ensemble.py", "src/inference/stage3_deployment_preparation.py",
)
RUNTIME_SEEDS = frozenset({"numpy", "polars", "polars-runtime-32", "pyarrow", "rdkit", "pillow",
                           "numba", "llvmlite", "torch"})
SOURCES = frozenset({"train", "coconut", "lotus", "npatlas", "hmdb", "chebi", "massspecgym", "pubchem"})
PRIVATE_FIELDS = frozenset({"truth_smiles", "molecule_id", "novelty_class", "row_id", "row_ids",
    "query_indices", "ground_truth", "forbidden_candidate_keys", "forbidden_candidate_keys.parquet",
    "private_features", "details", "predictions"})


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _json(path):
    return json.loads(Path(path).read_text())


def _write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _safe_path(root, relative):
    root, name = Path(root).resolve(), Path(relative)
    target = root / name
    if (name.is_absolute() or ".." in name.parts or not name.parts
            or target.is_symlink() or not target.resolve().is_relative_to(root)):
        raise ValueError("Unsafe bundle asset path")
    return target


def _assert_no_private_fields(value):
    if isinstance(value, dict):
        if set(value) & PRIVATE_FIELDS:
            raise ValueError("Production proof contains per-query labels, predictions, or private CV inputs")
        for child in value.values():
            _assert_no_private_fields(child)
    elif isinstance(value, list):
        for child in value:
            _assert_no_private_fields(child)


def validate_evaluation_reports(cv_path, formula_path):
    """Require real complete reporting/nested contexts; return aggregate proof only."""
    report, formula = _json(cv_path), _json(formula_path)
    if report.get("status") == "STAGE3_OUTER_OOF_LEVEL2_CROSSFIT_EVALUATED":
        from src.inference.stage3_ensemble import validate_ensemble_evaluation_reports
        return validate_ensemble_evaluation_reports(cv_path, formula_path)
    if (report.get("status") != "STAGE3_NESTED_OOF_EVALUATED"
            or report.get("full_five_fold_cv_completed") is not True
            or report.get("nested_fusion_completed") is not True
            or report.get("formula_model_included") is not True or report.get("synthetic") is True):
        raise ValueError("Release requires completed five-fold nested OOF including FormulaNet")
    for key in ("metadata_sha256", "raw_train_sha256", "candidate_db_manifest_sha256", "stage2_index_manifest_sha256"):
        if not _digest(report.get(key)):
            raise ValueError("Evaluation is missing an input provenance digest: " + key)
    contexts = report.get("checkpoints", [])
    expected = {(None, fold) for fold in range(5)} | {(outer, inner) for outer in range(5)
                                                            for inner in range(5) if outer != inner}
    actual = {(entry.get("outer_fold"), entry.get("query_fold")) for entry in contexts}
    if actual != expected or len(contexts) != len(expected):
        raise ValueError("Evaluation requires five reporting and twenty nested checkpoint contexts")
    checkpoint_proof = []
    for entry in contexts:
        excluded = {entry["query_fold"]} | ({entry["outer_fold"]} if entry["outer_fold"] is not None else set())
        proof = {"outer_fold": entry["outer_fold"], "query_fold": entry["query_fold"]}
        for kind in ("retriever", "formula"):
            bound = entry.get(kind) or {}
            if (set(bound.get("excluded_training_folds", [])) != excluded
                    or not _digest(bound.get("checkpoint_sha256"))
                    or bound.get("metadata_sha256") != report["metadata_sha256"]
                    or bound.get("raw_train_sha256") != report["raw_train_sha256"]):
                raise ValueError("Evaluation model lacks its actual held-out/data binding")
            if kind == "formula" and (bound.get("formal_training_completed") is not True
                                        or bound.get("optimizer_steps", 0) < 1):
                raise ValueError("Evaluation includes an untrained formula checkpoint")
            proof[kind + "_checkpoint_sha256"] = bound["checkpoint_sha256"]
        checkpoint_proof.append(proof)
    contrasts = {}
    for contrast in ("original", "expanded"):
        value = report.get("candidate_contrasts", {}).get(contrast, {})
        metrics = value.get("ablations", {}).get("nested_fusion", {})
        if (metrics.get("overall", {}).get("molecules") != 1250
                or metrics.get("natural_products", {}).get("molecules") != 250
                or set(metrics.get("by_fold", {})) != {str(fold) for fold in range(5)}
                or any(metrics["by_fold"][str(fold)].get("molecules") != 250 for fold in range(5))):
            raise ValueError("Release evaluation lacks complete 1250/250 original/expanded OOF metrics")
        mrr = metrics["overall"].get("mrr_at_25")
        if not isinstance(mrr, (float, int)) or not math.isfinite(mrr) or not 0 <= mrr <= 1:
            raise ValueError("Invalid OOF metric")
        tuning = value.get("tuning", {})
        if (set(tuning) != {str(fold) for fold in range(5)}
                or any(tuning[str(fold)].get("outer_labels_used") != 0
                       or tuning[str(fold)].get("required_model_exclusions_verified") is not True
                       for fold in range(5))):
            raise ValueError("Fusion tuning lacks its outer-label exclusion audit")
        contrasts[contrast] = {key: metrics[key] for key in
            ("overall", "by_class", "natural_products", "by_fold", "coverage") if key in metrics}
    if (formula.get("full_five_fold_formula_cv_completed") is not True
            or formula.get("truth_candidate_injection") is not False
            or formula.get("enumeration_failures_counted_as_misses") is not True
            or formula.get("synthetic") is True or formula.get("metrics", {}).get("molecules") != 1250
            or set(formula.get("per_fold", {})) != {str(fold) for fold in range(5)}
            or any(formula["per_fold"][str(fold)].get("molecules") != 250 for fold in range(5))):
        raise ValueError("Release requires actual complete five-fold formula recall")
    formula_bindings = formula.get("checkpoint_provenance_by_fold", {})
    if set(formula_bindings) != {str(fold) for fold in range(5)}:
        raise ValueError("Formula recall lacks actual five-fold checkpoint provenance")
    scoring_contexts = {entry["query_fold"]: entry["formula"] for entry in contexts if entry["outer_fold"] is None}
    for fold in range(5):
        binding = formula_bindings[str(fold)]
        if (binding.get("checkpoint_sha256") != scoring_contexts[fold]["checkpoint_sha256"]
                or binding.get("metadata_sha256") != report["metadata_sha256"]
                or binding.get("raw_train_sha256") != report["raw_train_sha256"]
                or set(binding.get("excluded_training_folds", [])) != {fold}
                or binding.get("formal_training_completed") is not True or binding.get("optimizer_steps", 0) < 1):
            raise ValueError("Formula recall report is unrelated to the evaluated held-out checkpoints")
    for key in ("top_1", "top_5", "top_10"):
        value = formula["metrics"].get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid held-out formula recall")
    proof = {"cv_selection_report_sha256": file_sha256(cv_path),
        "formula_cv_report_sha256": file_sha256(formula_path), "status": report["status"],
        "raw_train_sha256": report["raw_train_sha256"], "metadata_sha256": report["metadata_sha256"],
        "candidate_db_manifest_sha256_at_cv": report["candidate_db_manifest_sha256"],
        "stage2_index_manifest_sha256": report["stage2_index_manifest_sha256"],
        "candidate_contrasts": contrasts, "formula_recall": formula["metrics"],
        "formula_checkpoint_provenance_by_fold": formula_bindings,
        "checkpoint_contexts": checkpoint_proof, "per_query_data_distributed": False}
    _assert_no_private_fields(proof)
    return proof


def production_fusion_config(cv_path):
    report = _json(cv_path)
    if report.get("status") == "STAGE3_OUTER_OOF_LEVEL2_CROSSFIT_EVALUATED":
        from src.inference.stage3_ensemble import ensemble_fusion_config
        return ensemble_fusion_config(cv_path)
    folds = report.get("candidate_contrasts", {}).get("expanded", {}).get("fusion_weights", {})
    if set(folds) != {str(fold) for fold in range(5)}:
        raise ValueError("Production fusion requires five nested reporting-fold weight vectors")
    means = dict.fromkeys(FEATURES, 0.)
    for fold in range(5):
        weights = folds[str(fold)]
        if set(weights) != set(FEATURES):
            raise ValueError("Production fusion must include all five validated evidence sources")
        values = [float(weights[name]) for name in FEATURES]
        if any(not math.isfinite(value) or value < 0 for value in values) or sum(values) <= 0:
            raise ValueError("Invalid nested fusion weights")
        for name, value in zip(FEATURES, values):
            means[name] += value / sum(values) / 5
    return {"selection_method": "mean_of_nested_reporting_fold_weights",
            "cv_selection_report_sha256": file_sha256(cv_path), "weights": means}


def runtime_requirements(project):
    pins = {}
    for name in ("requirements_stage2_lock.txt", "requirements_stage3_models.txt"):
        for line in (Path(project) / name).read_text().splitlines():
            match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([^\s]+)", line.strip())
            if match:
                key = re.sub(r"[-_.]+", "-", match[1]).lower()
                if key in RUNTIME_SEEDS:
                    pins[key] = match[2]
    if set(pins) != RUNTIME_SEEDS or pins["rdkit"] != "2026.3.3":
        raise ValueError("Release needs exact Stage3 runtime pins and official RDKit 2026.3.3")
    return [name + "==" + pins[name] for name in sorted(pins)]


def validate_wheelhouse(wheelhouse, requirements):
    """Resolve only local CPython3.13 Linux CPU wheels by target metadata.

    This verifies tags and dependency closure. It does not claim that a Python
    3.13 interpreter actually executed the native extensions on this machine.
    """
    from packaging.markers import default_environment
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    from packaging.tags import compatible_tags, cpython_tags, parse_tag
    from packaging.utils import canonicalize_name, parse_wheel_filename
    from packaging.version import Version
    platforms = [f"manylinux_2_{minor}_x86_64" for minor in range(28, 4, -1)]
    platforms += ["manylinux2014_x86_64", "manylinux2010_x86_64", "manylinux1_x86_64"]
    tags = set(cpython_tags((3, 13), platforms=platforms)) | set(compatible_tags((3, 13), interpreter="cp313", platforms=platforms))
    environment = default_environment()
    environment.update(python_version="3.13", python_full_version="3.13.0", implementation_name="cpython",
        implementation_version="3.13.0", platform_python_implementation="CPython", sys_platform="linux",
        platform_system="Linux", platform_machine="x86_64", extra="")
    wheels = {}
    for path in sorted(Path(wheelhouse).glob("*.whl")):
        if path.is_symlink() or not path.is_file():
            raise ValueError("Wheelhouse assets must be regular files")
        name, version, _, wheel_tags = parse_wheel_filename(path.name)
        if not (wheel_tags & tags):
            continue
        with zipfile.ZipFile(path) as archive:
            # PEP 427 places the wheel's own dist-info at archive root.
            # Vendored packages (for example setuptools/_vendor) may retain
            # their metadata; those are not additional installed distributions.
            metadata_paths = [entry for entry in archive.namelist()
                              if entry.count("/") == 1 and entry.endswith(".dist-info/METADATA")]
            if len(metadata_paths) != 1:
                raise ValueError("Wheel has ambiguous distribution metadata")
            wheel_paths = [entry for entry in archive.namelist()
                           if entry.count("/") == 1 and entry.endswith(".dist-info/WHEEL")]
            if len(wheel_paths) != 1:
                raise ValueError("Wheel lacks an unambiguous ABI/platform declaration")
            if metadata_paths[0].rsplit("/", 1)[0] != wheel_paths[0].rsplit("/", 1)[0]:
                raise ValueError("Wheel metadata and ABI declaration refer to different distributions")
            declaration = BytesParser().parsebytes(archive.read(wheel_paths[0]))
            declared_tags = set()
            for tag in declaration.get_all("Tag", []):
                declared_tags.update(parse_tag(tag))
            if declared_tags != wheel_tags:
                raise ValueError("Wheel filename and internal ABI/platform tags disagree")
            metadata = BytesParser().parsebytes(archive.read(metadata_paths[0]))
            if canonicalize_name(metadata["Name"]) != name or Version(metadata["Version"]) != version:
                raise ValueError("Wheel filename and package metadata disagree")
            if not SpecifierSet(metadata.get("Requires-Python", "")).contains("3.13.0"):
                continue
            dependencies = [Requirement(value) for value in metadata.get_all("Requires-Dist", [])]
            active = [requirement for requirement in dependencies if requirement.marker is None
                      or requirement.marker.evaluate(environment)]
            if name == "torch" and (any(canonicalize_name(req.name).startswith(("nvidia-", "cuda-"))
                    or canonicalize_name(req.name) == "triton" for req in active)
                    or any(re.search(r"(?:^|/)(?:lib)?(?:torch_cuda|cudart|cublas|cudnn)[^/]*\.(?:so|dll|dylib)", entry)
                           for entry in archive.namelist())):
                continue
        wheels.setdefault(name, []).append({"path": path, "version": version, "dependencies": active})
    queue, constraints, selected = deque(), {}, {}
    for value in requirements:
        requirement = Requirement(value)
        if (requirement.url or requirement.extras or not str(requirement.specifier)
                or not str(requirement.specifier).startswith("==")):
            raise ValueError("Runtime seed requirements must be exact package pins")
        queue.append(requirement)
    while queue:
        requirement = queue.popleft()
        if requirement.url or requirement.extras:
            raise ValueError("URL dependencies and undeclared dependency extras are unsupported")
        name = canonicalize_name(requirement.name)
        if name.startswith(("nvidia-", "cuda-")) or name == "triton":
            raise ValueError("Stage3 CPU bundle cannot include CUDA runtime packages")
        constraints.setdefault(name, []).append(requirement.specifier)
        if name in selected:
            if not all(spec.contains(selected[name]["version"]) for spec in constraints[name]):
                raise ValueError("Local wheel constraints conflict; supply one consistent complete wheelhouse")
            continue
        candidates = [wheel for wheel in wheels.get(name, [])
                      if all(spec.contains(wheel["version"]) for spec in constraints[name])]
        if not candidates:
            raise ValueError("Missing compatible Python3.13 CPU wheel or transitive dependency: " + name)
        selected[name] = sorted(candidates, key=lambda row: (row["version"], row["path"].name))[-1]
        queue.extend(selected[name]["dependencies"])
    pins = [name + "==" + str(selected[name]["version"]) for name in sorted(selected)]
    return {"python_target": "3.13", "platform_target": "Linux x86_64, glibc >=2.28",
            "cpu_only": True, "wheel_metadata_closure_checked": True,
            "target_runtime_executed": False, "requirements": pins,
            "files": [{"name": selected[name]["path"].name, "sha256": file_sha256(selected[name]["path"])}
                      for name in sorted(selected)]}


def _copy(source, destination, *, link=False):
    source, destination = Path(source), Path(destination)
    if not source.is_file() or source.is_symlink():
        raise ValueError("Missing or unsafe release asset: " + source.name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if link:
        try:
            os.link(source, destination)
            return
        except OSError:
            pass
    shutil.copy2(source, destination)


def _verify_inventory(directory, entries, *, name_key="name"):
    for entry in entries:
        path = _safe_path(directory, entry[name_key])
        if (not path.is_file() or file_sha256(path) != entry["sha256"]
                or path.stat().st_size != entry.get("size_bytes", entry.get("bytes"))):
            raise ValueError("Source artifact inventory mismatch")


def validate_catalog(catalog, retriever_provenance):
    import numpy as np
    from src.retrieval.candidate_db import CandidateDB
    database = CandidateDB(catalog, verify_hashes=True)
    manifest = database.manifest
    embedding = manifest.get("embeddings") or {}
    if (manifest.get("development_record_limit") is not None or len(database) < 1
            or embedding.get("checkpoint_sha256") != retriever_provenance["checkpoint_sha256"]
            or embedding.get("training_manifest_sha256") != retriever_provenance["training_audit_sha256"]
            or embedding.get("row_keys_sha256") != file_sha256(Path(catalog) / "keys.npy")
            or embedding.get("shape") != [len(database), 256] or embedding.get("dtype") != "float16"
            or embedding.get("l2_normalized") is not True or database.embeddings is None
            or database.embeddings.dtype != np.float16):
        raise ValueError("Release catalogue requires complete final-tower-bound 256D float16 embeddings")
    if set(manifest["files"]) != set(CATALOG_FILES) - {"manifest.json"}:
        raise ValueError("Unexpected/missing candidate catalogue assets")
    for start in range(0, len(database), 8192):
        block = np.asarray(database.embeddings[start:start + 8192], dtype=np.float32)
        if not np.isfinite(block).all() or np.any(np.abs(np.linalg.norm(block, axis=1) - 1) > 2e-3):
            raise ValueError("Candidate molecular embeddings are not finite normalized vectors")
    return manifest


def _load_original_identity_cache(directory, originals, metadata_sha256):
    from src.data.stage3_portable_identity_cache import load_portable_identity_cache
    cache = load_portable_identity_cache(directory, originals)
    if cache.report()["metadata_sha256"] != metadata_sha256:
        raise ValueError("Original identity cache belongs to different production metadata")
    return cache


def validate_stage2_config(value):
    """Keep only the actual Stage2 predictor schema; never copy a CV report."""
    _assert_no_private_fields(value)
    if not isinstance(value, dict):
        raise ValueError("Stage2 production config must be a mapping")
    if "pipeline_config" in value:
        if set(value) - {"pipeline_config", "inference"}:
            raise ValueError("Unexpected Stage2 config wrapper fields")
        value = value["pipeline_config"]
    allowed = {"variant", "weights", "mass_ppm", "analog_ppm", "max_mass_hypotheses",
        "max_analog_parents", "max_products_per_transform", "max_analog_candidates",
        "max_query_spectra_analog", "analog_weight", "analog_parent_min_score", "top_k"}
    weights = {"entropy", "neutral_loss_entropy", "sqrt_cosine", "instrument_match", "adduct_match",
               "energy_match", "max_aggregation_weight", "top3_aggregation_weight"}
    if not isinstance(value, dict) or set(value) - allowed:
        raise ValueError("Unexpected Stage2 production predictor configuration")
    if value.get("variant", "entropy_multi_analog") != "entropy_multi_analog":
        raise ValueError("Stage3 fusion requires its evaluated Stage2 entropy/analog predictor")
    for key, item in value.items():
        if key == "variant":
            continue
        pairs = item.items() if key == "weights" and isinstance(item, dict) else [(key, item)]
        if key == "weights" and (not isinstance(item, dict) or set(item) - weights):
            raise ValueError("Unexpected Stage2 evidence weights")
        for _, number in pairs:
            if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number) or number < 0:
                raise ValueError("Invalid Stage2 numeric configuration")
    return value


def validate_licenses(catalog_manifest, evidence):
    records = []
    for source in catalog_manifest.get("sources", []):
        name = source.get("name")
        if (name not in SOURCES or source.get("license_reviewed") is not True
                or source.get("training_allowed") is not True or source.get("redistribution_allowed") is not True
                or source.get("redistribution_scope") not in {"public", "private_competition"}
                or not source.get("review_date") or not source.get("license_id")
                or not _digest(source.get("sha256"))
                or not all(str(source.get(key, "")).startswith("https://") for key in ("license_url", "provenance_url"))):
            raise ValueError("Catalogue source lacks reviewed training and redistribution evidence")
        if name == "train" and (source["redistribution_scope"] != "private_competition"
                                 or source["license_id"] != "competition-private"):
            raise ValueError("Official training structures require private competition scope")
        path = Path(evidence.get(name, ""))
        if not path.is_file() or path.is_symlink() or path.stat().st_size < 1:
            raise ValueError("Missing captured license evidence for source: " + str(name))
        records.append({key: source[key] for key in ("name", "sha256", "provenance_url", "license_id",
            "license_url", "review_date", "redistribution_scope")})
        records[-1].update(evidence_path="licenses/" + name + ".txt", evidence_sha256=file_sha256(path))
    if not records:
        raise ValueError("Release needs actual reviewed source provenance")
    return {"redistribution_scope": "private_competition", "public_release_allowed": False,
            "reason": "The attached Stage2 reference index includes official competition training spectra",
            "sources": records}


def prepare_bundle(specification, output, *, project, base_directory=None, link_assets=False):
    """Validate real artifacts, then atomically publish a compact offline directory."""
    if specification.get("model_scope") == "5fold_ensemble":
        return _prepare_ensemble_bundle(specification, output, project=project,
                                       base_directory=base_directory, link_assets=link_assets)
    from src.pipeline.stage3_evaluation import validate_release_checkpoint_provenance
    from src.pipeline.stage3_evaluation import RetrieverPredictor
    from src.pipeline.stage3_formula import FormulaPredictor
    project, output = Path(project).resolve(), Path(output).resolve()
    base = Path(base_directory or ".").resolve()
    def path(name):
        value = Path(specification[name])
        return value if value.is_absolute() else base / value
    if output.is_relative_to(project.parent):
        raise ValueError("Large offline assets must be prepared outside the Git repository")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Release output must be a new or empty directory")
    cv_path, formula_cv_path = path("cv_selection_report"), path("formula_cv_report")
    evaluation = validate_evaluation_reports(cv_path, formula_cv_path)
    provenance = {}
    for kind in ("retriever", "formula"):
        indices_key = kind + "_train_indices" if kind + "_train_indices" in specification else "train_indices"
        provenance[kind] = validate_release_checkpoint_provenance(path(kind + "_checkpoint"),
            path(kind + "_training_audit"), metadata_path=path("metadata"), raw_train_path=path("raw_train"),
            train_indices_path=path(indices_key), cv_selection_report_path=cv_path,
            observed_cache_manifest_path=path("observed_cache_manifest"))
        if set(provenance[kind]) - set(BINDING_KEYS):
            raise ValueError("Release checkpoint returned unrecognized provenance fields")
    # Strict state-dict loading prevents placeholder or truncated weights from
    # being packaged merely because a metadata document claims training passed.
    model = RetrieverPredictor.from_checkpoint(path("retriever_checkpoint"), provenance=provenance["retriever"],
                                               device="cpu", allow_production=True)
    del model
    model = FormulaPredictor.from_checkpoint(path("formula_checkpoint"), provenance=provenance["formula"],
                                             device="cpu", allow_production=True)
    del model
    catalog = validate_catalog(path("candidate_db"), provenance["retriever"])
    cv_catalog = _json(path("candidate_db_cv_manifest"))
    if file_sha256(path("candidate_db_cv_manifest")) != evaluation["candidate_db_manifest_sha256_at_cv"]:
        raise ValueError("Preserved catalogue CV manifest differs from the evaluated catalogue")
    expected_catalog_files = {name: details for name, details in cv_catalog.get("files", {}).items()
                              if name != "embeddings.npy"}
    actual_catalog_files = {name: details for name, details in catalog.get("files", {}).items()
                            if name != "embeddings.npy"}
    if (not expected_catalog_files or expected_catalog_files != actual_catalog_files
            or any(catalog.get(key) != cv_catalog.get(key) for key in
                   ("rows", "identity", "mass_range_da", "elements", "sources", "development_record_limit"))):
        raise ValueError("Production catalogue structures differ from the verified CV catalogue")
    evidence = {name: str(Path(value) if Path(value).is_absolute() else base / value)
                for name, value in specification.get("license_evidence", {}).items()}
    licenses = validate_licenses(catalog, evidence)
    index_manifest = _json(path("stage2_index") / "manifest.json")
    if (index_manifest.get("status") != "complete"
            or file_sha256(path("stage2_index") / "manifest.json") != evaluation["stage2_index_manifest_sha256"]):
        raise ValueError("Production Stage2 index differs from the verified evaluation index")
    _verify_inventory(path("stage2_index"), index_manifest["files"])
    if set(entry["name"] for entry in index_manifest["files"]) != set(INDEX_FILES) - {"manifest.json"}:
        raise ValueError("Unexpected Stage2 index inventory")
    stage2_configuration = validate_stage2_config(_json(path("stage2_config")))
    fusion = production_fusion_config(cv_path)
    if "fusion_config" in specification and _json(path("fusion_config")) != fusion:
        raise ValueError("Requested fusion configuration differs from nested-derived production weights")
    requirements = runtime_requirements(project)
    wheels = validate_wheelhouse(path("wheelhouse"), requirements)
    import polars as pl
    original = pl.read_parquet_schema(path("original_candidates"))
    if not {"normalized_smiles", "exact_neutral_mass"} <= set(original) or set(original) - {
            "normalized_smiles", "exact_neutral_mass", "tautomer_inchikey14"}:
        raise ValueError("Production original candidates must be a compact structure/mass-only table")
    # Instantiate the exact production control catalogue now, before publication.
    from src.pipeline.stage3_evaluation import OriginalCandidateCatalogue
    original_identity = None
    if specification.get("original_identity_cache"):
        original_identity = _load_original_identity_cache(path("original_identity_cache"), path("original_candidates"),
                                                          provenance["retriever"]["metadata_sha256"])
    if not OriginalCandidateCatalogue(path("original_candidates"), identity_cache=original_identity).candidates:
        raise ValueError("Production original candidate catalogue is empty")
    for kind in ("retriever", "formula"):
        _assert_no_private_fields(_json(path(kind + "_training_audit")))
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output.name + ".pending-", dir=output.parent))
    try:
        for name in SOURCE_ALLOWLIST:
            _copy(_safe_path(project, name), staging / name)
        for name in CATALOG_FILES:
            _copy(_safe_path(path("candidate_db"), name), staging / "catalog" / name, link=link_assets)
        for name in INDEX_FILES:
            _copy(_safe_path(path("stage2_index"), name), staging / "stage2_index" / name, link=link_assets)
        for kind in ("retriever", "formula"):
            _copy(path(kind + "_checkpoint"), staging / "models" / (kind + ".pt"), link=link_assets)
            _copy(path(kind + "_training_audit"), staging / "proof" / (kind + "_training_audit.json"))
        _copy(path("original_candidates"), staging / "original_candidates.parquet", link=link_assets)
        if original_identity is not None:
            for name in PORTABLE_IDENTITY_FILES:
                _copy(_safe_path(path("original_identity_cache"), name), staging / "original_identity_cache" / name,
                      link=link_assets)
        _write_json(staging / "stage2_config.json", stage2_configuration)
        for record in licenses["sources"]:
            _copy(evidence[record["name"]], staging / record["evidence_path"])
        for record in wheels["files"]:
            _copy(path("wheelhouse") / record["name"], staging / "wheels" / record["name"], link=link_assets)
        _write_json(staging / "fusion_config.json", fusion)
        _write_json(staging / "license_provenance.json", licenses)
        _write_json(staging / "evaluation_proof.json", evaluation)
        _write_json(staging / "model_provenance.json", provenance)
        _write_json(staging / "wheel_proof.json", wheels)
        (staging / "offline_requirements.txt").write_text("\n".join(wheels["requirements"]) + "\n")
        config = {"max_runtime_seconds": float(specification.get("max_runtime_seconds", 30600)),
                  "candidate_batch_size": int(specification.get("candidate_batch_size", 128)),
                  "device": "cpu", "expected_molecules": None}
        if not 0 < config["max_runtime_seconds"] < 32400 or config["candidate_batch_size"] < 1:
            raise ValueError("Invalid production inference runtime limits")
        _write_json(staging / "config.json", config)
        files = [{"path": file.relative_to(staging).as_posix(), "size_bytes": file.stat().st_size,
                  "sha256": file_sha256(file)} for file in sorted(staging.rglob("*")) if file.is_file()]
        manifest = {"format": BUNDLE_FORMAT, "status": "STAGE3_BUNDLE_PREPARED",
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "python_target": "3.13",
            "redistribution_scope": "private_competition", "public_release_allowed": False,
            "rdkit_runtime": "2026.03.3", "source_allowlist": list(SOURCE_ALLOWLIST),
            "catalog_allowlist": list(CATALOG_FILES), "stage2_index_allowlist": list(INDEX_FILES),
            "candidate_rows": catalog["rows"], "final_checkpoint_sha256": provenance["retriever"]["checkpoint_sha256"],
            "original_identity_cache_included": original_identity is not None,
            "cv_selection_report_sha256": evaluation["cv_selection_report_sha256"],
            "entrypoint": "src.inference.stage3_bundle.run_bundle_inference", "files": files,
            "full_test_offline_inference_executed": False, "kaggle_uploaded": False, "kaggle_submitted": False,
            "excluded": ["raw train/test", "CV truths", "CV blacklists", "training row manifests",
                         "private OOF features", "cached test predictions", "credentials", "proprietary NIST"]}
        _write_json(staging / MANIFEST_NAME, manifest)
        verify_bundle(staging)
        if output.exists():
            output.rmdir()
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {"output": str(output), "files": len(files), "bytes": sum(row["size_bytes"] for row in files),
            "bundle_manifest_sha256": file_sha256(output / MANIFEST_NAME), "status": manifest["status"],
            "full_test_offline_inference_executed": False, "kaggle_submitted": False}



def _prepare_ensemble_bundle(specification, output, *, project, base_directory=None, link_assets=False):
    """Package five actual outer models without inventing production retrains."""
    import numpy as np
    from src.pipeline.stage3_evaluation import validate_checkpoint_provenance, RetrieverPredictor, OriginalCandidateCatalogue
    from src.pipeline.stage3_formula import FormulaPredictor
    from src.retrieval.candidate_db import CandidateDB
    from src.retrieval.catalog_embeddings import FoldCatalogueEmbeddingProvider
    project, output, base = Path(project).resolve(), Path(output).resolve(), Path(base_directory or ".").resolve()
    def path(name):
        value = Path(specification[name]); return value if value.is_absolute() else base / value
    def entry_path(entry, name):
        value = Path(entry[name]); return value if value.is_absolute() else base / value
    if output.is_relative_to(project.parent) or (output.exists() and any(output.iterdir())):
        raise ValueError("Ensemble bundle needs a new output outside Git")
    evaluation = validate_evaluation_reports(path("cv_selection_report"), path("formula_cv_report"))
    if evaluation.get("model_scope") != "5fold_ensemble":
        raise ValueError("Five-fold ensemble requires its actual outer evaluation report")
    raw_sha, meta_sha = file_sha256(path("raw_train")), file_sha256(path("metadata"))
    if raw_sha != evaluation["raw_train_sha256"] or meta_sha != evaluation["metadata_sha256"]:
        raise ValueError("Deployment inputs differ from actual outer OOF")
    entries = sorted(specification.get("folds", []), key=lambda row: row["fold"])
    if [row.get("fold") for row in entries] != list(range(5)):
        raise ValueError("Deployment requires exactly five outer-fold model entries")
    provenance = {"model_scope": "5fold_ensemble", "folds": []}
    for entry in entries:
        fold = entry["fold"]; proofs = {"fold": fold}
        for kind in ("retriever", "formula"):
            proof = validate_checkpoint_provenance(entry_path(entry, kind + "_checkpoint"),
                entry_path(entry, kind + "_training_audit"), cv_root=path("cv_root"), excluded_folds=[fold],
                metadata_path=path("metadata"), raw_train_path=path("raw_train"),
                train_indices_path=entry_path(entry, kind + "_train_indices"),
                observed_cache_manifest_path=path("observed_cache_manifest"),
                known_metadata_sha256=meta_sha, known_raw_sha256=raw_sha)
            cls = RetrieverPredictor if kind == "retriever" else FormulaPredictor
            model = cls.from_checkpoint(entry_path(entry, kind + "_checkpoint"), provenance=proof,
                                        device="cpu", allow_production=False)
            del model
            expected = next(row[kind + "_checkpoint_sha256"] for row in evaluation["checkpoint_contexts"]
                            if row["query_fold"] == fold)
            if proof["checkpoint_sha256"] != expected:
                raise ValueError("Deployment weights differ from the actual evaluated outer model")
            proofs[kind] = proof
        provenance["folds"].append(proofs)
    database = CandidateDB(path("candidate_db"), verify_hashes=True)
    if database.manifest.get("development_record_limit") is not None or not len(database):
        raise ValueError("Deployment catalogue must be the complete accepted candidate pool")
    structural_files = tuple(name for name in CATALOG_FILES if name != "embeddings.npy")
    if (database.manifest.get("embeddings") is not None
            or set(database.manifest["files"]) != set(structural_files) - {"manifest.json"}
            or file_sha256(path("candidate_db") / "manifest.json") != evaluation["candidate_db_manifest_sha256_at_cv"]
            or file_sha256(path("candidate_db_cv_manifest")) != evaluation["candidate_db_manifest_sha256_at_cv"]):
        raise ValueError("Ensemble structural catalogue must remain identical to the evaluated CV catalogue")
    embedding_root = path("fold_embeddings_root")
    embedding_manifest = _json(embedding_root / "fold_embeddings_manifest.json")
    assets = [embedding_manifest["mechanical_fingerprints"], *embedding_manifest["folds"]]
    for item in assets:
        asset = _safe_path(embedding_root, item["path"])
        if asset.stat().st_size != item["size_bytes"] or file_sha256(asset) != item["sha256"]:
            raise ValueError("Fold deployment index checksum/size mismatch")
    for fold, row in enumerate(provenance["folds"]):
        record = next(item for item in embedding_manifest["folds"] if item["fold"] == fold)
        if record.get("training_audit_sha256") != row["retriever"]["training_audit_sha256"]:
            raise ValueError("Fold index belongs to a different actual training audit")
        provider = FoldCatalogueEmbeddingProvider(database, embedding_root, fold,
            row["retriever"]["checkpoint_sha256"], verify_hashes=False)
        for start in range(0, len(database), 8192):
            vectors = np.asarray(provider.embeddings[start:start + 8192], dtype=np.float32)
            if not np.isfinite(vectors).all() or np.any(np.abs(np.linalg.norm(vectors, axis=1) - 1) > 2e-3):
                raise ValueError("Fold deployment index contains nonnormalized vectors")
    evidence = {name: Path(value) if Path(value).is_absolute() else base / value
                for name, value in specification.get("license_evidence", {}).items()}
    licenses = validate_licenses(database.manifest, evidence)
    index = _json(path("stage2_index") / "manifest.json")
    if file_sha256(path("stage2_index") / "manifest.json") != evaluation["stage2_index_manifest_sha256"]:
        raise ValueError("Stage2 deployment index differs from actual outer OOF")
    _verify_inventory(path("stage2_index"), index["files"])
    stage2 = validate_stage2_config(_json(path("stage2_config")))
    fusion = production_fusion_config(path("cv_selection_report"))
    if specification.get("fusion_config") and _json(path("fusion_config")) != fusion:
        raise ValueError("Deployment fusion differs from the recorded mean-of-five rule")
    requirements = [pin for pin in runtime_requirements(project) if not pin.startswith("torch==")]
    wheels = validate_wheelhouse(path("wheelhouse"), requirements)
    if any(record["name"].lower().startswith(("torch-", "nvidia_", "triton-")) for record in wheels["files"]):
        raise ValueError("GPU ensemble bundle must preserve system CUDA Torch")
    identities = (_load_original_identity_cache(path("original_identity_cache"), path("original_candidates"), meta_sha)
                  if specification.get("original_identity_cache") else None)
    if not OriginalCandidateCatalogue(path("original_candidates"), identity_cache=identities).candidates:
        raise ValueError("Original deployment candidates are empty")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output.name + ".pending-", dir=output.parent))
    try:
        for name in SOURCE_ALLOWLIST: _copy(_safe_path(project, name), staging / name)
        for name in structural_files: _copy(_safe_path(path("candidate_db"), name), staging / "catalog" / name, link=link_assets)
        for name in INDEX_FILES: _copy(_safe_path(path("stage2_index"), name), staging / "stage2_index" / name, link=link_assets)
        for entry in entries:
            for kind in ("retriever", "formula"):
                _copy(entry_path(entry, kind + "_checkpoint"), staging / "models" / f"fold_{entry['fold']}" / (kind + ".pt"), link=link_assets)
        for item in assets: _copy(_safe_path(embedding_root, item["path"]), staging / "fold_embeddings" / item["path"], link=link_assets)
        _copy(embedding_root / "fold_embeddings_manifest.json", staging / "fold_embeddings/fold_embeddings_manifest.json")
        _copy(path("original_candidates"), staging / "original_candidates.parquet", link=link_assets)
        if identities is not None:
            for name in PORTABLE_IDENTITY_FILES: _copy(path("original_identity_cache") / name, staging / "original_identity_cache" / name, link=link_assets)
        for record in licenses["sources"]: _copy(evidence[record["name"]], staging / record["evidence_path"])
        for record in wheels["files"]: _copy(path("wheelhouse") / record["name"], staging / "wheels" / record["name"], link=link_assets)
        for name, value in (("model_provenance.json", provenance), ("evaluation_proof.json", evaluation),
                ("license_provenance.json", licenses), ("wheel_proof.json", wheels), ("fusion_config.json", fusion), ("stage2_config.json", stage2)):
            _write_json(staging / name, value)
        (staging / "offline_requirements.txt").write_text("\n".join(wheels["requirements"]) + "\n")
        config = {"model_scope": "5fold_ensemble", "device": "cuda", "torch_provider": "system_cuda",
            "query_batch_size": int(specification.get("query_batch_size", 32)),
            "candidate_batch_size": int(specification.get("candidate_batch_size", 4096)),
            "formula_batch_size": int(specification.get("formula_batch_size", 16)),
            "formula_workers": int(specification.get("formula_workers", 8)),
            "preparation_workers": int(specification.get("preparation_workers", 0)),
            "max_runtime_seconds": float(specification.get("max_runtime_seconds", 30600))}
        if (not 0 < config["max_runtime_seconds"] < 32400
                or any(config[key] < 1 for key in ("query_batch_size", "candidate_batch_size", "formula_batch_size", "formula_workers"))
                or not 0 <= config["preparation_workers"] <= 12):
            raise ValueError("Invalid GPU ensemble batch/runtime controls")
        _write_json(staging / "config.json", config)
        files = [{"path": item.relative_to(staging).as_posix(), "size_bytes": item.stat().st_size, "sha256": file_sha256(item)}
                 for item in sorted(staging.rglob("*")) if item.is_file()]
        manifest = {"format": BUNDLE_FORMAT, "status": "STAGE3_BUNDLE_PREPARED", "model_scope": "5fold_ensemble",
            "torch_provider": "system_cuda", "cuda_required": True, "python_target": "3.13", "rdkit_runtime": "2026.03.3",
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "redistribution_scope": "private_competition",
            "public_release_allowed": False, "candidate_rows": len(database), "original_identity_cache_included": identities is not None,
            "source_allowlist": list(SOURCE_ALLOWLIST), "catalog_allowlist": list(structural_files),
            "stage2_index_allowlist": list(INDEX_FILES), "files": files, "fold_models": 5,
            "cv_selection_report_sha256": evaluation["cv_selection_report_sha256"], "strict_nested_fusion_completed": False,
            "full_test_offline_inference_executed": False, "kaggle_uploaded": False, "kaggle_submitted": False}
        _write_json(staging / MANIFEST_NAME, manifest)
        verify_bundle(staging)
        if output.exists(): output.rmdir()
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True); raise
    return {"status": manifest["status"], "model_scope": "5fold_ensemble", "output": str(output),
        "files": len(files), "bytes": sum(row["size_bytes"] for row in files),
        "bundle_manifest_sha256": file_sha256(output / MANIFEST_NAME), "full_test_offline_inference_executed": False}


def _bundle_record(manifest_path, search_root):
    manifest_path, search_root = Path(manifest_path), Path(search_root).resolve()
    root = manifest_path.parent.resolve()
    if not manifest_path.resolve().is_relative_to(search_root) or not root.is_relative_to(search_root):
        raise ValueError("Bundle manifest escapes the selected input directory")
    try:
        manifest = json.loads(manifest_path.read_text())
    except (ValueError, OSError):
        return None
    if manifest.get("format") != BUNDLE_FORMAT:
        return None
    seen = set()
    for item in manifest.get("files", []):
        relative = Path(item["path"])
        path = (root / relative).resolve()
        if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(root) or relative.as_posix() in seen:
            raise ValueError("Unsafe or repeated bundle manifest asset")
        seen.add(relative.as_posix())
        # Discovery only checks readiness and identity. All file checksums are
        # verified by bootstrap before installation and again by the worker.
        if not path.is_file() or path.stat().st_size != item["size_bytes"]:
            return None
    required = {"config.json", "offline_requirements.txt", "src/inference/stage3_bundle.py",
                "catalog/manifest.json", "stage2_index/metadata.parquet"}
    if manifest.get("model_scope") == "5fold_ensemble":
        required |= {f"models/fold_{fold}/{kind}.pt" for fold in range(5) for kind in ("retriever", "formula")}
    else:
        required |= {"models/retriever.pt", "models/formula.pt"}
    if not required <= seen:
        return None
    return {"root": root, "identity": file_sha256(manifest_path)}


def _upload_wrapper(wrapper_path, search_root):
    wrapper_path, search_root = Path(wrapper_path), Path(search_root).resolve()
    if not wrapper_path.resolve().is_relative_to(search_root):
        raise ValueError("Upload wrapper escapes the selected input directory")
    try:
        wrapper = json.loads(wrapper_path.read_text())
    except (ValueError, OSError):
        return None
    if wrapper.get("format") != "casmi26-stage3-upload-v1":
        return None
    if not re.fullmatch(r"[0-9a-f]{64}", wrapper.get("bundle_manifest_sha256", "")):
        raise ValueError("Upload wrapper has an invalid bundle identity")
    archive = wrapper.get("archive", "")
    if not archive or Path(archive).name != archive or archive in {".", ".."}:
        raise ValueError("Unsafe upload archive name")
    return {"root": wrapper_path.parent.resolve(), "wrapper": wrapper,
            "identity": wrapper["bundle_manifest_sha256"]}


def _materialize_archive(record, working_root):
    root, wrapper = record["root"], record["wrapper"]
    archive_path = (root / wrapper["archive"]).resolve()
    if not archive_path.is_relative_to(root) or not archive_path.is_file():
        raise ValueError("Runtime archive is absent and no matching expanded bundle is ready")
    if archive_path.stat().st_size != wrapper["size_bytes"] or file_sha256(archive_path) != wrapper["sha256"]:
        raise ValueError("Runtime archive checksum mismatch")
    working = Path(working_root).resolve()
    destination = (working / ("casmi-stage3-runtime-" + wrapper["sha256"][:16])).resolve()
    if not destination.is_relative_to(working):
        raise ValueError("Runtime extraction directory escapes the working directory")
    existing = destination / MANIFEST_NAME
    if existing.is_file() and file_sha256(existing) == record["identity"]:
        ready = _bundle_record(existing, destination)
        if ready is not None:
            return destination
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        entries = archive.infolist()
        if sum(entry.file_size for entry in entries) != wrapper["uncompressed_bytes"]:
            raise ValueError("Runtime archive unpacked size mismatch")
        names = set()
        for entry in entries:
            relative = Path(entry.filename)
            target = (destination / relative).resolve()
            if relative.is_absolute() or ".." in relative.parts or not target.is_relative_to(destination) or relative.as_posix() in names:
                raise ValueError("Unsafe or repeated runtime archive entry")
            names.add(relative.as_posix())
            if ((entry.external_attr >> 16) & 0o170000) == 0o120000:
                raise ValueError("Runtime archive symlinks are forbidden")
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
    if not existing.is_file() or file_sha256(existing) != record["identity"] or _bundle_record(existing, destination) is None:
        raise ValueError("Extracted runtime bundle does not match the upload wrapper")
    return destination


def locate_bundle(input_root="/kaggle/input", configured_root=None, working_root="/kaggle/working"):
    """Resolve direct, flat-ZIP and Kaggle-auto-expanded layouts by identity.

    Kaggle can remove the uploaded ZIP and expose its files in a directory
    named after the archive. Its top-level wrapper and nested bundle manifest
    refer to one runtime, not two. Identical copies are deduplicated by the
    exact manifest SHA; genuinely different runtimes remain ambiguous.
    """
    search = Path(configured_root if configured_root is not None else input_root).resolve()
    if not search.is_dir():
        raise ValueError("Offline dataset directory is unavailable")
    ready = []
    for path in sorted(search.rglob(MANIFEST_NAME)):
        record = _bundle_record(path, search)
        if record is not None:
            ready.append(record)
    wrappers = []
    for path in sorted(search.rglob("stage3_runtime_archive.json")):
        record = _upload_wrapper(path, search)
        if record is not None:
            wrappers.append(record)
    identities = {record["identity"] for record in ready + wrappers}
    if len(identities) != 1:
        raise ValueError("Attach exactly one runtime identity; multiple distinct or no complete bundles were found")
    if ready:
        # Prefer an already complete directory. No ZIP is required after
        # Kaggle's server has expanded it and removed the original archive.
        return min((record["root"] for record in ready), key=lambda path: (len(path.parts), path.as_posix()))
    for record in wrappers:
        if (record["root"] / record["wrapper"]["archive"]).is_file():
            return _materialize_archive(record, working_root)
    raise ValueError("Runtime archive is absent and no matching expanded bundle is ready")


def materialize_bundle(root, working_root="/kaggle/working"):
    """Accept a configured dataset root, including Kaggle's expanded ZIP layout."""
    return locate_bundle(configured_root=root, working_root=working_root)


def verify_bundle(root):
    root = Path(root).resolve()
    manifest = _json(root / MANIFEST_NAME)
    if manifest.get("format") != BUNDLE_FORMAT or manifest.get("python_target") != "3.13":
        raise ValueError("Unsupported Stage3 offline bundle")
    if manifest.get("redistribution_scope") != "private_competition" or manifest.get("public_release_allowed") is not False:
        raise ValueError("Official reference spectra require private competition scope")
    seen = set()
    for entry in manifest.get("files", []):
        name = entry["path"]
        path = _safe_path(root, name)
        if name in seen or not path.is_file() or path.stat().st_size != entry["size_bytes"] or file_sha256(path) != entry["sha256"]:
            raise ValueError("Stage3 bundle checksum, size, or inventory mismatch")
        seen.add(name)
    if manifest.get("model_scope") == "5fold_ensemble":
        return _verify_ensemble_bundle(root, manifest, seen)
    required = set(SOURCE_ALLOWLIST) | {"catalog/" + name for name in CATALOG_FILES} | {
        "stage2_index/" + name for name in INDEX_FILES} | {"models/retriever.pt", "models/formula.pt",
        "proof/retriever_training_audit.json", "proof/formula_training_audit.json", "model_provenance.json",
        "evaluation_proof.json", "license_provenance.json", "wheel_proof.json", "original_candidates.parquet",
        "offline_requirements.txt", "config.json", "fusion_config.json", "stage2_config.json"}
    identity_included = manifest.get("original_identity_cache_included", False)
    if type(identity_included) is not bool:
        raise ValueError("Original identity cache inclusion must be an explicit Boolean")
    if identity_included:
        required |= {"original_identity_cache/" + name for name in PORTABLE_IDENTITY_FILES}
    elif any(name.startswith("original_identity_cache/") for name in seen):
        raise ValueError("Original identity cache inventory differs from its inclusion flag")
    if not required <= seen or not any(name.startswith("wheels/") and name.endswith(".whl") for name in seen):
        raise ValueError("Stage3 bundle is missing mandatory runtime/training/evaluation assets")
    if any(file.is_symlink() for file in root.rglob("*")):
        raise ValueError("Stage3 bundle symlinks are forbidden")
    actual = {file.relative_to(root).as_posix() for file in root.rglob("*") if file.is_file()
              and file.relative_to(root).as_posix() != MANIFEST_NAME}
    if actual != seen:
        raise ValueError("Stage3 bundle contains unlisted payload files")
    validate_stage2_config(_json(root / "stage2_config.json"))
    for name in ("model_provenance.json", "evaluation_proof.json", "license_provenance.json",
                 "proof/retriever_training_audit.json", "proof/formula_training_audit.json"):
        _assert_no_private_fields(_json(root / name))
    if identity_included:
        _load_original_identity_cache(root / "original_identity_cache", root / "original_candidates.parquet",
                                      _json(root / "model_provenance.json")["retriever"]["metadata_sha256"])
        _assert_no_private_fields(_json(root / "original_identity_cache/manifest.json"))
    return {"verified": True, "files": len(seen), "format": BUNDLE_FORMAT,
            "original_identity_cache_included": identity_included,
            "bundle_manifest_sha256": file_sha256(root / MANIFEST_NAME)}


def _verify_ensemble_bundle(root, manifest, seen):
    from src.retrieval.candidate_db import CandidateDB
    from src.retrieval.catalog_embeddings import FoldCatalogueEmbeddingProvider
    structural = tuple(name for name in CATALOG_FILES if name != "embeddings.npy")
    required = set(SOURCE_ALLOWLIST) | {"catalog/" + name for name in structural} | {
        "stage2_index/" + name for name in INDEX_FILES} | {f"models/fold_{fold}/{kind}.pt"
        for fold in range(5) for kind in ("retriever", "formula")} | {
        "model_provenance.json", "evaluation_proof.json", "license_provenance.json", "wheel_proof.json",
        "original_candidates.parquet", "offline_requirements.txt", "config.json", "fusion_config.json",
        "stage2_config.json", "fold_embeddings/fold_embeddings_manifest.json"}
    if manifest.get("original_identity_cache_included"):
        required |= {"original_identity_cache/" + name for name in PORTABLE_IDENTITY_FILES}
    if (manifest.get("torch_provider") != "system_cuda" or manifest.get("cuda_required") is not True
            or not required <= seen or not any(name.startswith("wheels/") for name in seen)
            or any(Path(name).name.lower().startswith(("torch-", "triton-", "nvidia_")) for name in seen)):
        raise ValueError("Five-fold GPU bundle has missing assets or attempts to replace system CUDA Torch")
    if any(item.is_symlink() for item in root.rglob("*")):
        raise ValueError("GPU ensemble bundle symlinks are forbidden")
    actual = {item.relative_to(root).as_posix() for item in root.rglob("*") if item.is_file()
              and item.relative_to(root).as_posix() != MANIFEST_NAME}
    if actual != seen:
        raise ValueError("GPU ensemble bundle contains unlisted assets")
    provenance, evaluation = _json(root / "model_provenance.json"), _json(root / "evaluation_proof.json")
    if provenance.get("model_scope") != "5fold_ensemble" or evaluation.get("model_scope") != "5fold_ensemble":
        raise ValueError("GPU deployment must retain its actual five-fold model scope")
    folds = provenance.get("folds", [])
    if len(folds) != 5 or [row.get("fold") for row in folds] != list(range(5)):
        raise ValueError("GPU deployment lacks exactly five actual outer models")
    database = CandidateDB(root / "catalog", verify_hashes=False)
    if file_sha256(root / "catalog/manifest.json") != evaluation["candidate_db_manifest_sha256_at_cv"]:
        raise ValueError("GPU catalogue differs from its actual outer evaluation")
    embedding = _json(root / "fold_embeddings/fold_embeddings_manifest.json")
    for row in folds:
        fold = row["fold"]
        for kind in ("retriever", "formula"):
            proof = row[kind]
            if (proof.get("excluded_training_folds") != [fold] or proof.get("purpose") == "production_all_clean"
                    or any(proof.get(key) != evaluation[key] for key in ("metadata_sha256", "raw_train_sha256"))
                    or proof.get("checkpoint_sha256") != file_sha256(root / f"models/fold_{fold}/{kind}.pt")):
                raise ValueError("GPU deployment outer checkpoint/data binding mismatch")
        record = next(item for item in embedding["folds"] if item["fold"] == fold)
        if record["training_audit_sha256"] != row["retriever"]["training_audit_sha256"]:
            raise ValueError("GPU fold index audit binding mismatch")
        FoldCatalogueEmbeddingProvider(database, root / "fold_embeddings", fold,
            row["retriever"]["checkpoint_sha256"], verify_hashes=False)
    for item in [embedding["mechanical_fingerprints"], *embedding["folds"]]:
        if "fold_embeddings/" + Path(item["path"]).as_posix() not in seen:
            raise ValueError("GPU fold index references an uninventoried asset")
    for name in ("model_provenance.json", "evaluation_proof.json", "license_provenance.json"):
        _assert_no_private_fields(_json(root / name))
    if manifest.get("original_identity_cache_included"):
        _load_original_identity_cache(root / "original_identity_cache", root / "original_candidates.parquet",
                                      evaluation["metadata_sha256"])
    validate_stage2_config(_json(root / "stage2_config.json"))
    return {"verified": True, "files": len(seen), "format": BUNDLE_FORMAT, "model_scope": "5fold_ensemble",
        "original_identity_cache_included": bool(manifest.get("original_identity_cache_included")),
        "bundle_manifest_sha256": file_sha256(root / MANIFEST_NAME)}


class CachedRetrieverPredictor:
    """Use mass-indexed mmap embeddings without a catalogue-sized Python dict."""
    def __init__(self, predictor, database):
        self.base, self.database, self.provenance = predictor, database, predictor.provenance
        embedding = database.manifest.get("embeddings") or {}
        if (database.embeddings is None
                or embedding.get("checkpoint_sha256") != self.provenance.get("checkpoint_sha256")):
            raise ValueError("Molecular embedding cache is not bound to the production tower")

    def _cached_row(self, candidate):
        for index in self.database.search_mass(candidate.exact_mass, ppm=.001):
            index = int(index)
            key = self.database.keys[index]
            key = key.decode("ascii") if isinstance(key, bytes) else str(key)
            # A literal alias can share a metric key without guaranteeing the
            # same graph feature tensor. Such aliases use the molecular tower.
            if key == candidate.key and self.database.smiles(index) == candidate.smiles:
                return index
        return None

    def score(self, observed, candidates):
        import numpy as np
        import torch
        import torch.nn.functional as functional
        from src.models.jestr_mist_retriever import molecular_graph_batch
        from src.pipeline.stage3_evaluation import collate_observed
        if not candidates:
            return np.empty((0, 2), dtype=np.float32)
        chunks = []
        with torch.inference_mode():
            output = self.base.spectrum(**collate_observed(observed, device=self.base.device))
            z = output["embedding"].float()
            predicted = output["fingerprint_logits"].float().sigmoid()
            for start in range(0, len(candidates), self.base.batch_size):
                batch = candidates[start:start + self.base.batch_size]
                vectors = torch.empty((len(batch), 256), device=self.base.device)
                targets = torch.empty((len(batch), 4263), device=self.base.device)
                missing = []
                for ordinal, candidate in enumerate(batch):
                    index = self._cached_row(candidate)
                    if index is None:
                        missing.append(ordinal)
                        continue
                    vector = np.array(self.database.embeddings[index], dtype=np.float32, copy=True)
                    bits = np.unpackbits(np.array(self.database.fingerprints[index], copy=True),
                                         bitorder="little", count=4263).astype(np.float32)
                    vectors[ordinal] = torch.as_tensor(vector, device=self.base.device)
                    targets[ordinal] = torch.as_tensor(bits, device=self.base.device)
                if missing:
                    graph = molecular_graph_batch([batch[index].smiles for index in missing], device=self.base.device)
                    vectors[missing] = self.base.molecular(**graph).float()
                    targets[missing] = graph["fingerprints"].float()
                # FP16 storage introduces small norm error; renormalize before
                # the exact cosine range checks shared with CV inference.
                vectors = functional.normalize(vectors.float(), dim=-1)
                cosine = (z @ vectors.T)[0].clamp(-1, 1)
                overlap = (predicted * targets).sum(-1)
                similarity = overlap / (predicted.sum(-1) + targets.sum(-1) - overlap).clamp_min(1e-12)
                scores = torch.stack((cosine, similarity), dim=-1).cpu().numpy()
                if not np.isfinite(scores).all():
                    raise ValueError("Nonfinite cached molecular retrieval score")
                chunks.append(scores)
        return np.concatenate(chunks)


def run_bundle_inference(root, test_path, output_path, *, device="cpu", expected_molecules=None):
    """Load audited production assets and infer current test IDs with ten checks."""
    if _json(Path(root) / MANIFEST_NAME).get("model_scope") == "5fold_ensemble":
        return _run_ensemble_bundle_inference(root, test_path, output_path, expected_molecules=expected_molecules)
    started = time.monotonic()
    root = Path(root)
    verification = verify_bundle(root)
    from src.pipeline.stage3_evaluation import OriginalCandidateCatalogue, RetrieverPredictor, run_offline_inference
    from src.pipeline.stage3_formula import FormulaPredictor
    from src.pipeline.stage2 import collect_molecule_features, rank_feature_candidates
    from src.retrieval.candidate_db import CandidateDB
    from src.retrieval.spectral_library import SpectrumLibrary
    configuration, bindings = _json(root / "config.json"), _json(root / "model_provenance.json")
    database = CandidateDB(root / "catalog", verify_hashes=False)
    base = RetrieverPredictor.from_checkpoint(root / "models/retriever.pt", provenance=bindings["retriever"],
        device=device, batch_size=configuration["candidate_batch_size"], allow_production=True)
    retriever = CachedRetrieverPredictor(base, database)
    formula = FormulaPredictor.from_checkpoint(root / "models/formula.pt", device=device,
                                                provenance=bindings["formula"], allow_production=True)
    original_identity = (_load_original_identity_cache(root / "original_identity_cache", root / "original_candidates.parquet",
        bindings["retriever"]["metadata_sha256"]) if verification.get("original_identity_cache_included") else None)
    originals = OriginalCandidateCatalogue(root / "original_candidates.parquet", identity_cache=original_identity)
    library = SpectrumLibrary(root / "stage2_index")
    references = library.metadata["row_id"].to_numpy()
    if len(references) == 0:
        raise ValueError("Production Stage2 reference index is empty")
    known_keys = set(library.metadata["tautomer_inchikey14"].drop_nulls().unique().to_list())
    stage2_config = _json(root / "stage2_config.json")
    stage2_config = stage2_config.get("pipeline_config", stage2_config)
    stage2_config = {**stage2_config, "top_k": 2**31 - 1, "variant": "entropy_multi_analog"}
    def stage2(observed):
        features = collect_molecule_features(observed, library, references, candidate_keys=known_keys,
                                            config=stage2_config, enable_analog=True)
        return rank_feature_candidates(features, config=stage2_config, variant="entropy_multi_analog")
    cold_start_seconds = time.monotonic() - started
    remaining_seconds = configuration["max_runtime_seconds"] - cold_start_seconds
    if remaining_seconds <= 0:
        raise TimeoutError("Stage3 bundle verification and cold startup exceeded the inference runtime budget")
    result = run_offline_inference(test_path, output_path, originals, retriever,
        weights=_json(root / "fusion_config.json")["weights"], expanded_database=database,
        stage2_predictor=stage2, formula_predictor=formula,
        max_runtime_seconds=remaining_seconds, expected_molecules=expected_molecules)
    result["inference_loop_elapsed_seconds"] = result["elapsed_seconds"]
    result["inference_runtime_budget_seconds"] = remaining_seconds
    result["cold_start_seconds"] = cold_start_seconds
    result["elapsed_seconds"] = time.monotonic() - started
    result["runtime_budget_seconds"] = configuration["max_runtime_seconds"]
    result["elapsed_scope"] = "bundle verification, model/catalogue loading, test inference and validation"
    if result["elapsed_seconds"] >= configuration["max_runtime_seconds"]:
        raise TimeoutError("Stage3 cold startup, inference and validation exceeded runtime budget")
    if original_identity is not None:
        result["original_identity_cache"] = original_identity.report()
    result.update(bundle_verification=verification, molecular_embeddings_precomputed=True,
                  production_cv_blacklist_loaded=False, kaggle_submitted=False)
    _write_json(Path(output_path).with_name("stage3_offline_inference_report.json"), result)
    return result


def _run_ensemble_bundle_inference(root, test_path, output_path, *, expected_molecules=None):
    from src.pipeline.stage3_evaluation import RetrieverPredictor
    from src.pipeline.stage3_formula import FormulaPredictor
    from src.retrieval.candidate_db import CandidateDB
    from src.retrieval.catalog_embeddings import FoldCatalogueEmbeddingProvider
    from src.inference.stage3_ensemble import EnsembleRetriever, EnsembleFormula, run_ensemble_offline_inference
    started, root = time.monotonic(), Path(root)
    verification = verify_bundle(root)
    configuration, bindings = _json(root / "config.json"), _json(root / "model_provenance.json")
    execution = _gpu_execution_settings(configuration)
    database = CandidateDB(root / "catalog", verify_hashes=False)
    retrievers, formulas, providers = [], [], []
    for row in bindings["folds"]:
        fold = row["fold"]
        retrievers.append(RetrieverPredictor.from_checkpoint(root / f"models/fold_{fold}/retriever.pt",
            provenance=row["retriever"], device="cuda", allow_production=False))
        formulas.append(FormulaPredictor.from_checkpoint(root / f"models/fold_{fold}/formula.pt",
            provenance=row["formula"], device="cuda", allow_production=False))
        providers.append(FoldCatalogueEmbeddingProvider(database, root / "fold_embeddings", fold,
            row["retriever"]["checkpoint_sha256"], verify_hashes=False))
    retriever = EnsembleRetriever(retrievers, providers, query_batch_size=execution["query_batch_size"],
                                  candidate_batch_size=execution["candidate_batch_size"])
    slots = _available_cpu_slots()
    prep_workers = configuration.get("preparation_workers", 0) or min(12, max(2, slots - 1))
    prep_workers = min(prep_workers, slots)
    formula_workers = min(configuration["formula_workers"], max(1, slots - prep_workers))
    formula = EnsembleFormula(formulas, batch_size=execution["formula_batch_size"], workers=formula_workers)
    startup = time.monotonic() - started
    remaining = configuration["max_runtime_seconds"] - startup
    if remaining <= 0: raise TimeoutError("Five-fold GPU cold startup exceeded runtime budget")
    result = run_ensemble_offline_inference(test_path, output_path, None, retriever, formula,
        weights=_json(root / "fusion_config.json")["weights"], expanded_database=database, stage2_predictor=None,
        query_batch_size=execution["query_batch_size"], max_runtime_seconds=remaining,
        expected_molecules=expected_molecules, preparation_root=root, preparation_workers=prep_workers,
        preparation_output_directory=Path(output_path).parent / "stage3_cpu_preparation")
    result.update(inference_loop_elapsed_seconds=result["elapsed_seconds"], cold_start_seconds=startup,
        elapsed_seconds=time.monotonic() - started, runtime_budget_seconds=configuration["max_runtime_seconds"],
        bundle_verification=verification, model_scope="5fold_ensemble", molecular_embeddings_precomputed=True,
        production_cv_blacklist_loaded=False, kaggle_submitted=False)
    if result["elapsed_seconds"] >= configuration["max_runtime_seconds"]:
        raise TimeoutError("Five-fold GPU cold startup and inference exceeded runtime budget")
    result.update(cpu_preparation_workers=prep_workers, formula_preparation_workers=formula_workers,
                  observed_only_cpu_workers=True, neural_weights_loaded_in_cpu_workers=False)
    result.update(gpu_execution_settings=execution, retrieval_batch_runtime=retriever.runtime,
        formula_batch_runtime=formula.runtime, query_group_batch_size=execution["query_batch_size"],
        effective_retrieval_query_batch_limit=retriever.query_batch_size,
        effective_candidate_batch_limit=retriever.candidate_batch_size,
        effective_formula_batch_limit=formula.batch_size)
    _write_json(Path(output_path).with_name("stage3_offline_inference_report.json"), result)
    return result


def _available_cpu_slots():
    limits = [os.cpu_count() or 1]
    if hasattr(os, "sched_getaffinity"): limits.append(len(os.sched_getaffinity(0)))
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max": limits.append(max(1, math.ceil(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return max(1, min(limits))


def _gpu_execution_settings(configuration):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Five-fold deployment requires an actual available CUDA device")
    total = int(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory)
    gib = total / 2**30
    caps = ({"query_batch_size": 8, "candidate_batch_size": 512, "formula_batch_size": 8} if gib < 24 else
            {"query_batch_size": 16, "candidate_batch_size": 2048, "formula_batch_size": 8} if gib < 48 else
            {"query_batch_size": 32, "candidate_batch_size": 4096, "formula_batch_size": 16})
    result = {"device_total_memory_bytes": total, "gpu_name": torch.cuda.get_device_name(),
              "device_index": torch.cuda.current_device(), "batch_source": {}}
    for key, cap in caps.items():
        variable = "CASMI_STAGE3_" + key.upper()
        if variable in os.environ:
            value = int(os.environ[variable]); source = "explicit_environment_or_cli"
        else:
            value = min(int(configuration.get(key, cap)), cap); source = "configuration_clamped_to_device_memory"
        if value < 1: raise ValueError("GPU inference batch sizes must be positive")
        result[key] = value; result["batch_source"][key] = source
    return result


def check_dependency_environment(root, dependency_root):
    """Check fresh-process distribution pins and critical native import origins."""
    dependency_root = Path(dependency_root).resolve()
    if sys.version_info[:2] != (3, 13):
        raise RuntimeError("Stage3 Kaggle runtime rehearsal requires Python3.13")
    pins = {}
    for line in (Path(root) / "offline_requirements.txt").read_text().splitlines():
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([^\s]+)", line)
        if not match:
            raise ValueError("Offline runtime needs flat exact distribution pins")
        pins[re.sub(r"[-_.]+", "-", match[1]).lower()] = match[2]
    installed = {re.sub(r"[-_.]+", "-", dist.metadata["Name"]).lower(): dist.version
                 for dist in importlib.metadata.distributions(path=[str(dependency_root)])}
    if any(installed.get(name) != version for name, version in pins.items()):
        raise RuntimeError("Installed local wheels differ from bundle pins")
    origins = {}
    for name in ("numpy", "polars", "pyarrow", "rdkit", "numba", "llvmlite", "PIL", "torch"):
        module = importlib.import_module(name)
        if not Path(module.__file__).resolve().is_relative_to(dependency_root):
            raise RuntimeError("Scientific module imported outside isolated local wheels")
        origins[name] = True
    import torch
    if torch.version.cuda is not None:
        raise RuntimeError("Kaggle CPU inference must use the bundled CPU Torch runtime")
    return {"fresh_python_process": True, "python_target_executed": "3.13", "cpu_only_torch": True,
            "module_origins_within_dependency_root": origins, "pinned_distributions": pins}


def select_gpu_dependency_wheels(root):
    """Standard-library-only bootstrap plan: missing packages and exact RDKit.

    Torch and its CUDA dependencies are never installation candidates. Available
    system scientific modules stay in place; missing Polars also needs its
    matching runtime wheel. The fresh inference worker checks actual imports.
    """
    import importlib.util
    root = Path(root)
    proof = _json(root / "wheel_proof.json")
    modules = {"numpy": "numpy", "polars": "polars", "pyarrow": "pyarrow", "rdkit": "rdkit",
               "pillow": "PIL", "numba": "numba", "llvmlite": "llvmlite"}
    wanted = set()
    for package, module in modules.items():
        try: available = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError): available = False
        if not available: wanted.add(package)
    try:
        rdkit_version = importlib.metadata.version("rdkit")
    except importlib.metadata.PackageNotFoundError:
        rdkit_version = ""
    if not re.fullmatch(r"2026\.0?3\.0?3", rdkit_version): wanted.add("rdkit")
    if "polars" in wanted: wanted.add("polars-runtime-32")
    requirements = {line.split("==", 1)[0]: line for line in proof["requirements"]}
    files = {}
    for record in proof["files"]:
        name = re.sub(r"[-_.]+", "-", record["name"].split("-", 1)[0]).lower()
        if name == "torch" or name.startswith(("nvidia-", "cuda-")) or name == "triton":
            raise ValueError("GPU dependency bundle cannot install or replace CUDA Torch")
        path = _safe_path(root / "wheels", record["name"])
        if not path.is_file() or file_sha256(path) != record["sha256"]:
            raise ValueError("Offline GPU dependency wheel checksum mismatch")
        files[name] = str(path)
    if wanted - set(files):
        raise ValueError("Missing offline wheel for an unavailable GPU runtime dependency")
    return {"wheel_paths": [files[name] for name in sorted(wanted)],
        "requirements": [requirements[name] for name in sorted(wanted)],
        "torch_installation_allowed": False, "torch_provider": "system_cuda"}


def _system_cuda_snapshot(dependency_root):
    import importlib.util
    dependency_root = Path(dependency_root).resolve()
    original_spec = importlib.util.find_spec("torch")
    if original_spec is None or not original_spec.origin:
        raise RuntimeError("A system CUDA Torch runtime must be installed before GPU bundle execution")
    original_torch = Path(original_spec.origin).resolve()
    override = dependency_root / "torch/__init__.py"
    if override.exists() and override.resolve() != original_torch:
        raise RuntimeError("Offline overrides must not shadow the system CUDA Torch runtime")
    # Appending exposes genuinely missing scientific wheels to Torch, while
    # keeping existing system packages ahead of overrides during this snapshot.
    if str(dependency_root) not in sys.path: sys.path.append(str(dependency_root))
    import torch
    if torch.version.cuda is None or not torch.cuda.is_available():
        raise RuntimeError("The selected runtime has no working system CUDA Torch")
    origins = {}
    for name in ("numpy", "polars", "pyarrow", "rdkit", "numba", "llvmlite", "PIL", "torch"):
        spec = importlib.util.find_spec(name)
        origins[name] = str(Path(spec.origin).resolve()) if spec is not None and spec.origin else None
    return {"torch_file": str(Path(torch.__file__).resolve()), "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda, "origins": origins}


def check_gpu_dependency_environment(root, dependency_root, baseline):
    """Verify selective overrides while retaining the interpreter's CUDA Torch."""
    if sys.version_info[:2] != (3, 13):
        raise RuntimeError("Stage3 GPU rehearsal requires Python3.13")
    import torch
    from rdkit import rdBase
    if (str(Path(torch.__file__).resolve()) != baseline["torch_file"]
            or torch.__version__ != baseline["torch_version"] or torch.version.cuda is None
            or not torch.cuda.is_available()):
        raise RuntimeError("System CUDA Torch was replaced or CUDA is unavailable")
    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError("GPU inference requires exact official RDKit 2026.03.3")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    dependency_root = Path(dependency_root).resolve()
    verified, within, providers, versions = {}, {}, {}, {}
    for name in ("numpy", "polars", "pyarrow", "rdkit", "numba", "llvmlite", "PIL", "torch"):
        module = importlib.import_module(name)
        actual = Path(module.__file__).resolve()
        within[name] = actual.is_relative_to(dependency_root)
        system = str(actual) == baseline["origins"].get(name)
        if not system and not within[name]:
            raise RuntimeError("GPU dependency originated outside its system or verified override path")
        verified[name] = True
        providers[name] = "system" if system else "offline_override"
        versions[name] = str(getattr(module, "__version__", "native"))
    # This is a real native CUDA operation, after any OS guard was installed.
    probe = torch.ones((8, 8), device="cuda")
    if not torch.all(probe @ probe == 8):
        raise RuntimeError("Native CUDA execution probe failed")
    torch.cuda.synchronize()
    return {"fresh_python_process": True, "python_target_executed": "3.13", "cpu_only_torch": False,
        "cuda_available": True, "torch_provider": "system_cuda", "system_cuda_torch_preserved": True,
        "inference_device": "cuda", "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(), "native_cuda_probe_passed": True,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "tf32_matmul_allowed": torch.backends.cuda.matmul.allow_tf32,
        "module_origins_verified": verified, "module_origins_within_dependency_root": within,
        "dependency_provider_by_module": providers, "module_versions": versions}


def prepare_archive(root, destination, *, repo_root=None):
    """Prepare a flat ZIP64 attachment, with no publication or competition call."""
    root, destination = Path(root).resolve(), Path(destination).resolve()
    if repo_root is not None and destination.is_relative_to(Path(repo_root).resolve()):
        raise ValueError("Large release archives must stay outside Git")
    verify_bundle(root)
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Archive output must be new or empty")
    destination.mkdir(parents=True, exist_ok=True)
    manifest = _json(root / MANIFEST_NAME)
    archive_path = destination / "casmi26-stage3-runtime.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for entry in manifest["files"]:
            archive.write(_safe_path(root, entry["path"]), entry["path"])
        archive.write(root / MANIFEST_NAME, MANIFEST_NAME)
    wrapper = {"format": "casmi26-stage3-upload-v1", "archive": archive_path.name,
        "sha256": file_sha256(archive_path), "size_bytes": archive_path.stat().st_size,
        "bundle_manifest_sha256": file_sha256(root / MANIFEST_NAME),
        "uncompressed_bytes": sum(entry["size_bytes"] for entry in manifest["files"]) + (root / MANIFEST_NAME).stat().st_size,
        "redistribution_scope": "private_competition", "kaggle_uploaded": False, "kaggle_submitted": False}
    _write_json(destination / "stage3_runtime_archive.json", wrapper)
    return wrapper


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Verify and execute a prepared Stage3 offline bundle")
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--dependency-root", type=Path, required=True)
    parser.add_argument("--test-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, default=Path("/kaggle/working/submission.csv"))
    parser.add_argument("--expected-molecules", type=int)
    parser.add_argument("--query-batch-size", type=int)
    parser.add_argument("--candidate-batch-size", type=int)
    parser.add_argument("--formula-batch-size", type=int)
    args = parser.parse_args(argv)
    for key in ("query_batch_size", "candidate_batch_size", "formula_batch_size"):
        value = getattr(args, key)
        if value is not None:
            if value < 1: parser.error("GPU batch overrides must be positive")
            os.environ["CASMI_STAGE3_" + key.upper()] = str(value)
    ensemble = _json(args.bundle_root / MANIFEST_NAME).get("model_scope") == "5fold_ensemble"
    baseline = _system_cuda_snapshot(args.dependency_root) if ensemble else None
    sys.path[:0] = [str(args.dependency_root.resolve()), str(args.bundle_root.resolve())]
    sys.dont_write_bytecode = True
    os.environ["NUMBA_CACHE_DIR"] = str(args.output_path.parent / "stage3_numba_cache")
    verification = verify_bundle(args.bundle_root)
    environment = (check_gpu_dependency_environment(args.bundle_root, args.dependency_root, baseline) if ensemble
                   else check_dependency_environment(args.bundle_root, args.dependency_root))
    # Block Python-level network creation for this fresh inference worker. This
    # is measured separately from external/container-level network isolation.
    def no_network(event, arguments):
        if event in {"socket.connect", "socket.connect_ex", "socket.getaddrinfo", "socket.bind"}:
            raise RuntimeError("Network use is disabled in the Stage3 offline worker")
    sys.addaudithook(no_network)
    result = run_bundle_inference(args.bundle_root, args.test_path, args.output_path,
                                  expected_molecules=args.expected_molecules)
    result.update(execution_environment=environment, bundle_verification=verification,
                  python_socket_network_blocked=True, network_isolation_verified=False)
    _write_json(args.output_path.with_name("stage3_offline_inference_report.json"), result)
    print(json.dumps({"status": result["status"], "test_molecules": result["test_molecules"],
                      "ten_assertions_passed": result["submission_validation"]["all_passed"],
                      "kaggle_submitted": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
