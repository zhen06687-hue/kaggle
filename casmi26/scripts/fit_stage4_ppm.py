#!/usr/bin/env python3
"""Fit audited public-training NP precursor errors, never hidden/test labels.

Original fold train/query indices and the existing source-bound identity cache
are read-only. Only verified identities are reused: masses are checked against
the original literal neutral SMILES, not the cached canonical tautomer's mass.
All raw identities and selected row IDs stay in the private output subtree.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import polars as pl
import pyarrow.parquet as pq
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

from src.chemistry.official_identity import assert_rdkit_version
from src.data.stage3_identity_cache import load_identity_cache
from src.reranker.metfrag_shield import AsymmetricPPMModel

FORMAT = "casmi26-stage4-train-only-ppm-fit-v1"
TARGET_SOURCE = "enveda-np-examples"
TIMSTOF = re.compile(r"tims[\s_-]*tof", re.I)
TOKEN = re.compile(r"[A-Z]{14}")
REQUIRED = {"row_id", "normalized_smiles", "tautomer_inchikey14", "inchikey14", "exact_neutral_mass",
    "ingest_lib", "instrument_type", "adduct", "precursor_mz", "is_clean", "canonicalization_valid", "spectrum_fingerprint"}


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""): result.update(block)
    return result.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _entity(path):
    s = Path(path).stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _require(condition, message):
    if not condition: raise ValueError(message)


def _directory(path):
    path = Path(path)
    _require(not path.is_symlink(), "Calibration output directories must not be symlinks")
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.chmod(0o700)
    return path


def _json(path, value):
    path = Path(path); _directory(path.parent)
    _require(not path.is_symlink(), "Calibration output cannot replace a symlink")
    fd, pending = tempfile.mkstemp(prefix="." + path.name + "-", suffix=".pending", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False); stream.write("\n")
        os.replace(pending, path)
    finally: Path(pending).unlink(missing_ok=True)


def _row_manifest(path, rows):
    path = Path(path); _directory(path.parent)
    _require(not path.is_symlink(), "Private row manifest cannot replace a symlink")
    frame = pl.DataFrame({"row_id": sorted(rows)}, schema={"row_id": pl.Int64})
    temporary = path.with_name("." + path.name + ".pending")
    frame.write_parquet(temporary, compression="zstd")
    temporary.chmod(0o600); temporary.replace(path)
    return sha(path)


def _indices(path, *, query=False):
    frame = pl.read_parquet(path)
    _require("row_id" in frame.columns and frame.schema["row_id"].is_integer()
        and frame["row_id"].null_count() == 0 and frame["row_id"].n_unique() == frame.height
        and (not frame.height or frame["row_id"].min() >= 0), "Original fold indices need unique nonnegative integer row IDs")
    if query:
        _require("molecule_id" in frame.columns and frame["molecule_id"].null_count() == 0
            and all(isinstance(v, str) and bool(v.strip()) for v in frame["molecule_id"]),
            "Original query indices need their nonempty molecular group IDs")
    return frame


class _Aliases:
    """Union official and historical identity aliases; never invent a fold."""
    def __init__(self): self.parent = {}
    def find(self, value):
        self.parent.setdefault(value, value)
        root = value
        while self.parent[root] != root: root = self.parent[root]
        while self.parent[value] != value:
            following = self.parent[value]; self.parent[value] = root; value = following
        return root
    def join(self, left, right): self.parent[self.find(right)] = self.find(left)


def _literal_mass(smiles):
    with rdBase.BlockLogs(): molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or not molecule.GetNumAtoms() or Chem.GetFormalCharge(molecule) != 0:
        raise ValueError("Invalid literal neutral calibration molecule")
    value = float(rdMolDescriptors.CalcExactMolWt(molecule))
    _require(math.isfinite(value) and value > 0, "Invalid literal neutral calibration mass")
    return value


def _public_model_summary(model, relative, model_sha):
    return {"status": "FITTED", "path": relative, "sha256": model_sha, "purpose": model.purpose,
        "excluded_folds": list(model.excluded_folds), "training_manifest_sha256": model.training_manifest_sha256,
        "molecules": model.molecules, "accepted_spectra": model.diagnostics["accepted_spectra"],
        "location_ppm": model.location_ppm, "sigma_left_ppm": model.sigma_left_ppm,
        "sigma_right_ppm": model.sigma_right_ppm, "empirical_mean_ppm": model.empirical_mean_ppm,
        "by_polarity": model.by_polarity, "rejected": model.diagnostics["rejected"]}


def fit_stage4_ppm(raw_train, metadata, cv_root, identity_cache, output, *, min_molecules=8):
    """Fit five actual train-only contexts and a distinct production auxiliary.

    No raw spectra arrays or ground_truth.parquet are read. The raw training
    file is SHA-bound, and only its Parquet row count is inspected. The exact
    original training-index SHA remains the CV calibration's consumer binding.
    """
    _require(type(min_molecules) is int and min_molecules >= 8, "At least eight distinct NP calibration molecules are required")
    assert_rdkit_version()
    raw_train, metadata, cv_root, identity_cache, output = map(Path, (raw_train, metadata, cv_root, identity_cache, output))
    inputs = [raw_train, metadata, identity_cache / "manifest.json", identity_cache / "identities.parquet"]
    inputs += [cv_root / f"fold_{f}" / name for f in range(5) for name in ("train_indices.parquet", "query_indices.parquet")]
    input_entities = {str(p.resolve()): _entity(p) for p in inputs}
    _require(all(p.is_file() and not p.is_symlink() for p in inputs), "Actual immutable training/index/cache files are required")
    input_hashes = {str(p.resolve()): sha(p) for p in inputs}
    _require(all(_entity(p) == input_entities[str(p.resolve())] for p in inputs), "An input changed during initial calibration hashing")
    metadata_sha, raw_sha = input_hashes[str(metadata.resolve())], input_hashes[str(raw_train.resolve())]
    cache = load_identity_cache(identity_cache, metadata)
    schema = pl.read_parquet_schema(metadata)
    _require(REQUIRED <= set(schema), "Calibration metadata lacks required actual source/clean/mass/identity fields")
    columns = sorted(REQUIRED | ({"ionization_mode"} & set(schema)))
    frame = pl.read_parquet(metadata, columns=columns)
    _require(frame.schema["row_id"].is_integer() and not frame["row_id"].null_count()
        and frame["row_id"].n_unique() == frame.height and (not frame.height or frame["row_id"].min() >= 0),
        "Metadata row IDs are not unique nonnegative integers")
    raw_count = pq.ParquetFile(raw_train).metadata.num_rows
    _require(not frame.height or frame["row_id"].max() < raw_count, "Metadata row IDs exceed the actual public training file")
    rows, aliases = {}, _Aliases()
    for row in frame.iter_rows(named=True):
        record = cache.get(row["normalized_smiles"])
        official = record.get("official_key") if record and record.get("status") == "ok" else None
        row["official_key"] = official
        if official:
            _require(isinstance(official, str) and TOKEN.fullmatch(official), "Verified cache has an invalid official key")
            for name in ("tautomer_inchikey14", "inchikey14"):
                value = row.get(name)
                if isinstance(value, str) and TOKEN.fullmatch(value): aliases.join(official, value)
        rows[row["row_id"]] = row
    # Build actual global molecular membership from observed query manifests,
    # not their scoring truth tables. All public NP/tims identities are selected
    # by the original CV generator; unassigned identities are never relabelled.
    query_frames, train_frames, membership, query_components = {}, {}, {}, {}
    for f in range(5):
        folder = cv_root / f"fold_{f}"
        query_frames[f], train_frames[f] = _indices(folder / "query_indices.parquet", query=True), _indices(folder / "train_indices.parquet")
        components, group_identity = set(), {}
        for query in query_frames[f].iter_rows(named=True):
            row = rows.get(query["row_id"])
            _require(row is not None and row.get("official_key") and row.get("is_clean") is True,
                "Query membership cannot be resolved from actual clean public metadata/cache")
            component = aliases.find(row["official_key"])
            old = group_identity.setdefault(query["molecule_id"], component)
            _require(old == component, "A query molecular group has conflicting official/legacy identities")
            if component in membership:
                _require(membership[component] == f, "Official/legacy query aliases occur in different reporting folds")
            membership[component] = f; components.add(component)
        query_components[f] = components
    # Only this small target acquisition gets literal RDKit mass checks. Cached
    # Canonicalize mass is deliberately never substituted for the input string.
    candidates, selection_counts, literal = [], Counter(), {}
    for row in rows.values():
        if row.get("ingest_lib") != TARGET_SOURCE: continue
        selection_counts["public_np_spectra"] += 1
        if row.get("is_clean") is not True or row.get("canonicalization_valid") is not True:
            selection_counts["not_clean_or_canonical"] += 1; continue
        if not TIMSTOF.search(str(row.get("instrument_type", ""))):
            selection_counts["not_timstof"] += 1; continue
        if not row.get("official_key"):
            selection_counts["missing_verified_official_identity"] += 1; continue
        try:
            text = row["normalized_smiles"]
            if text not in literal: literal[text] = _literal_mass(text)
            mass = float(row["exact_neutral_mass"])
            _require(math.isfinite(mass) and mass > 0 and math.isclose(mass, literal[text], rel_tol=0., abs_tol=1e-5),
                "Metadata neutral mass differs from its literal calibration structure")
        except (ValueError, TypeError, RuntimeError):
            selection_counts["invalid_literal_or_metadata_mass"] += 1; continue
        candidates.append({**row, "exact_neutral_mass": literal[text],
            "tautomer_inchikey14": row["official_key"], "fold": membership.get(aliases.find(row["official_key"]))})
    _directory(output); private = _directory(output / "private")
    script_sha = sha(__file__)
    import src.reranker.metfrag_shield as implementation
    binding = {"format": FORMAT, "raw_train_sha256": raw_sha, "metadata_sha256": metadata_sha,
        "identity_cache_manifest_sha256": input_hashes[str((identity_cache / "manifest.json").resolve())],
        "identities_sha256": cache.manifest["identities_sha256"], "identity_method": cache.manifest["identity_method"],
        "official_identity_source_sha256": cache.manifest["official_identity_source_sha256"],
        "cache_implementation_sha256": cache.manifest["cache_implementation_sha256"],
        "fit_script_sha256": script_sha, "calibrator_source_sha256": sha(implementation.__file__),
        "train_indices_sha256_by_fold": {str(f): input_hashes[str((cv_root / f"fold_{f}/train_indices.parquet").resolve())] for f in range(5)},
        "query_indices_sha256_by_fold": {str(f): input_hashes[str((cv_root / f"fold_{f}/query_indices.parquet").resolve())] for f in range(5)},
        "min_molecules": min_molecules}
    run_sha = digest(binding)
    receipt = output / "fit_input_binding.json"
    if receipt.exists(): _require(json.loads(receipt.read_text()) == binding, "Existing calibration output belongs to different inputs/source")
    else: _json(receipt, binding)
    contexts = []
    for f in range(5):
        train_ids, query_ids = set(train_frames[f]["row_id"]), set(query_frames[f]["row_id"])
        _require(not train_ids & query_ids, "Original calibration train/query row overlap")
        train_rows = [rows.get(i) for i in train_ids]
        _require(all(r is not None and r.get("is_clean") is True and r.get("official_key") for r in train_rows),
            "Original training indices contain missing/unclean/unverified metadata")
        held = {key for key in aliases.parent if aliases.find(key) in query_components[f]}
        allowed = {row["official_key"] for row in train_rows}
        _require(not allowed & held and all(aliases.find(k) not in query_components[f] for k in allowed),
            "Original training indices contain a held-out official/legacy identity alias")
        query_fps = {rows[i].get("spectrum_fingerprint") for i in query_ids}
        _require(None not in query_fps and "" not in query_fps, "Original query spectra lack exact-spectrum fingerprints")
        _require(not {r.get("spectrum_fingerprint") for r in train_rows} & query_fps,
            "Original training indices contain an exact held-out spectrum alias")
        selected = [r for r in candidates if r["row_id"] in train_ids and r["fold"] is not None and r["fold"] != f]
        selected_sha = _row_manifest(private / f"fold_{f}_selected_rows.parquet", [r["row_id"] for r in selected])
        contexts.append((f"fold_{f}", selected, allowed, held, [f], binding["train_indices_sha256_by_fold"][str(f)], "cv",
            {"reporting_fold": f, "original_training_spectra": len(train_ids), "allowed_training_molecules": len(allowed),
             "held_out_alias_tokens": len(held), "selected_row_manifest_sha256": selected_sha,
             "selected_spectra": len(selected), "selected_distinct_molecules": len({r["official_key"] for r in selected}),
             "training_np_spectra_without_query_fold_skipped": sum(r["row_id"] in train_ids and r["fold"] is None for r in candidates),
             "original_train_query_row_overlap": 0, "official_or_legacy_identity_overlap": 0, "exact_spectrum_overlap": 0,
             "selection_policy": "other_fold_query_molecules_only_and_exact_original_training_row_intersection"}))
    production_sha = _row_manifest(private / "production_training_indices.parquet", [r["row_id"] for r in candidates])
    contexts.append(("production", [{**r, "fold": None} for r in candidates], {r["official_key"] for r in candidates}, set(), [],
        production_sha, "production_all_clean", {"selected_row_manifest_sha256": production_sha,
        "selected_spectra": len(candidates), "selected_distinct_molecules": len({r["official_key"] for r in candidates}),
        "selection_policy": "all_public_clean_canonical_enveda_np_examples_timstof_only",
        "validation_or_test_context": False, "production_auxiliary_only_not_cv_model": True}))
    results = {}
    for name, selected, allowed, held, excluded, manifest_sha, purpose, audit in contexts:
        try:
            model = AsymmetricPPMModel.fit(selected, allowed_training_keys=allowed, held_out_keys=held,
                excluded_folds=excluded, training_manifest_sha256=manifest_sha, purpose=purpose, min_molecules=min_molecules)
        except ValueError as error:
            results[name] = {"status": "UNAVAILABLE", "error": str(error), "purpose": purpose,
                "selected_spectra": len(selected), "selected_distinct_molecules": len({r["official_key"] for r in selected})}
            continue
        audit = {**audit, "fit_input_binding_sha256": run_sha, "source_bindings": binding,
            "ground_truth_tables_read": False, "raw_spectra_arrays_read": False,
            "metadata_precursor_error_ppm_used": False, "neutral_mass_source": "original literal neutral normalized_smiles verified against metadata",
            "canonical_cache_mass_used": False, "held_out_or_test_truth_used_to_fit": False,
            "model_top_level_schema_unchanged": True, "private_keys_or_smiles_in_report": False}
        model = replace(model, diagnostics={**model.diagnostics, "fit_audit": audit})
        path = output / name / "ppm_model.json"
        _json(path, model.report())
        AsymmetricPPMModel.from_report(json.loads(path.read_text()), expected_training_manifest_sha256=manifest_sha,
            required_excluded_folds=excluded)
        results[name] = _public_model_summary(model, f"{name}/ppm_model.json", sha(path))
    complete = len(results) == 6 and all(row["status"] == "FITTED" for row in results.values())
    summary = {"format": FORMAT, "status": "STAGE4_TRAIN_ONLY_PPM_FITS_COMPLETED" if complete else "STAGE4_PPM_FIT_INCOMPLETE",
        "full_five_fold_and_production_fit_completed": complete, "fit_input_binding_sha256": run_sha,
        "source_bindings": binding, "selection_counts": dict(selection_counts),
        "eligible_public_np_timstof_spectra": len(candidates), "query_molecule_components": len(membership),
        "models": results, "actual_distinct_molecule_minimum": min_molecules,
        "private_manifest_directory": "private", "raw_identities_and_row_ids_are_private": True,
        "hidden_test_read": False, "ground_truth_tables_read": False, "gpu_used": False,
        "quality_score_improvement_claimed": False, "global_production_calibration_used_in_cv": False}
    _require(all(_entity(p) == input_entities[str(p.resolve())] for p in inputs), "Calibration inputs changed during fitting")
    _json(output / "ppm_fit_summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw-train", "metadata", "cv-root", "identity-cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--min-molecules", type=int, default=8)
    args = parser.parse_args(argv)
    os.umask(0o077)
    result = fit_stage4_ppm(**vars(args))
    print(json.dumps({"status": result["status"], "full_five_fold_and_production_fit_completed": result["full_five_fold_and_production_fit_completed"],
        "models": {name: {k: row[k] for k in ("status", "molecules", "location_ppm") if k in row} for name, row in result["models"].items()},
        "gpu_used": False}, sort_keys=True), flush=True)
    return 0 if result["full_five_fold_and_production_fit_completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
