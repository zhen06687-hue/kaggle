"""Fold-specific Stage 3 retrieval, inference and strictly nested OOF fusion.

Database candidates are checked on their final serialized metric-v14 identity.
Independent Stage 2 rule-generated products remain predictions: the Class 3
truth blacklist must never become an oracle for removing de novo predictions.
No query structure, formula or annotated neutral mass enters a predictor.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
from types import MappingProxyType
from typing import Callable, Mapping, Sequence

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from src.chemistry.mass_triangulation import triangulate_mass
from src.chemistry.official_identity import assert_rdkit_version, canonicalize_smiles_to_ik14
from src.data.stage3_identity_cache import load_identity_cache
from src.data.stage3_portable_identity_cache import PortableIdentityCache
from src.data.spectra import clean_spectrum
from src.pipeline.stage2 import OBSERVED_COLUMNS, observed_spectra
from src.pipeline.stage3 import FORBIDDEN_QUERY_FIELDS, evaluate_rankings, metadata_features
from src.utils.artifacts import sha256_file

FEATURE_NAMES = ("stage2", "cosine", "fingerprint", "formula", "np_prior")


def load_query_groups(raw_train, query_indices):
    """Stream only observed raw fields; keep truth in a separate caller object."""
    query = pl.read_parquet(query_indices) if isinstance(query_indices, (str, Path)) else query_indices
    if not {"row_id", "molecule_id"} <= set(query.columns):
        raise ValueError("Query manifest requires row_id and molecule_id")
    if (not query.schema["row_id"].is_integer() or query["row_id"].null_count()
            or query["row_id"].n_unique() != query.height or query["molecule_id"].null_count()
            or (query.height and query["row_id"].min() < 0)):
        raise ValueError("Invalid or duplicate query row IDs")
    by_row = dict(zip(query["row_id"].to_list(), query["molecule_id"].to_list()))
    selected = pa.array(sorted(by_row), type=pa.int64())
    columns = [name for name in OBSERVED_COLUMNS if name in pq.read_schema(raw_train).names]
    if FORBIDDEN_QUERY_FIELDS.intersection(columns):
        raise AssertionError("Query projection includes labels")
    if not {"precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "adduct"} <= set(columns):
        raise ValueError("Raw query file lacks required observed fields")
    offset, found, groups = 0, set(), defaultdict(list)
    for batch in pq.ParquetFile(raw_train).iter_batches(columns=columns, batch_size=8192):
        ids = pa.array(np.arange(offset, offset + len(batch), dtype=np.int64))
        mask = pc.is_in(ids, value_set=selected)
        rows = batch.filter(mask).to_pylist()
        kept = pc.filter(ids, mask).to_pylist()
        for row_id, row in zip(kept, rows):
            row.pop("molecule_id", None)
            groups[by_row[row_id]].append(row)
            found.add(row_id)
        offset += len(batch)
    if found != set(by_row):
        raise ValueError("Query row IDs missing from raw file")
    if any(not 1 <= len(rows) <= 16 for rows in groups.values()):
        raise ValueError("Each query molecule requires 1..16 spectra")
    return dict(groups)


def query_np_flags(metadata_path, query_indices):
    """Scoring-only NP annotations from the held-out acquisition source."""
    query = pl.read_parquet(query_indices) if isinstance(query_indices, (str, Path)) else query_indices
    source = pl.read_parquet(metadata_path, columns=["row_id", "ingest_lib"])
    selected = query.join(source, on="row_id", how="left", validate="1:1")
    if selected["ingest_lib"].null_count():
        raise ValueError("Query source annotation missing")
    return {key[0]: any(lib == "enveda-np-examples" for lib in frame["ingest_lib"])
            for key, frame in selected.partition_by("molecule_id", as_dict=True).items()}


@dataclass(frozen=True)
class Candidate:
    smiles: str
    key: str
    exact_mass: float
    formula: str
    np_likeness: float = 0.
    source_flags: int = 0
    origin: str = "original_database"


class VerifiedEvaluationIdentityCache:
    """Read-only, exact-input official identities verified against source metadata.

    Only official keys are reused. Canonicalization can change formula/mass for
    isotope-bearing tautomers, so candidate attributes still come from the
    original serialized molecule. Unknown strings retain literal metric logic.
    """
    def __init__(self, identity_cache_dir, metadata_path):
        directory = Path(identity_cache_dir)
        manifest_path = directory / "manifest.json"
        manifest_sha = sha256_file(manifest_path)
        cache = load_identity_cache(directory, metadata_path)
        if sha256_file(manifest_path) != manifest_sha:
            raise ValueError("Mechanical identity cache manifest changed while loading")
        self._keys = MappingProxyType({smiles: row["official_key"]
                                      for smiles, row in cache.items() if row["status"] == "ok"})
        self._manifest = MappingProxyType(dict(cache.manifest))
        self._manifest_sha256 = manifest_sha
        self._hits = self._misses = 0

    def official_key(self, smiles):
        # As at the literal boundary, the version check also applies to hits.
        assert_rdkit_version()
        if isinstance(smiles, str) and smiles in self._keys:
            self._hits += 1
            return self._keys[smiles]
        self._misses += 1
        return canonicalize_smiles_to_ik14(smiles)

    def report(self):
        return {"identity_cache_manifest_sha256": self._manifest_sha256,
                "metadata_sha256": self._manifest["metadata_sha256"],
                "identities_sha256": self._manifest["identities_sha256"],
                "identity_method": self._manifest["identity_method"],
                "rdkit_version": self._manifest["rdkit_version"],
                "official_identity_source_sha256": self._manifest["official_identity_source_sha256"],
                "cache_implementation_sha256": self._manifest["cache_implementation_sha256"],
                "rows": self._manifest["rows"], "usable_keys": len(self._keys),
                "hits": self._hits, "misses": self._misses,
                "reused_attributes": ["official_key"], "exact_serialized_input_lookup": True,
                "original_formula_and_mass_preserved": True,
                "learned_features_cached": False, "fold_roles_used": False}


def _verified_identity_cache(identity_cache):
    if identity_cache is not None and not isinstance(identity_cache, (VerifiedEvaluationIdentityCache, PortableIdentityCache)):
        raise TypeError("Expected a verified evaluation identity cache loaded from directory and metadata")
    return identity_cache


def _official_key(smiles, identity_cache=None):
    cache = _verified_identity_cache(identity_cache)
    return canonicalize_smiles_to_ik14(smiles) if cache is None else cache.official_key(smiles)


def candidate_from_smiles(smiles, *, mass=None, np_likeness=0., source_flags=0, origin="original_database",
                          identity_cache=None):
    key = _official_key(smiles, identity_cache)
    molecule = Chem.MolFromSmiles(smiles) if key else None
    if molecule is None:
        raise ValueError("Invalid serialized candidate structure")
    exact = float(rdMolDescriptors.CalcExactMolWt(molecule)) if mass is None else float(mass)
    if not math.isfinite(exact) or exact <= 0:
        raise ValueError("Invalid candidate exact mass")
    np_score = float(np_likeness)
    if not math.isfinite(np_score):
        raise ValueError("Invalid candidate NP-likeness")
    return Candidate(smiles, key, exact, rdMolDescriptors.CalcMolFormula(molecule),
                     np_score, int(source_flags), origin)


class OriginalCandidateCatalogue:
    """The actual fold candidate_structures table, never an expanded-DB intersection.

    Original serialized structures and masses are retained. A graph adapter that
    cannot encode an original candidate must fail explicitly; no silent coverage
    loss can then be mistaken for a model-vs-library comparison.
    """
    def __init__(self, path, *, identity_cache=None):
        identity_cache = _verified_identity_cache(identity_cache)
        self.path = Path(path)
        rows = pl.read_parquet(path).to_dicts()
        candidates, seen = [], set()
        for row in rows:
            smiles = row.get("normalized_smiles") or row.get("canonical_smiles")
            candidate = candidate_from_smiles(smiles, mass=row.get("exact_neutral_mass"),
                                              identity_cache=identity_cache)
            if candidate.key not in seen:
                candidates.append(candidate)
                seen.add(candidate.key)
        candidates.sort(key=lambda c: (c.exact_mass, c.key, c.smiles))
        self.candidates = candidates
        self.masses = np.asarray([c.exact_mass for c in candidates], dtype=np.float64)
        self.keys = seen
        self.sha256 = sha256_file(path)

    def search_mass(self, mass, ppm=15.):
        delta = mass * ppm * 1e-6
        start = np.searchsorted(self.masses, mass - delta, side="left")
        stop = np.searchsorted(self.masses, mass + delta, side="right")
        return self.candidates[start:stop]


class FoldCandidatePolicy:
    """Class-3 database mask in both legacy and exact serialized namespaces."""
    def __init__(self, fold_directory, *, metadata_path=None, extra_forbidden_keys=(),
                 original_key_intersection=None, identity_cache=None):
        self.identity_cache = _verified_identity_cache(identity_cache)
        self.fold = Path(fold_directory)
        path = self.fold / "forbidden_candidate_keys.parquet"
        forbidden = set(pl.read_parquet(path)["tautomer_inchikey14"].to_list())
        truth = pl.read_parquet(self.fold / "ground_truth.parquet")
        class3 = truth.filter(pl.col("novelty_class") == 3)
        smiles = class3["normalized_smiles"].to_list()
        # Include literal aliases of every source string in a held-out historical
        # grouping key, as well as its ground-truth representative.
        if metadata_path is not None:
            aliases = pl.read_parquet(metadata_path, columns=["tautomer_inchikey14", "normalized_smiles"])
            smiles.extend(aliases.filter(pl.col("tautomer_inchikey14").is_in(list(forbidden)))["normalized_smiles"].unique().to_list())
        official = {_official_key(s, self.identity_cache) for s in smiles}
        if None in official or "" in official:
            raise ValueError("Invalid official Class-3 identity")
        self.forbidden = forbidden | official | set(extra_forbidden_keys)
        self.original_key_intersection = None if original_key_intersection is None else set(original_key_intersection)
        self.audit = {"forbidden_artifact_sha256": sha256_file(path),
                      "forbidden_legacy_keys": len(forbidden), "forbidden_effective_keys": len(self.forbidden),
                      "database_class3_leakage_count": 0,
                      "generated_prediction_policy": "Independent products from allowed Stage2 parents are not screened against truth blacklist."}

    def permits(self, candidate, *, original=False):
        # Decode the final string even when a supplied/stored key claims otherwise.
        exact = _official_key(candidate.smiles, self.identity_cache)
        if not exact or exact != candidate.key:
            raise ValueError("Candidate key does not match final serialized official identity")
        if exact in self.forbidden:
            return False
        if original and self.original_key_intersection is not None and exact not in self.original_key_intersection:
            return False
        return True


def database_candidates(observed, originals, policy, *, expanded_database=None, ppm=15., max_hypotheses=3,
                        identity_cache=None):
    identity_cache = _verified_identity_cache(identity_cache)
    spectra = observed_spectra(observed)
    masses = triangulate_mass(spectra, ppm_tolerance=ppm)["mass_hypotheses"][:max_hypotheses]
    found = {}
    for hypothesis in masses:
        mass = hypothesis["neutral_mass"]
        for candidate in originals.search_mass(mass, ppm):
            if policy is None or policy.permits(candidate, original=True):
                found.setdefault(candidate.key, candidate)
        if expanded_database is not None:
            for index in expanded_database.search_mass(mass, ppm):
                index = int(index)
                candidate = candidate_from_smiles(expanded_database.smiles(index),
                    mass=expanded_database.masses[index], np_likeness=expanded_database.np_likeness[index],
                    source_flags=expanded_database.source_flags[index], origin="expanded_database",
                    identity_cache=identity_cache)
                # Check stored identifiers as an additional corruption boundary.
                stored = expanded_database.keys[index]
                stored = stored.decode("ascii") if isinstance(stored, bytes) else str(stored)
                if candidate.key != stored:
                    raise ValueError("Expanded DB key does not match its serialized candidate")
                if policy is None or policy.permits(candidate):
                    found.setdefault(candidate.key, candidate)
    return list(found.values()), masses


def collate_observed(spectra, *, device="cpu", top_peaks=256):
    """Single query molecule to the same feature contract used by training."""
    import torch
    rows = observed_spectra(spectra)
    if not 1 <= len(rows) <= 16:
        raise ValueError("Expected 1..16 observed spectra")
    clean = [clean_spectrum(row.get("ms2_mzs"), row.get("ms2_normalized_intensities"),
                            row.get("precursor_mz"), top_k=top_peaks) for row in rows]
    p, s = max(1, max(len(row.mzs) for row in clean)), len(rows)
    arrays = {"mz": np.zeros((1, s, p), dtype=np.float32), "intensity": np.zeros((1, s, p), dtype=np.float32),
              "peak_mask": np.zeros((1, s, p), dtype=bool), "precursor_mz": np.zeros((1, s), dtype=np.float32),
              "metadata": np.zeros((1, s, 8), dtype=np.float32), "spectrum_mask": np.ones((1, s), dtype=bool)}
    for j, (row, peaks) in enumerate(zip(rows, clean)):
        n = len(peaks.mzs)
        arrays["mz"][0, j, :n], arrays["intensity"][0, j, :n] = peaks.mzs, peaks.intensities
        arrays["peak_mask"][0, j, :n] = True
        arrays["precursor_mz"][0, j] = row["precursor_mz"]
        arrays["metadata"][0, j] = metadata_features(row)
    return {name: torch.as_tensor(value, device=device) for name, value in arrays.items()}


def _indices(path):
    frame = pl.read_parquet(path, columns=["row_id"])
    if not frame.schema["row_id"].is_integer() or frame["row_id"].null_count():
        raise ValueError("Invalid training row IDs")
    values = frame["row_id"].to_list()
    if len(set(values)) != len(values):
        raise ValueError("Duplicate training row IDs")
    return set(values)


def validate_checkpoint_provenance(checkpoint, audit_path, *, cv_root, excluded_folds, metadata_path,
                                   raw_train_path, train_indices_path=None,
                                   observed_cache_manifest_path=None, known_metadata_sha256=None,
                                   known_raw_sha256=None):
    """Bind a checkpoint to actual audited rows, including nested exclusions.

    A nested checkpoint's training rows must be the intersection of the supplied
    Stage1 train manifests. A plain inner-fold checkpoint cannot serve as a
    nested checkpoint because it contains reporting-fold supervision.
    """
    checkpoint, audit_path, metadata_path = Path(checkpoint), Path(audit_path), Path(metadata_path)
    raw_train_path = Path(raw_train_path)
    metadata_sha = known_metadata_sha256 or sha256_file(metadata_path)
    raw_sha = known_raw_sha256 or sha256_file(raw_train_path)
    if train_indices_path is not None:
        train_indices_path = Path(train_indices_path)
    excluded = sorted(set(map(int, excluded_folds)))
    if not excluded or any(fold not in range(5) for fold in excluded):
        raise ValueError("Explicit held-out fold exclusions are required")
    audit = json.loads(Path(audit_path).read_text())
    expected = None
    for fold in excluded:
        rows = _indices(Path(cv_root) / f"fold_{fold}" / "train_indices.parquet")
        expected = rows if expected is None else expected & rows
    if train_indices_path is None:
        if len(excluded) != 1:
            raise ValueError("Nested checkpoints require their actual training-row manifest")
        train_indices_path = Path(cv_root) / f"fold_{excluded[0]}" / "train_indices.parquet"
    actual = _indices(train_indices_path)
    if actual != expected:
        raise ValueError("Checkpoint training rows violate required fold exclusions")
    if audit.get("train_indices_sha256") != sha256_file(train_indices_path):
        raise ValueError("Training audit is not bound to actual training indices")
    if audit.get("metadata_sha256") != metadata_sha:
        raise ValueError("Training audit metadata provenance mismatch")
    if any(audit.get(key) != 0 for key in ("official_identity_overlap", "legacy_identity_overlap", "exact_spectrum_overlap")):
        raise ValueError("Checkpoint requires a complete zero-leakage training audit")
    if audit.get("train_spectra") != len(actual):
        raise ValueError("Training audit row count mismatch")
    # The binding lives inside the checkpoint, so an unrelated audit cannot be
    # paired with same-shaped weights from another fold.
    import torch
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    bound = checkpoint_data.get("training_provenance", {})
    if bound.get("purpose") == "production_all_clean" or bound.get("training_scope") == "all_clean_release":
        raise ValueError("Production all-clean checkpoints are prohibited in OOF evaluation")
    if (bound.get("training_audit_sha256") != sha256_file(audit_path)
            or bound.get("train_indices_sha256") != sha256_file(train_indices_path)
            or bound.get("metadata_sha256") != metadata_sha
            or sorted(bound.get("excluded_training_folds", [])) != excluded):
        raise ValueError("Checkpoint is not bound to the requested audited training fold")
    if bound.get("raw_train_sha256") != raw_sha:
        raise ValueError("Checkpoint raw spectrum provenance mismatch")
    cache_sha = bound.get("observed_cache_manifest_sha256")
    if (not isinstance(cache_sha, str) or len(cache_sha) != 64
            or any(char not in "0123456789abcdef" for char in cache_sha)):
        raise ValueError("Checkpoint lacks an observed cache manifest binding")
    if observed_cache_manifest_path is not None:
        cache_path = Path(observed_cache_manifest_path)
        if sha256_file(cache_path) != cache_sha:
            raise ValueError("Checkpoint observed cache manifest provenance mismatch")
        if json.loads(cache_path.read_text()).get("raw_sha256") != raw_sha:
            raise ValueError("Observed cache raw spectrum provenance mismatch")
    return {"checkpoint_sha256": sha256_file(checkpoint), "training_audit_sha256": sha256_file(audit_path),
            "train_indices_sha256": sha256_file(train_indices_path), "excluded_training_folds": excluded,
            "metadata_sha256": metadata_sha, "raw_train_sha256": raw_sha,
            "observed_cache_manifest_sha256": cache_sha, "training_rows": len(actual)}


def validate_release_checkpoint_provenance(checkpoint, audit_path, *, metadata_path, raw_train_path,
        train_indices_path, cv_selection_report_path, observed_cache_manifest_path=None):
    """Verify all-clean production supervision separately from OOF validation."""
    import torch
    from src.pipeline.stage3 import validate_cv_selection_report
    paths = [checkpoint, audit_path, metadata_path, raw_train_path, train_indices_path]
    checkpoint, audit_path, metadata_path, raw_train_path, train_indices_path = map(Path, paths)
    metadata_sha, raw_sha = sha256_file(metadata_path), sha256_file(raw_train_path)
    selected = validate_cv_selection_report(cv_selection_report_path, metadata_sha256=metadata_sha, raw_train_sha256=raw_sha)
    metadata = pl.read_parquet(metadata_path, columns=["row_id", "is_clean"])
    expected = set(metadata.filter(pl.col("is_clean").fill_null(False))["row_id"].to_list())
    actual = _indices(train_indices_path)
    if not actual or actual != expected:
        raise ValueError("Release training rows must equal every actual clean training row")
    audit = json.loads(audit_path.read_text())
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    binding = data.get("training_provenance", {})
    required = {"purpose": "production_all_clean", "training_scope": "all_clean_release",
                "excluded_training_folds": [], "training_audit_sha256": sha256_file(audit_path),
                "train_indices_sha256": sha256_file(train_indices_path), "metadata_sha256": metadata_sha,
                "raw_train_sha256": raw_sha, "cv_selection_report_sha256": selected["cv_selection_report_sha256"]}
    if any(binding.get(key) != value for key, value in required.items()):
        raise ValueError("Release checkpoint production/data/CV binding mismatch")
    if (audit.get("purpose") != "production_all_clean" or audit.get("training_scope") != "all_clean_release"
            or audit.get("excluded_training_folds") != [] or audit.get("train_spectra") != len(actual)
            or audit.get("metadata_sha256") != metadata_sha
            or audit.get("train_indices_sha256") != required["train_indices_sha256"]
            or audit.get("cv_selection_report_sha256") != selected["cv_selection_report_sha256"]):
        raise ValueError("Release checkpoint requires a matching actual all-clean training audit")
    cache_sha = binding.get("observed_cache_manifest_sha256")
    if not isinstance(cache_sha, str) or len(cache_sha) != 64 or any(c not in "0123456789abcdef" for c in cache_sha):
        raise ValueError("Release checkpoint lacks a valid observed cache binding")
    if observed_cache_manifest_path is not None:
        cache_path = Path(observed_cache_manifest_path)
        if sha256_file(cache_path) != cache_sha or json.loads(cache_path.read_text()).get("raw_sha256") != raw_sha:
            raise ValueError("Release observed cache binding mismatch")
    return {**required, "checkpoint_sha256": sha256_file(checkpoint), "observed_cache_manifest_sha256": cache_sha,
            "training_rows": len(actual)}


class RetrieverPredictor:
    def __init__(self, spectrum, molecular, *, device="cpu", provenance=None, batch_size=128):
        self.spectrum, self.molecular = spectrum.eval(), molecular.eval()
        self.device, self.provenance, self.batch_size = device, provenance or {}, int(batch_size)
        if self.batch_size < 1:
            raise ValueError("Candidate encoding batch size must be positive")

    @classmethod
    def from_checkpoint(cls, path, *, provenance, device="cpu", batch_size=128, allow_production=False):
        import torch
        from src.models.jestr_mist_retriever import (HierarchicalSpectrumEncoder, MolecularGraphEncoder,
                                                     GRAPH_FEATURE_SCHEMA_VERSION)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        bound = checkpoint.get("training_provenance", {})
        if bound.get("purpose") == "production_all_clean":
            if not allow_production or provenance.get("training_scope") != "all_clean_release":
                raise ValueError("Production all-clean checkpoint requires explicit verified release loading")
        elif allow_production:
            raise ValueError("A fold checkpoint cannot replace an all-clean release model")
        if config.get("smoke_seconds") is not None or set(checkpoint.get("completed_phases", [])) != {"pretrain", "domain_finetune"}:
            raise ValueError("A smoke or incomplete checkpoint cannot be reported as a trained fold")
        if checkpoint.get("graph_feature_schema") != GRAPH_FEATURE_SCHEMA_VERSION:
            raise ValueError("Checkpoint molecular graph feature schema differs from this runtime")
        if provenance.get("checkpoint_sha256") != sha256_file(path):
            raise ValueError("Checkpoint bytes differ from verified training provenance")
        if any(provenance.get(key) != value for key, value in bound.items()):
            raise ValueError("Checkpoint training binding differs from verified inference proof")
        spectrum = HierarchicalSpectrumEncoder(d_model=config.get("d_model", 512),
                                               num_layers=config.get("spectrum_layers", 6))
        molecular = MolecularGraphEncoder()
        spectrum.load_state_dict(checkpoint["spectrum"], strict=True)
        molecular.load_state_dict(checkpoint["molecular"], strict=True)
        return cls(spectrum.to(device), molecular.to(device), device=device,
                   provenance=provenance, batch_size=batch_size)

    def score(self, observed, candidates):
        import torch
        from src.models.jestr_mist_retriever import molecular_graph_batch
        if not candidates:
            return np.empty((0, 2), dtype=np.float32)
        scores = []
        with torch.inference_mode():
            spectral = self.spectrum(**collate_observed(observed, device=self.device))
            z = spectral["embedding"].float()
            fp = spectral["fingerprint_logits"].float().sigmoid()
            for start in range(0, len(candidates), self.batch_size):
                batch = candidates[start:start + self.batch_size]
                graph = molecular_graph_batch([row.smiles for row in batch], device=self.device)
                molecular = self.molecular(**graph).float()
                cosine = (z @ molecular.T)[0]
                target = graph["fingerprints"].float()
                overlap = (fp * target).sum(-1)
                tanimoto = overlap / (fp.sum(-1) + target.sum(-1) - overlap).clamp_min(1e-12)
                block = torch.stack((cosine, tanimoto), -1).cpu().numpy()
                if not np.isfinite(block).all():
                    raise ValueError("Nonfinite Stage3 candidate score")
                scores.append(block)
        return np.concatenate(scores, axis=0)


def collect_query_features(observed, originals, policy, retriever, *, expanded_database=None,
                           stage2_predictor=None, formula_predictor=None, ppm=15., identity_cache=None):
    """Generate label-free candidate features under one fold-trained model."""
    spectra = observed_spectra(observed)
    candidates, mass_hypotheses = database_candidates(spectra, originals, policy,
                                                      expanded_database=expanded_database, ppm=ppm,
                                                      identity_cache=identity_cache)
    by_key = {candidate.key: candidate for candidate in candidates}
    database_keys = set(by_key)
    stage2_scores, stage2_ranks, generated_keys = {}, {}, set()
    if stage2_predictor is not None:
        for row in stage2_predictor(spectra):
            smiles = row.get("smiles") or row.get("normalized_smiles")
            origin = row.get("candidate_origin", "stage2_database")
            generated = origin == "generated_from_allowed_reference_parent"
            independent_prediction = generated or origin == "constant_last_resort_fallback"
            candidate = candidate_from_smiles(smiles, origin=origin, identity_cache=identity_cache)
            if not independent_prediction:
                if candidate.key not in originals.keys or (policy is not None and not policy.permits(candidate, original=True)):
                    continue
                database_keys.add(candidate.key)
            if generated:
                generated_keys.add(candidate.key)
            by_key.setdefault(candidate.key, candidate)
            score = float(row.get("fused_score", 0.))
            if not math.isfinite(score):
                raise ValueError("Nonfinite Stage2 score")
            stage2_scores[candidate.key] = max(stage2_scores.get(candidate.key, 0.), score)
            if candidate.key not in stage2_ranks:
                stage2_ranks[candidate.key] = len(stage2_ranks) + 1
    candidates = sorted(by_key.values(), key=lambda c: (c.key, c.smiles))
    neural = np.asarray(retriever.score(spectra, candidates), dtype=np.float64)
    if neural.shape != (len(candidates), 2) or not np.isfinite(neural).all():
        raise ValueError("Retriever must return candidate-aligned cosine/fingerprint scores")
    formula_result = {"status": "excluded_ablation", "probabilities": {}}
    if formula_predictor is not None:
        formula_result = formula_predictor.predict(spectra)
        if not isinstance(formula_result, Mapping) or "probabilities" not in formula_result:
            raise ValueError("Formula predictor returned invalid results")
    probabilities = formula_result["probabilities"]
    probability_by_counts = {}
    if formula_predictor is not None:
        from src.models.formula_net import formula_counts
        probability_by_counts = {formula_counts(formula): float(value) for formula, value in probabilities.items()}
    rows = []
    for candidate, (cosine, fingerprint) in zip(candidates, neural):
        formula_probability = 0.
        if formula_predictor is not None:
            try:
                formula_probability = probability_by_counts.get(formula_counts(candidate.formula), 0.)
            except ValueError:
                # The original candidate control can contain elements outside
                # the declared ten-element formula model; these get no formula
                # evidence without silently changing the control's coverage.
                formula_probability = 0.
        if not 0 <= formula_probability <= 1 or not -1.00001 <= cosine <= 1.00001 or not 0 <= fingerprint <= 1.00001:
            raise ValueError("Candidate feature outside supported range")
        # Reciprocal original rank retains Stage2 tie/fallback ordering even
        # when its numeric score is zero and expanded DB rows have no evidence.
        features = {"stage2": 1. / stage2_ranks[candidate.key] if candidate.key in stage2_ranks else 0.,
                    "cosine": (float(cosine) + 1.) / 2., "fingerprint": float(fingerprint),
                    "formula": formula_probability,
                    "np_prior": 1. / (1. + math.exp(-max(-20., min(20., candidate.np_likeness))))}
        rows.append({"smiles": candidate.smiles, "key": candidate.key, "formula": candidate.formula,
                     "features": features, "stage2_rank": stage2_ranks.get(candidate.key),
                     "stage2_raw_score": stage2_scores.get(candidate.key),
                     "origin": candidate.origin,
                     "database_candidate": candidate.key in database_keys,
                     "independently_generated": candidate.key in generated_keys})
    return {"candidates": rows, "mass_hypotheses": mass_hypotheses,
            "formula_status": formula_result.get("status"),
            "formula_diagnostics": formula_result.get("diagnostics", {}),
            "formula_probabilities": probabilities,
            "active_features": [name for name in FEATURE_NAMES if name != "formula" or formula_predictor is not None],
            "checkpoint_provenance": retriever.provenance,
            "formula_checkpoint_provenance": dict(formula_predictor.provenance) if formula_predictor is not None else None,
            "contrast": "expanded" if expanded_database is not None else "original",
            "policy_audit": policy.audit if policy is not None else {"production": True}}


def rank_feature_rows(feature_record, weights, *, top_k=25):
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if set(weights) - set(feature_record["active_features"]):
        raise ValueError("Fusion weights include an unavailable feature/ablation")
    values = [float(value) for value in weights.values()]
    if not values or not all(math.isfinite(value) and value >= 0 for value in values) or sum(values) <= 0:
        raise ValueError("Fusion weights must be nonnegative and have positive sum")
    candidates = feature_record["candidates"]
    if {name for name, value in weights.items() if float(value) > 0} == {"stage2"}:
        # A baseline cannot gain hits by padding its original short ranking with
        # unrelated zero-evidence database candidates from an expanded library.
        candidates = [row for row in candidates if row["features"].get("stage2", 0.) > 0]
    if {name for name, value in weights.items() if float(value) > 0} == {"formula"}:
        candidates = [row for row in candidates if row["features"].get("formula", 0.) > 0]
    ranked = sorted(candidates, key=lambda row: (
        -sum(float(weights.get(name, 0.)) * float(value) for name, value in row["features"].items()), row["key"], row["smiles"]))
    return [row["smiles"] for row in ranked[:top_k]]


def _rr(row, weights):
    key = canonicalize_smiles_to_ik14(row["truth_smiles"])
    if not key:
        raise ValueError("Invalid tuning ground-truth structure")
    ranked = rank_feature_rows(row["features"], weights)
    rank = next((i for i, smiles in enumerate(ranked, 1) if canonicalize_smiles_to_ik14(smiles) == key), None)
    return 1 / rank if rank else 0.


def tune_nested_fusion(records, reporting_fold, *, trials=128, seed=42):
    """Tune only nested inner predictions whose models excluded the outer fold."""
    if not records or trials < 1:
        raise ValueError("Nested fusion requires held-out inner records and positive trials")
    active = None
    keys = set()
    for row in records:
        query_fold = int(row["fold"])
        if query_fold == reporting_fold:
            raise ValueError("Reporting fold labels cannot enter fusion tuning")
        excluded = set(row["features"]["checkpoint_provenance"].get("excluded_training_folds", []))
        if not {reporting_fold, query_fold} <= excluded:
            raise ValueError("Nested tuning checkpoint includes outer/inner held-out supervision")
        if "formula" in row["features"]["active_features"]:
            formula_provenance = row["features"].get("formula_checkpoint_provenance") or {}
            if not {reporting_fold, query_fold} <= set(formula_provenance.get("excluded_training_folds", [])):
                raise ValueError("Nested formula checkpoint includes outer/inner held-out supervision")
        marker = (query_fold, row["molecule_id"])
        if marker in keys:
            raise ValueError("Duplicate nested tuning query")
        keys.add(marker)
        names = set(row["features"]["active_features"])
        active = names if active is None else active & names
    if active != set(records[0]["features"]["active_features"]) or any(set(r["features"]["active_features"]) != active for r in records):
        raise ValueError("Nested tuning records disagree on feature availability")
    names = [name for name in FEATURE_NAMES if name in active]
    rng = np.random.default_rng(seed)
    candidates = [{name: float(name == selected) for name in names} for selected in names]
    candidates += [{name: 1. / len(names) for name in names}]
    candidates += [dict(zip(names, map(float, rng.dirichlet(np.ones(len(names)))))) for _ in range(trials)]
    best, score = None, -1.
    for weights in candidates:
        value = sum(_rr(row, weights) for row in records) / len(records)
        if value > score:
            best, score = weights, value
    return best, {"reporting_fold": reporting_fold, "tuning_molecules": len(records),
                  "inner_query_folds": sorted({int(r["fold"]) for r in records}),
                  "outer_labels_used": 0, "required_model_exclusions_verified": True,
                  "tuning_mrr_at_25": score, "trials": len(candidates),
                  "metric_scope": "Fusion tuning objective only; never report as held-out CV."}


def summarize_oof(records, weights_by_fold, *, expected_molecules=1250, expected_np=250):
    folds = {int(row["fold"]) for row in records}
    if folds != set(range(5)):
        raise ValueError("Full OOF evaluation requires all five folds")
    if set(weights_by_fold) != set(range(5)):
        raise ValueError("Each reporting fold needs its own fusion weights")
    counts = {fold: sum(int(row["fold"]) == fold for row in records) for fold in range(5)}
    if expected_molecules % 5 == 0 and any(count != expected_molecules // 5 for count in counts.values()):
        raise ValueError("Incomplete per-fold OOF molecule counts")
    truth_keys = [canonicalize_smiles_to_ik14(row["truth_smiles"]) for row in records]
    if any(not key for key in truth_keys) or len(set(truth_keys)) != len(truth_keys):
        raise ValueError("OOF truth molecule identities must be valid and disjoint across all folds")
    output = []
    for row in records:
        exclusions = set(row["features"]["checkpoint_provenance"].get("excluded_training_folds", []))
        if int(row["fold"]) not in exclusions:
            raise ValueError("Reporting model was trained on its held-out query fold")
        if "formula" in row["features"]["active_features"]:
            formula_provenance = row["features"].get("formula_checkpoint_provenance") or {}
            if int(row["fold"]) not in set(formula_provenance.get("excluded_training_folds", [])):
                raise ValueError("Reporting formula model was trained on its held-out query fold")
        output.append({**row, "predictions": rank_feature_rows(row["features"], weights_by_fold[int(row["fold"])])})
    result = evaluate_rankings(output, expected_molecules=expected_molecules)
    if expected_np is not None and result["natural_products"]["molecules"] != expected_np:
        raise ValueError("Incomplete natural-product OOF subset")
    details = []
    for row, scored in zip(records, result["details"]):
        truth_key = canonicalize_smiles_to_ik14(row["truth_smiles"])
        candidate_rows = row["features"]["candidates"]
        details.append({**scored,
                        "database_covered": any(c["key"] == truth_key and c["database_candidate"] for c in candidate_rows),
                        "generated_hit_available": any(c["key"] == truth_key and c["independently_generated"] for c in candidate_rows)})
    result["details"] = details
    result["coverage"] = {"database_covered_queries": sum(d["database_covered"] for d in details),
                          "generated_hit_available_queries": sum(d["generated_hit_available"] for d in details)}
    result["by_fold"] = {str(fold): {"molecules": sum(d["fold"] == fold for d in details),
                                      "mrr_at_25": np.mean([d["rr"] for d in details if d["fold"] == fold]).item()}
                         for fold in range(5)}
    return result


def predict_molecule(spectra, originals, retriever, *, weights, expanded_database=None,
                     stage2_predictor=None, formula_predictor=None, policy=None):
    """Fresh offline inference for one real query; returns serialized guesses."""
    features = collect_query_features(spectra, originals, policy, retriever,
        expanded_database=expanded_database, stage2_predictor=stage2_predictor, formula_predictor=formula_predictor)
    return rank_feature_rows(features, weights), features


def run_offline_inference(test_path, output_path, originals, retriever, *, weights,
                          expanded_database=None, stage2_predictor=None, formula_predictor=None,
                          max_runtime_seconds=30600., expected_molecules=None):
    """Infer actual test IDs and apply the existing ten submission assertions.

    The caller must establish network isolation around this process; this
    function makes no claim that an external network sandbox was verified.
    Candidate structures and model objects are supplied from the offline bundle.
    """
    import time
    from src.inference.submission import write_submission
    from src.pipeline.stage3 import write_json
    if not 0 < max_runtime_seconds < 9 * 3600:
        raise ValueError("Offline inference budget must be positive and below nine hours")
    started = time.monotonic()
    schema = pq.read_schema(test_path)
    essential = {"molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"}
    columns = [name for name in OBSERVED_COLUMNS if name in schema.names]
    if not essential <= set(columns) or FORBIDDEN_QUERY_FIELDS.intersection(columns):
        raise ValueError("Invalid observed test projection")
    queries = pl.read_parquet(test_path, columns=columns)
    if (queries.is_empty() or queries.schema["molecule_id"] != pl.String
            or queries["molecule_id"].null_count()):
        raise ValueError("Actual test requires nonempty string molecule IDs")
    expected_ids = queries["molecule_id"].unique(maintain_order=True).to_list()
    if expected_molecules is not None and len(expected_ids) != expected_molecules:
        raise ValueError("Actual test molecule count differs from requested validation run")
    predictions, formula_failures = [], 0
    for group in queries.partition_by("molecule_id", maintain_order=True):
        if time.monotonic() - started >= max_runtime_seconds:
            raise TimeoutError("Stage3 offline inference exceeded runtime budget")
        molecule_id = group["molecule_id"][0]
        spectra = group.drop("molecule_id").to_dicts()
        guesses, features = predict_molecule(spectra, originals, retriever, weights=weights,
            expanded_database=expanded_database, stage2_predictor=stage2_predictor,
            formula_predictor=formula_predictor)
        if not guesses:
            raise ValueError("Stage3 predictor produced no valid candidates")
        formula_failures += features["formula_status"] not in {"ok", "success", "excluded_ablation"}
        predictions.append({"molecule_id": molecule_id, "smiles": ";".join(guesses)})
    frame = pl.DataFrame(predictions, schema={"molecule_id": pl.String, "smiles": pl.String})
    validation = write_submission(frame, expected_ids, output_path)
    elapsed = time.monotonic() - started
    if elapsed >= max_runtime_seconds:
        raise TimeoutError("Stage3 offline inference and validation exceeded runtime budget")
    report = {"status": "STAGE3_OFFLINE_INFERENCE_COMPLETED", "test_spectra": queries.height,
              "test_molecules": len(expected_ids), "elapsed_seconds": elapsed,
              "runtime_budget_seconds": max_runtime_seconds, "submission_validation": validation,
              "checkpoint_provenance": retriever.provenance, "formula_failure_queries": formula_failures,
              "network_isolation_verified": False, "kaggle_submitted": False,
              "scores": {"cv": None, "leaderboard": None}}
    write_json(Path(output_path).with_name("stage3_offline_inference_report.json"), report)
    return report
