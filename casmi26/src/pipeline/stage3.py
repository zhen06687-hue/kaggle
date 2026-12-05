"""Stage 3 data boundaries and remote-GPU training.

The spectral cache contains observed fields only. Fold labels enter through a
separate audited training index. This module deliberately does not turn a smoke
loss into a retrieval score or mark an unfinished five-fold experiment complete.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from src.chemistry.official_identity import canonicalize_smiles_to_ik14
from src.data.spectra import clean_spectrum
from src.pipeline.stage2 import OBSERVED_COLUMNS, observed_spectra
from src.utils.artifacts import sha256_file

FORBIDDEN_QUERY_FIELDS = frozenset({
    "normalized_smiles", "canonical_smiles", "tautomer_inchikey14", "inchikey",
    "inchikey14", "molecular_formula", "exact_neutral_mass", "precursor_error_ppm",
})
CACHE_FORMAT = "casmi26-stage3-observed-ragged-v1"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def _number(value, default=0.):
    try:
        value = float(value)
        return value if math.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def metadata_features(row):
    """Eight observed features, including summaries of the supplied CE list.

    Adduct identity is a stable circular hash; there is no Python hash randomization
    and no instrument/source string embedding that can encode database ordering.
    """
    mode = str(row.get("ionization_mode", "")).lower()
    energy = row.get("collision_energy_ev")
    energy = energy if isinstance(energy, (list, tuple, np.ndarray)) else [energy]
    values = [_number(v, float("nan")) for v in energy]
    values = [v for v in values if math.isfinite(v)]
    ce = [sum(values) / len(values), min(values), max(values)] if values else [0., 0., 0.]
    digest = hashlib.sha256(str(row.get("adduct", "")).encode()).digest()
    phase = int.from_bytes(digest[:4], "little") / 2**32 * 2 * math.pi
    tims = bool(re.search(r"tims[\s_-]*tof", str(row.get("instrument_type", "")), re.I))
    return np.asarray([float(mode in {"positive", "+", "pos"}),
                       float(mode in {"negative", "-", "neg"}),
                       *[v / 100 for v in ce], float(tims), math.sin(phase), math.cos(phase)], dtype="<f4")


def build_observed_cache(raw_train, output, *, top_peaks=256, batch_size=4096):
    """Stream aligned raw peaks to persistent-disk arrays without loading labels.

    Cache publication is atomic at manifest level. Partial files without a manifest
    are rejected by the reader. Original raw row position is the spectrum row_id.
    """
    raw_train, output = Path(raw_train), Path(output)
    if top_peaks < 1:
        raise ValueError("top_peaks must be positive")
    output.mkdir(parents=True, exist_ok=True)
    manifest_file = output / "manifest.json"
    if manifest_file.exists():
        old = json.loads(manifest_file.read_text())
        if (old.get("raw_sha256") != sha256_file(raw_train)
                or old.get("top_peaks") != top_peaks or old.get("format") != CACHE_FORMAT):
            raise RuntimeError("Existing spectral cache provenance differs; choose a new directory")
        ObservedSpectrumStore(output, verify_hashes=True)
        return old
    schema = pq.read_schema(raw_train)
    columns = [c for c in OBSERVED_COLUMNS if c in schema.names]
    required = {"precursor_mz", "ms2_mzs", "ms2_normalized_intensities"}
    if required - set(columns) or FORBIDDEN_QUERY_FIELDS.intersection(columns):
        raise ValueError("Invalid observed-spectrum projection")
    names = ["mz.f32", "intensity.f32", "offsets.i64", "precursor.f64", "metadata.f32"]
    handles = {name: (output / name).open("wb") for name in names}
    rows, peaks, empty = 0, 0, 0
    handles["offsets.i64"].write(np.asarray([0], dtype="<i8").tobytes())
    try:
        for batch in pq.ParquetFile(raw_train).iter_batches(columns=columns, batch_size=batch_size):
            for row in batch.to_pylist():
                precursor = _number(row.get("precursor_mz"))
                try:
                    clean = clean_spectrum(row.get("ms2_mzs"), row.get("ms2_normalized_intensities"),
                                           precursor, top_k=top_peaks)
                    mz, intensity = clean.mzs, clean.intensities
                except ValueError:
                    mz = intensity = np.empty(0)
                empty += not len(mz)
                peaks += len(mz)
                handles["mz.f32"].write(np.asarray(mz, dtype="<f4").tobytes())
                handles["intensity.f32"].write(np.asarray(intensity, dtype="<f4").tobytes())
                handles["offsets.i64"].write(np.asarray([peaks], dtype="<i8").tobytes())
                handles["precursor.f64"].write(np.asarray([precursor], dtype="<f8").tobytes())
                handles["metadata.f32"].write(metadata_features(row).tobytes())
                rows += 1
    finally:
        for handle in handles.values():
            handle.close()
    result = {"format": CACHE_FORMAT, "raw_sha256": sha256_file(raw_train),
              "top_peaks": top_peaks, "rows": rows, "peaks": peaks,
              "empty_spectra": empty, "observed_columns": columns,
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "files": {name: {"sha256": sha256_file(output / name),
                                "size_bytes": (output / name).stat().st_size} for name in names}}
    write_json(manifest_file, result)
    return result


class ObservedSpectrumStore:
    def __init__(self, root, *, verify_hashes=False):
        self.root = Path(root)
        self.hashes_verified = bool(verify_hashes)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        if self.manifest.get("format") != CACHE_FORMAT:
            raise ValueError("Unsupported spectral cache")
        if FORBIDDEN_QUERY_FIELDS.intersection(self.manifest["observed_columns"]):
            raise ValueError("Cache includes forbidden label fields")
        for name, info in self.manifest["files"].items():
            path = self.root / name
            if path.stat().st_size != info["size_bytes"]:
                raise ValueError("Cache array size mismatch")
            if verify_hashes and sha256_file(path) != info["sha256"]:
                raise ValueError("Cache array hash mismatch")
        n, p = self.manifest["rows"], self.manifest["peaks"]
        self.offsets = np.memmap(self.root / "offsets.i64", mode="r", dtype="<i8", shape=(n + 1,))
        self.precursor = np.memmap(self.root / "precursor.f64", mode="r", dtype="<f8", shape=(n,))
        self.metadata = np.memmap(self.root / "metadata.f32", mode="r", dtype="<f4", shape=(n, 8))
        # NumPy cannot mmap an empty file. Empty spectra are valid, but cannot train.
        self.mz = np.memmap(self.root / "mz.f32", mode="r", dtype="<f4", shape=(p,)) if p else np.empty(0, dtype="<f4")
        self.intensity = np.memmap(self.root / "intensity.f32", mode="r", dtype="<f4", shape=(p,)) if p else np.empty(0, dtype="<f4")
        if n < 1 or self.offsets[0] != 0 or self.offsets[-1] != p or np.any(np.diff(self.offsets) < 0):
            raise ValueError("Invalid cache offsets")

    def spectrum(self, row_id):
        if isinstance(row_id, bool) or not isinstance(row_id, (int, np.integer)) or not 0 <= row_id < self.manifest["rows"]:
            raise IndexError("Spectrum row_id outside cache")
        start, stop = self.offsets[row_id:row_id + 2]
        return {"mz": self.mz[start:stop], "intensity": self.intensity[start:stop],
                "precursor_mz": float(self.precursor[row_id]), "metadata": self.metadata[row_id]}

    def collate(self, groups, *, device=None):
        import torch
        if not groups or any(not group for group in groups):
            raise ValueError("Every molecular example needs at least one spectrum")
        spectra = [[self.spectrum(r) for r in group] for group in groups]
        if any(not len(row["mz"]) for group in spectra for row in group):
            raise ValueError("Cannot train on empty spectra")
        b, s = len(groups), max(map(len, groups))
        p = max(len(row["mz"]) for group in spectra for row in group)
        arrays = {"mz": np.zeros((b, s, p), dtype="<f4"), "intensity": np.zeros((b, s, p), dtype="<f4"),
                  "peak_mask": np.zeros((b, s, p), dtype=bool), "precursor_mz": np.zeros((b, s), dtype="<f4"),
                  "metadata": np.zeros((b, s, 8), dtype="<f4"), "spectrum_mask": np.zeros((b, s), dtype=bool)}
        for i, group in enumerate(spectra):
            for j, row in enumerate(group):
                size = len(row["mz"])
                arrays["mz"][i, j, :size] = row["mz"]
                arrays["intensity"][i, j, :size] = row["intensity"]
                arrays["peak_mask"][i, j, :size] = True
                arrays["precursor_mz"][i, j] = row["precursor_mz"]
                arrays["metadata"][i, j] = row["metadata"]
                arrays["spectrum_mask"][i, j] = True
        return {name: torch.as_tensor(value, device=device) for name, value in arrays.items()}


@dataclass
class TrainingMolecule:
    key: str
    smiles: str
    row_ids: list[int]
    domain_row_ids: list[int]
    natural_row_ids: list[int]
    exact_mass: float
    formula: str


def _read_unique_ids(path):
    frame = pl.read_parquet(path, columns=["row_id"])
    if not frame.schema["row_id"].is_integer() or frame["row_id"].null_count():
        raise ValueError("row_id must contain non-null integers")
    values = frame["row_id"].to_list()
    if len(set(values)) != len(values) or any(v < 0 for v in values):
        raise ValueError("row_id must be unique and nonnegative")
    return values


def audit_fold_training(metadata_path, fold_dir, *, official_key_by_smiles=None, identity_cache_path=None):
    """Recheck train_indices against all validation structures and peak aliases.

    Legacy Stage 1 keys remain part of the isolation union. Literal official
    Canonicalize identities are additionally checked so old alias namespaces
    cannot accidentally reintroduce validation supervision.
    """
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    fold_dir = Path(fold_dir)
    structure_cache = None
    if identity_cache_path is not None:
        from src.data.stage3_identity_cache import load_identity_cache
        structure_cache = load_identity_cache(identity_cache_path, metadata_path)
    def official_key(smiles, *, allow_missing=False):
        if structure_cache is None:
            return canonicalize_smiles_to_ik14(smiles)
        if smiles not in structure_cache:
            if allow_missing:
                return canonicalize_smiles_to_ik14(smiles)
            raise ValueError("Training/metadata SMILES missing from verified identity cache")
        return structure_cache[smiles]["official_key"]
    ids = _read_unique_ids(fold_dir / "train_indices.parquet")
    query_ids = _read_unique_ids(fold_dir / "query_indices.parquet")
    if set(ids) & set(query_ids):
        raise ValueError("Training/query row overlap")
    truth = pl.read_parquet(fold_dir / "ground_truth.parquet").to_dicts()
    truth_smiles = [row.get("normalized_smiles") or row.get("canonical_smiles") for row in truth]
    if any(not value for value in truth_smiles):
        raise ValueError("Ground truth requires serialized validation structures for alias audit")
    val_keys = {row["tautomer_inchikey14"] for row in truth}
    val_official = {official_key(value, allow_missing=True) for value in truth_smiles}
    if None in val_official or "" in val_official:
        raise ValueError("Invalid validation official identity")
    names = pq.read_schema(metadata_path).names
    columns = [c for c in ["row_id", "is_clean", "tautomer_inchikey14", "normalized_smiles", "ingest_lib", "instrument_type", "spectrum_fingerprint"] if c in names]
    required = {"row_id", "is_clean", "tautomer_inchikey14", "normalized_smiles", "spectrum_fingerprint"}
    if required - set(columns):
        raise ValueError("Metadata lacks fields needed for strict fold audit")
    frame = pl.read_parquet(metadata_path, columns=columns)
    if frame["row_id"].n_unique() != frame.height:
        raise ValueError("Duplicate metadata row_id")
    # A historical grouping key can represent several literal Canonicalize
    # aliases. Isolate the entire held-out legacy group, not only its chosen
    # ground-truth representative string.
    held_out_smiles = frame.filter(pl.col("tautomer_inchikey14").is_in(val_keys))["normalized_smiles"].unique().to_list()
    for smiles in held_out_smiles:
        key = official_key(smiles)
        if not key:
            raise ValueError("Invalid held-out official identity alias")
        val_official.add(key)
    train = frame.filter(pl.col("row_id").is_in(ids))
    query = frame.filter(pl.col("row_id").is_in(query_ids))
    if train.height != len(ids) or query.height != len(query_ids):
        raise ValueError("Fold row IDs missing from clean metadata")
    if train.filter(~pl.col("is_clean").fill_null(False)).height:
        raise ValueError("Fold selects unclean training spectra")
    if train.filter(pl.col("tautomer_inchikey14").is_in(val_keys)).height:
        raise ValueError("Validation molecule in supervised training")
    query_fps = set(query["spectrum_fingerprint"].to_list())
    if None in query_fps or any(not v for v in query_fps):
        raise ValueError("Missing query spectrum fingerprint")
    if set(train["spectrum_fingerprint"].to_list()) & query_fps:
        raise ValueError("Exact query spectrum alias in supervised training")
    cache = official_key_by_smiles if official_key_by_smiles is not None and structure_cache is None else {}
    groups = defaultdict(list)
    for row in train.iter_rows(named=True):
        groups[row["normalized_smiles"]].append(row)
    molecules = {}
    for smiles, rows in groups.items():
        if smiles not in cache:
            cache[smiles] = official_key(smiles)
        key = cache[smiles]
        if not key:
            raise ValueError("Invalid training official identity")
        if key in val_official:
            raise ValueError("Official validation identity alias in supervised training")
        if key not in molecules:
            if structure_cache is not None:
                attributes = structure_cache[smiles]
                mass, formula = attributes["exact_mass"], attributes["formula"]
                if attributes["status"] != "ok" or mass is None or not math.isfinite(mass) or not formula:
                    raise ValueError("Training structure has invalid cached neutral attributes")
            else:
                mol = Chem.MolFromSmiles(smiles)
                Chem.RemoveStereochemistry(mol)
                mol = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
                mass, formula = float(rdMolDescriptors.CalcExactMolWt(mol)), rdMolDescriptors.CalcMolFormula(mol)
            molecules[key] = TrainingMolecule(key, smiles, [], [], [], mass, formula)
        item = molecules[key]
        for row in rows:
            rid, lib = row["row_id"], str(row.get("ingest_lib", "")).lower()
            item.row_ids.append(rid)
            if lib.startswith("enveda") and re.search(r"tims[\s_-]*tof", str(row.get("instrument_type", "")), re.I):
                item.domain_row_ids.append(rid)
            if lib in {"riken", "gnps"}:
                item.natural_row_ids.append(rid)
    result = sorted(molecules.values(), key=lambda item: item.key)
    report = {"train_spectra": len(ids), "query_spectra": len(query_ids), "train_molecules": len(result),
              "validation_molecules": len(truth), "legacy_identity_overlap": 0, "official_identity_overlap": 0,
              "exact_spectrum_overlap": 0, "train_indices_sha256": sha256_file(fold_dir / "train_indices.parquet"),
              "query_indices_sha256": sha256_file(fold_dir / "query_indices.parquet"),
              "ground_truth_sha256": sha256_file(fold_dir / "ground_truth.parquet"),
              "metadata_sha256": sha256_file(metadata_path)}
    if identity_cache_path is not None:
        report["identity_cache_manifest_sha256"] = sha256_file(Path(identity_cache_path) / "manifest.json")
    return result, report


def audit_training_exclusions(metadata_path, cv_root, excluded_folds, output_directory, *, identity_cache_path=None):
    """Create the concrete intersection/union manifests for a nested model.

    Both outer and inner validation groups are excluded before any pretraining,
    and their exact-spectrum aliases are also removed by intersecting the
    already audited Stage1 training row sets. Private labels stay on data disk.
    """
    excluded = sorted(set(map(int, excluded_folds)))
    if not excluded or any(fold not in range(5) for fold in excluded):
        raise ValueError("Explicit valid fold exclusions required")
    cv_root, output = Path(cv_root), Path(output_directory)
    if len(excluded) == 1:
        folder = cv_root / f"fold_{excluded[0]}"
    else:
        folder = output / "training_manifest"
        folder.mkdir(parents=True, exist_ok=True)
        train_ids, truth, queries = None, [], []
        for fold in excluded:
            source = cv_root / f"fold_{fold}"
            rows = set(_read_unique_ids(source / "train_indices.parquet"))
            train_ids = rows if train_ids is None else train_ids & rows
            truth.append(pl.read_parquet(source / "ground_truth.parquet"))
            queries.append(pl.read_parquet(source / "query_indices.parquet"))
        pl.DataFrame({"row_id": sorted(train_ids)}, schema={"row_id": pl.Int64}).write_parquet(folder / "train_indices.parquet", compression="zstd")
        pl.concat(truth, how="vertical_relaxed").write_parquet(folder / "ground_truth.parquet", compression="zstd")
        pl.concat(queries, how="vertical_relaxed").write_parquet(folder / "query_indices.parquet", compression="zstd")
    molecules, audit = audit_fold_training(metadata_path, folder, identity_cache_path=identity_cache_path)
    audit["excluded_training_folds"] = excluded
    audit["training_indices_path"] = str((folder / "train_indices.parquet").resolve())
    return molecules, audit


def validate_cv_selection_report(path, *, metadata_sha256, raw_train_sha256):
    """A production retrain must follow completed strict 1250-molecule CV."""
    path = Path(path)
    report = json.loads(path.read_text())
    if (report.get("status") != "STAGE3_NESTED_OOF_EVALUATED"
            or report.get("full_five_fold_cv_completed") is not True
            or report.get("nested_fusion_completed") is not True
            or report.get("metadata_sha256") != metadata_sha256
            or report.get("raw_train_sha256") != raw_train_sha256
            or report.get("synthetic") is True):
        raise ValueError("Production training requires completed strict CV on the same real inputs")
    for contrast in ("original", "expanded"):
        metrics = report.get("candidate_contrasts", {}).get(contrast, {}).get("ablations", {}).get("nested_fusion", {})
        if (metrics.get("overall", {}).get("molecules") != 1250
                or metrics.get("natural_products", {}).get("molecules") != 250
                or not math.isfinite(float(metrics.get("overall", {}).get("mrr_at_25", float("nan"))))):
            raise ValueError("Production CV selection lacks complete original/expanded 1250/250 metrics")
    return {"cv_selection_report_sha256": sha256_file(path), "cv_selection_status": report["status"]}


def audit_production_training(metadata_path, output_directory, *, identity_cache_path=None,
                              cv_selection_report_path, raw_train_sha256):
    """Audit every clean training row for a final all-clean release model.

    Empty held-out manifests are explicit: this is production supervision and
    must never serve as an OOF checkpoint or claim a held-out score.
    """
    metadata_path, output = Path(metadata_path), Path(output_directory)
    selected = validate_cv_selection_report(cv_selection_report_path,
        metadata_sha256=sha256_file(metadata_path), raw_train_sha256=raw_train_sha256)
    folder = output / "production_manifest"
    folder.mkdir(parents=True, exist_ok=True)
    metadata = pl.read_parquet(metadata_path, columns=["row_id", "is_clean"])
    metadata.filter(pl.col("is_clean").fill_null(False)).select("row_id").sort("row_id").write_parquet(
        folder / "train_indices.parquet", compression="zstd")
    pl.DataFrame(schema={"row_id": pl.Int64, "molecule_id": pl.String}).write_parquet(folder / "query_indices.parquet")
    pl.DataFrame(schema={"normalized_smiles": pl.String, "tautomer_inchikey14": pl.String,
                         "molecule_id": pl.String, "novelty_class": pl.Int64}).write_parquet(folder / "ground_truth.parquet")
    molecules, audit = audit_fold_training(metadata_path, folder, identity_cache_path=identity_cache_path)
    audit.update(selected)
    audit.update(purpose="production_all_clean", training_scope="all_clean_release", excluded_training_folds=[],
                 training_indices_path=str((folder / "train_indices.parquet").resolve()),
                 training_spectra=audit["train_spectra"])
    return molecules, audit


class TrainingSampler:
    """Precompute weighted pools once; each batch takes O(B log N) draws.

    Rejecting repeated weighted draws is exact sequential weighted sampling
    without replacement. It avoids scanning all 277k weights per batch item.
    """
    def __init__(self, molecules):
        from itertools import accumulate
        self.molecules = molecules
        self.indices = list(range(len(molecules)))
        self.cumulative = list(accumulate(5. if m.domain_row_ids else 1. for m in molecules))
        self.enveda = [i for i, m in enumerate(molecules) if m.domain_row_ids]
        enveda_set = set(self.enveda)
        self.natural = [i for i, m in enumerate(molecules) if m.natural_row_ids and i not in enveda_set]

    def select(self, count, rng, *, domain=False):
        if len(self.indices) < count:
            raise ValueError("Not enough distinct training molecules for contrastive batch")
        if domain:
            if not self.enveda or not self.natural:
                raise ValueError("Domain fine tuning requires both Enveda timsTOF and GNPS/RIKEN pools")
            n_natural = max(1, round(count * .2))
            n_enveda = count - n_natural
            if len(self.enveda) < n_enveda or len(self.natural) < n_natural:
                raise ValueError("Not enough distinct molecules for domain fine-tuning batch")
            return rng.sample(self.enveda, n_enveda) + rng.sample(self.natural, n_natural)
        selected, seen = [], set()
        while len(selected) < count:
            for chosen in rng.choices(self.indices, cum_weights=self.cumulative, k=min(64, 2 * (count - len(selected)))):
                if chosen not in seen:
                    selected.append(chosen)
                    seen.add(chosen)
                    if len(selected) == count:
                        break
        return selected


def sample_training_groups(molecules, batch_size, rng, *, domain=False, max_spectra=16, sampler=None):
    """Molecule-balanced unique batches, with fivefold timsTOF sampling weight.

    Domain fine tuning draws 80% Enveda timsTOF and 20% GNPS/RIKEN molecules.
    Pass a reusable TrainingSampler for repeated optimization steps.
    """
    if batch_size < 2 or not 1 <= max_spectra <= 16:
        raise ValueError("Require batch_size >=2 and 1..16 spectra")
    sampler = sampler or TrainingSampler(molecules)
    if sampler.molecules is not molecules:
        raise ValueError("Sampler is bound to a different molecule pool")
    selected = sampler.select(batch_size, rng, domain=domain)
    groups = []
    for index in selected:
        molecule = molecules[index]
        rows = molecule.row_ids
        if domain:
            rows = molecule.domain_row_ids or molecule.natural_row_ids
        count = rng.randint(1, min(max_spectra, len(rows)))
        groups.append(rng.sample(rows, count))
    return selected, groups


class HardNegativeIndex:
    def __init__(self, molecules, *, ppm=12.):
        self.molecules = molecules
        self.ppm = float(ppm)
        self.order = np.argsort([m.exact_mass for m in molecules])
        self.masses = np.asarray([molecules[i].exact_mass for i in self.order])
        self.formulas = defaultdict(list)
        for i, molecule in enumerate(molecules):
            self.formulas[molecule.formula].append(i)

    def sample(self, index, rng, *, count=15):
        m = self.molecules[index]
        delta = m.exact_mass * self.ppm * 1e-6
        start = np.searchsorted(self.masses, m.exact_mass - delta, side="left")
        stop = np.searchsorted(self.masses, m.exact_mass + delta, side="right")
        pool = (set(map(int, self.order[start:stop])) | set(self.formulas[m.formula])) - {index}
        if any(self.molecules[i].key == m.key for i in pool):
            raise ValueError("Hard-negative index contains a positive alias")
        # No random mass-mismatched fallback. Scarcity is explicitly reported.
        return rng.sample(sorted(pool), min(len(pool), count))


@dataclass
class TrainingConfig:
    batch_size: int = 16
    pretrain_steps: int = 10000
    finetune_steps: int = 2000
    learning_rate: float = 2e-4
    finetune_learning_rate: float = 2e-5
    max_spectra: int = 16
    hard_negatives: int = 15
    hard_weight: float = 1.
    fingerprint_weight: float = .5
    seed: int = 42
    smoke_seconds: float | None = None
    d_model: int = 512
    spectrum_layers: int = 6
    graph_cache_size: int = 300000
    graph_disk_cache: str | None = None
    checkpoint_interval: int = 250
    progress_interval: int = 20


def atomic_torch_save(payload, path):
    """Publish a complete checkpoint before replacing its previous generation."""
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".pending")
    torch.save(payload, temporary)
    temporary.replace(path)


def validate_training_resume(payload, config, training_provenance, graph_schema):
    """Reject a different fold, observation snapshot, recipe or smoke run."""
    if payload.get("format") != "casmi26-retriever-training-state-v1":
        raise ValueError("Unsupported retriever training state")
    saved_config, actual_config = dict(payload.get("config") or {}), asdict(config)
    # Optional verified CPU storage changes execution cost, never the learned
    # recipe. Old checkpoints predate this key; every other field stays strict.
    saved_config.pop("graph_disk_cache", None)
    actual_config.pop("graph_disk_cache", None)
    if config.smoke_seconds is not None or saved_config != actual_config:
        raise ValueError("Resume requires the exact formal training recipe")
    if payload.get("training_provenance") != training_provenance or payload.get("graph_feature_schema") != graph_schema:
        raise ValueError("Resume checkpoint fold/data/feature provenance differs")
    progress = payload.get("training_progress", {})
    phase, step = progress.get("phase_index"), progress.get("next_step")
    limits = [config.pretrain_steps, config.finetune_steps]
    names = ["pretrain", "domain_finetune"]
    if (type(phase) is not int or phase not in (0, 1) or type(step) is not int
            or not 0 <= step <= limits[phase]
            or payload.get("completed_phases") != names[:phase]
            or progress.get("optimizer_steps") != sum(limits[:phase]) + step):
        raise ValueError("Invalid resumable training progress")
    return progress


def train_fold(molecules, store, output, config=None, *, training_provenance=None, resume_path=None):
    """Train on an already audited fold; never run neural training on local CPU.

    Saves checkpoints and loss/provenance only. Retrieval and formula recall must
    be measured separately on held-out observed queries before reporting CV.
    """
    import torch
    import torch.nn.functional as F
    from src.models.jestr_mist_retriever import (
        HierarchicalSpectrumEncoder, MolecularGraphEncoder, molecular_graph_batch,
        GRAPH_FEATURE_SCHEMA_VERSION, configure_molecular_graph_cache,
        configure_molecular_graph_disk_cache, molecular_graph_disk_cache_info,
    )
    cfg = config or TrainingConfig()
    if (cfg.pretrain_steps < 1 or cfg.finetune_steps < 1 or cfg.batch_size < 2
            or not 1 <= cfg.max_spectra <= 16
            or cfg.learning_rate <= 0 or cfg.finetune_learning_rate <= 0
            or cfg.hard_negatives < 0 or cfg.checkpoint_interval < 1 or cfg.progress_interval < 1):
        raise ValueError("Training requires positive phase steps/rates, batch>=2 and 1..16 spectra")
    if not torch.cuda.is_available():
        raise RuntimeError("Stage 3 training requires the selected remote AutoDL GPU")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Selected GPU does not support the required BF16 training")
    required_digests = ("training_audit_sha256", "train_indices_sha256", "metadata_sha256",
                        "raw_train_sha256", "observed_cache_manifest_sha256")
    production = bool(training_provenance and training_provenance.get("purpose") == "production_all_clean")
    valid_role = bool(training_provenance and training_provenance.get("excluded_training_folds"))
    if production:
        valid_role = (training_provenance.get("excluded_training_folds") == []
                      and training_provenance.get("training_scope") == "all_clean_release"
                      and isinstance(training_provenance.get("cv_selection_report_sha256"), str)
                      and len(training_provenance["cv_selection_report_sha256"]) == 64)
    if (not training_provenance or not valid_role
            or any(not isinstance(training_provenance.get(key), str)
                   or len(training_provenance[key]) != 64 for key in required_digests)):
        raise ValueError("Training requires checkpoint-bound audited fold provenance")
    if (not store.hashes_verified or store.manifest["raw_sha256"] != training_provenance["raw_train_sha256"]
            or sha256_file(store.root / "manifest.json") != training_provenance["observed_cache_manifest_sha256"]):
        raise ValueError("Training observed cache differs from verified raw/cache provenance")
    if cfg.smoke_seconds is not None and not 0 < cfg.smoke_seconds <= 120:
        raise ValueError("GPU smoke duration must be in (0,120] seconds")
    if len(molecules) < cfg.batch_size:
        raise ValueError("Fold training pool smaller than batch size")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    configure_molecular_graph_cache(maxsize=cfg.graph_cache_size, preserve_existing=True)
    configure_molecular_graph_disk_cache(cfg.graph_disk_cache, read_only=True)
    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    spectrum = HierarchicalSpectrumEncoder(d_model=cfg.d_model, num_layers=cfg.spectrum_layers).cuda()
    molecular = MolecularGraphEncoder().cuda()
    # Formula ranking has its own complete candidate-generation/evaluation stage;
    # the retrieval trainer cannot claim that unexecuted stage has been trained.
    optimizer = torch.optim.AdamW(list(spectrum.parameters()) + list(molecular.parameters()), lr=cfg.learning_rate)
    negatives = HardNegativeIndex(molecules)
    sampler = TrainingSampler(molecules)
    phases = [("pretrain", cfg.pretrain_steps, cfg.learning_rate),
              ("domain_finetune", cfg.finetune_steps, cfg.finetune_learning_rate)]
    start, history, scarcity, completed = time.monotonic(), [], 0, []
    resume_phase, resume_step, optimizer_steps, previous_elapsed = 0, 0, 0, 0.
    if resume_path is not None:
        resumed = torch.load(resume_path, map_location="cpu", weights_only=True)
        progress = validate_training_resume(resumed, cfg, training_provenance, GRAPH_FEATURE_SCHEMA_VERSION)
        spectrum.load_state_dict(resumed["spectrum"], strict=True)
        molecular.load_state_dict(resumed["molecular"], strict=True)
        optimizer.load_state_dict(resumed["optimizer"])
        rng.setstate(resumed["python_rng_state"])
        torch.set_rng_state(resumed["torch_rng_state"])
        torch.cuda.set_rng_state_all(resumed["cuda_rng_states"])
        resume_phase, resume_step = progress["phase_index"], progress["next_step"]
        optimizer_steps = progress["optimizer_steps"]
        history, scarcity, completed = resumed["history"], resumed["hard_negative_shortage_examples"], resumed["completed_phases"]
        previous_elapsed = float(resumed["elapsed_seconds"])
        del resumed
        print(json.dumps({"event": "retriever_resumed", "phase": phases[resume_phase][0],
                          "next_step": resume_step, "optimizer_steps": optimizer_steps}), flush=True)
    def snapshot(phase_index, next_step):
        atomic_torch_save({"format": "casmi26-retriever-training-state-v1",
            "spectrum": spectrum.state_dict(), "molecular": molecular.state_dict(),
            "optimizer": optimizer.state_dict(), "config": asdict(cfg),
            "training_provenance": dict(training_provenance), "graph_feature_schema": GRAPH_FEATURE_SCHEMA_VERSION,
            "training_progress": {"phase_index": phase_index, "next_step": next_step, "optimizer_steps": optimizer_steps},
            "completed_phases": list(completed), "history": history,
            "hard_negative_shortage_examples": scarcity,
            "elapsed_seconds": previous_elapsed + time.monotonic() - start,
            "python_rng_state": rng.getstate(), "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": torch.cuda.get_rng_state_all()}, output / "training_state.pt")
    for phase_index, (phase, steps, rate) in enumerate(phases):
        if phase_index < resume_phase:
            continue
        for group in optimizer.param_groups:
            group["lr"] = rate
        first_step = resume_step if phase_index == resume_phase else 0
        for step in range(first_step, steps):
            if cfg.smoke_seconds is not None and time.monotonic() - start >= cfg.smoke_seconds:
                break
            chosen, groups = sample_training_groups(molecules, cfg.batch_size, rng,
                                                      domain=phase == "domain_finetune", max_spectra=cfg.max_spectra,
                                                      sampler=sampler)
            inputs = store.collate(groups, device="cuda")
            hard_ids = [negatives.sample(i, rng, count=cfg.hard_negatives) for i in chosen]
            scarcity += sum(len(ids) < cfg.hard_negatives for ids in hard_ids)
            all_ids = list(chosen)
            for ids in hard_ids:
                all_ids.extend(ids)
            # Repeated negatives are encoded once; positive prefix stays aligned.
            all_ids = list(dict.fromkeys(all_ids))
            positions = {index: pos for pos, index in enumerate(all_ids)}
            graph = molecular_graph_batch([molecules[i].smiles for i in all_ids], device="cuda")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                spec = spectrum(**inputs)
                mol = molecular(**graph)
                z, z_mol = spec["embedding"], mol[:len(chosen)]
                scores = z @ z_mol.T / .07
                target = torch.arange(len(chosen), device="cuda")
                contrastive = .5 * (F.cross_entropy(scores.float(), target) + F.cross_entropy(scores.T.float(), target))
                fp_target = graph["fingerprints"][:len(chosen)]
                bce = F.binary_cross_entropy_with_logits(spec["fingerprint_logits"].float(), fp_target.float(), reduction="none")
                probabilities = spec["fingerprint_logits"].float().sigmoid()
                pt = probabilities * fp_target + (1 - probabilities) * (1 - fp_target)
                focal = ((1 - pt).square() * bce).mean()
                hard_losses = []
                for row, ids in enumerate(hard_ids):
                    if ids:
                        candidates = [positions[chosen[row]]] + [positions[i] for i in ids]
                        logits = (z[row:row + 1] @ mol[candidates].T).float() / .07
                        hard_losses.append(F.cross_entropy(logits, torch.zeros(1, dtype=torch.long, device="cuda")))
                hard = torch.stack(hard_losses).mean() if hard_losses else contrastive * 0
                loss = contrastive + cfg.hard_weight * hard + cfg.fingerprint_weight * focal
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite Stage 3 training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(spectrum.parameters()) + list(molecular.parameters()), 1.)
            optimizer.step()
            optimizer_steps += 1
            if step % cfg.progress_interval == 0 or step + 1 == steps:
                event = {"phase": phase, "step": step + 1, "phase_steps": steps,
                         "optimizer_steps": optimizer_steps, "loss": float(loss.detach()),
                         "infonce": float(contrastive.detach()), "hard": float(hard.detach()),
                         "fingerprint_focal_bce": float(focal.detach()),
                         "elapsed_seconds": previous_elapsed + time.monotonic() - start,
                         "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated()}
                if cfg.graph_disk_cache is not None:
                    event["mechanical_graph_disk_cache"] = molecular_graph_disk_cache_info()
                history.append(event)
                write_json(output / "training_progress.json", event)
                print(json.dumps({"event": "retriever_training", **event}), flush=True)
            if cfg.smoke_seconds is None and (step + 1) % cfg.checkpoint_interval == 0:
                snapshot(phase_index, step + 1)
        else:
            completed.append(phase)
        if cfg.smoke_seconds is not None and time.monotonic() - start >= cfg.smoke_seconds:
            break
    torch.cuda.synchronize()
    checkpoint = output / ("smoke_weights.pt" if cfg.smoke_seconds is not None else "retriever_weights.pt")
    atomic_torch_save({"spectrum": spectrum.state_dict(), "molecular": molecular.state_dict(),
                "config": asdict(cfg), "completed_phases": completed,
                "training_provenance": dict(training_provenance),
                "graph_feature_schema": GRAPH_FEATURE_SCHEMA_VERSION}, checkpoint)
    report = {"kind": "gpu_smoke_test" if cfg.smoke_seconds is not None else "production_retriever_training" if production else "retriever_training",
              "completed_phases": completed, "formula_model_trained": False,
              "full_five_fold_cv_completed": False, "elapsed_seconds": previous_elapsed + time.monotonic() - start,
              "optimizer_steps": optimizer_steps, "resumed": resume_path is not None,
              "gpu_name": torch.cuda.get_device_name(), "precision": "bf16", "history": history,
              "hard_negative_shortage_examples": scarcity, "checkpoint_sha256": sha256_file(checkpoint),
              "training_molecules": len(molecules), "config": asdict(cfg),
              "training_provenance": dict(training_provenance),
              "graph_feature_schema": GRAPH_FEATURE_SCHEMA_VERSION}
    if cfg.graph_disk_cache is not None:
        report["mechanical_graph_disk_cache"] = molecular_graph_disk_cache_info()
    write_json(output / "training_report.json", report)
    return report


def evaluate_rankings(records, *, expected_molecules=None):
    """Official literal identity MRR@25 with class/NP strata; no rank compaction.

    records contain truth_smiles, predictions (serialized SMILES in rank order),
    molecule_id, fold, novelty_class and is_natural_product_example. Duplicate or
    invalid guesses keep their submitted position exactly as in metric v14.
    """
    seen, details = set(), []
    for row in records:
        marker = (row["fold"], row["molecule_id"])
        if marker in seen:
            raise ValueError("Duplicate OOF query")
        seen.add(marker)
        truth = canonicalize_smiles_to_ik14(row["truth_smiles"])
        if not truth:
            raise ValueError("Invalid official ground-truth identity")
        rank = next((i for i, guess in enumerate(row["predictions"][:25], 1)
                     if canonicalize_smiles_to_ik14(guess) == truth), None)
        details.append({"fold": row["fold"], "molecule_id": row["molecule_id"],
                        "novelty_class": row["novelty_class"],
                        "is_natural_product_example": bool(row.get("is_natural_product_example")),
                        "rank": rank, "rr": 1 / rank if rank else 0.})
    if expected_molecules is not None and len(details) != expected_molecules:
        raise ValueError("Incomplete OOF molecule count")
    def summary(rows):
        return {"molecules": len(rows), "mrr_at_25": sum(r["rr"] for r in rows) / len(rows) if rows else None}
    return {"overall": summary(details),
            "by_class": {str(i): summary([r for r in details if r["novelty_class"] == i]) for i in (1, 2, 3)},
            "natural_products": summary([r for r in details if r["is_natural_product_example"]]), "details": details}
