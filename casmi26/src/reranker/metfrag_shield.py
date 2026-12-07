"""Bounded, approximate bond-cleavage features; this is not the MetFrag engine.

Only one/two *non-aromatic heavy-atom* bonds are cut. Components keep their
original hydrogens, with an explicitly bounded -2..+2 neutral-H rearrangement.
No bond energy, reaction-path probability, or general gas-phase chemistry is
claimed. Cached catalogue rows are parsed once; official tautomer Canonicalize
is never called. Precursors use the project's electron-corrected adduct model.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
import hashlib
import itertools
import json
import math
import re
from typing import Mapping

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

from src.chemistry.adducts import (
    ELECTRON_MASS_DA, formula_monoisotopic_mass, neutral_mass_to_precursor_mz,
    parse_adduct, precursor_error_ppm, precursor_mz_to_neutral_mass,
)

FORMAT = "casmi26-bounded-metfrag-lite-v1"
HYDROGEN_MASS_DA = formula_monoisotopic_mass("H")
FEATURE_NAMES = (
    "metfrag_weighted_explained_intensity", "metfrag_top15_explained_fraction",
    "metfrag_neutral_loss_score", "metfrag_precursor_ppm_log_likelihood",
    "metfrag_precursor_ppm_mean", "metfrag_fragment_count", "metfrag_truncated",
    "metfrag_supported_spectra", "metfrag_ppm_available",
)
_TIMSTOF = re.compile(r"tims[\s_-]*tof", re.I)
_SHA = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class FragmentationConfig:
    max_broken_bonds: int = 2
    max_cut_sets: int = 512
    max_fragments: int = 2048
    max_atoms: int = 256
    max_fragment_charge: int = 3
    hydrogen_shifts: tuple = (-2, -1, 0, 1, 2)
    ppm: float = 10.0
    cache_entries: int = 4096
    use_numba: bool = True

    def __post_init__(self):
        if type(self.max_broken_bonds) is not int or self.max_broken_bonds not in (1, 2):
            raise ValueError("Only one or two bond cuts are supported")
        for name in ("max_cut_sets", "max_fragments", "max_atoms", "max_fragment_charge", "cache_entries"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(name + " must be a positive integer")
        if (not self.hydrogen_shifts or any(type(x) is not int or not -2 <= x <= 2 for x in self.hydrogen_shifts)
                or len(set(self.hydrogen_shifts)) != len(self.hydrogen_shifts)):
            raise ValueError("Hydrogen shifts must be unique integers in -2..+2")
        if not math.isfinite(self.ppm) or not 0 < self.ppm <= 100:
            raise ValueError("Fragment ppm tolerance must be finite in (0,100]")
        if type(self.use_numba) is not bool:
            raise ValueError("use_numba must be boolean")

    @property
    def signature(self):
        payload = {"format": FORMAT, "rdkit": rdBase.rdkitVersion, "config": asdict(self)}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _component_rows(offsets, neighbours, edge_ids, masses, hydrogens, charges, heavy, cuts):
    """CSR connectivity kernel, intentionally compatible with optional Numba."""
    n = len(masses)
    output = np.empty((len(cuts) * 3, 4), dtype=np.float64)
    written = 0
    for ci in range(len(cuts)):
        first, second = cuts[ci, 0], cuts[ci, 1]
        seen = np.zeros(n, dtype=np.uint8)
        stack = np.empty(n, dtype=np.int64)
        for start in range(n):
            if seen[start]:
                continue
            seen[start] = 1
            stack[0] = start
            size, count, h, q, nh, mass = 1, 0, 0, 0, 0, 0.0
            while size:
                size -= 1
                atom = stack[size]
                count += 1
                mass += masses[atom]
                h += hydrogens[atom]
                q += charges[atom]
                nh += heavy[atom]
                for index in range(offsets[atom], offsets[atom + 1]):
                    if edge_ids[index] == first or edge_ids[index] == second:
                        continue
                    target = neighbours[index]
                    if not seen[target]:
                        seen[target] = 1
                        stack[size] = target
                        size += 1
            # Ring opening by one cut stays connected: it is not a fragment.
            if count != n and nh:
                output[written, 0] = mass
                output[written, 1] = h
                output[written, 2] = q
                output[written, 3] = count
                written += 1
    return output[:written]


_COMPILED_ENUMERATOR = None


def _enumerate_rows(*args, use_numba):
    global _COMPILED_ENUMERATOR
    if use_numba:
        if _COMPILED_ENUMERATOR is None:
            try:
                from numba import njit
                _COMPILED_ENUMERATOR = njit(cache=True, nogil=True)(_component_rows)
            except ImportError:
                _COMPILED_ENUMERATOR = False
        if _COMPILED_ENUMERATOR:
            return _COMPILED_ENUMERATOR(*args), "numba"
    return _component_rows(*args), "python"


@dataclass(frozen=True)
class FragmentRecord:
    status: str
    neutral_mass: float
    rows: np.ndarray
    cut_sets_evaluated: int
    possible_cut_sets: int
    truncated: bool
    engine: str
    cache_key: str
    diagnostics: tuple = ()


class FragmentLibrary:
    """Bounded in-memory row-ID/SMILES/config cache; no persistent structure dump."""
    def __init__(self, config=None):
        self.config = config or FragmentationConfig()
        self._cache = OrderedDict()
        self.hits = self.misses = 0

    def prepare(self, smiles, *, catalog_row_id=None, catalogue_manifest_sha256=None):
        if catalog_row_id is not None:
            if isinstance(catalog_row_id, bool) or not isinstance(catalog_row_id, (int, np.integer)) or catalog_row_id < 0:
                raise ValueError("Catalogue row ID must be a nonnegative integer")
            if not isinstance(catalogue_manifest_sha256, str) or not _SHA.fullmatch(catalogue_manifest_sha256):
                raise ValueError("Row-ID fragment caching requires its catalogue manifest SHA")
        if catalog_row_id is not None:
            catalog_row_id = int(catalog_row_id)
        if catalogue_manifest_sha256 is not None and not _SHA.fullmatch(str(catalogue_manifest_sha256)):
            raise ValueError("Invalid catalogue manifest SHA")
        if not isinstance(smiles, str) or not smiles.strip():
            raise ValueError("Candidate SMILES must be a nonempty string")
        key = hashlib.sha256(json.dumps([self.config.signature, catalogue_manifest_sha256,
            catalog_row_id, smiles], separators=(",", ":")).encode()).hexdigest()
        if key in self._cache:
            self.hits += 1
            self._cache.move_to_end(key)
            return self._cache[key]
        self.misses += 1
        record = self._prepare_uncached(smiles, key)
        self._cache[key] = record
        if len(self._cache) > self.config.cache_entries:
            self._cache.popitem(last=False)
        return record

    def _prepare_uncached(self, smiles, key):
        config = self.config
        empty = np.empty((0, 4), dtype=np.float64)
        empty.setflags(write=False)
        def unavailable(status, diagnostic=()):
            return FragmentRecord(status, 0., empty, 0, 0, False, "none", key, diagnostic)
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            return unavailable("invalid_structure")
        if len(Chem.GetMolFrags(mol)) != 1:
            return unavailable("disconnected_structure")
        if Chem.GetFormalCharge(mol) != 0:
            return unavailable("nonneutral_candidate", ("Neutral catalogue mass is required",))
        if mol.GetNumAtoms() > config.max_atoms:
            return unavailable("atom_limit", ("Candidate was not silently partially fragmented",))
        table = Chem.GetPeriodicTable()
        masses, hydrogens, charges, heavy = [], [], [], []
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() == 0:
                return unavailable("unsupported_atom")
            isotope = atom.GetIsotope()
            atom_mass = (table.GetMassForIsotope(atom.GetAtomicNum(), isotope) if isotope
                         else table.GetMostCommonIsotopeMass(atom.GetAtomicNum()))
            if not math.isfinite(float(atom_mass)) or atom_mass <= 0:
                return unavailable("unsupported_isotope")
            h = int(atom.GetTotalNumHs(includeNeighbors=False))
            masses.append(float(atom_mass) + h * HYDROGEN_MASS_DA)
            # Explicit ordinary-H atoms, unlike D/T, may participate in H shifts.
            hydrogens.append(h + int(atom.GetAtomicNum() == 1 and isotope in (0, 1)))
            charges.append(atom.GetFormalCharge())
            heavy.append(int(atom.GetAtomicNum() > 1))
        n = mol.GetNumAtoms()
        adjacency = [[] for _ in range(n)]
        eligible = []
        for bond in mol.GetBonds():
            a, b, edge = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), bond.GetIdx()
            adjacency[a].append((b, edge)); adjacency[b].append((a, edge))
            if (not bond.GetIsAromatic() and mol.GetAtomWithIdx(a).GetAtomicNum() > 1
                    and mol.GetAtomWithIdx(b).GetAtomicNum() > 1):
                eligible.append(edge)
        possible = len(eligible)
        if config.max_broken_bonds == 2:
            possible += len(eligible) * (len(eligible) - 1) // 2
        selected = [(edge, -1) for edge in eligible[:config.max_cut_sets]]
        if config.max_broken_bonds == 2 and len(selected) < config.max_cut_sets:
            for pair in itertools.combinations(eligible, 2):
                selected.append(pair)
                if len(selected) >= config.max_cut_sets:
                    break
        offsets = np.asarray([0, *np.cumsum([len(row) for row in adjacency])], dtype=np.int64)
        neighbours = np.asarray([v for row in adjacency for v, _ in row], dtype=np.int64)
        edges = np.asarray([e for row in adjacency for _, e in row], dtype=np.int64)
        cuts = np.asarray(selected, dtype=np.int64).reshape(-1, 2)
        rows, engine = _enumerate_rows(offsets, neighbours, edges, np.asarray(masses),
            np.asarray(hydrogens, dtype=np.int64), np.asarray(charges, dtype=np.int64),
            np.asarray(heavy, dtype=np.int64), cuts, use_numba=config.use_numba)
        unique = {}
        for row in rows:
            marker = (round(float(row[0]), 10), int(row[1]), int(row[2]))
            unique.setdefault(marker, row)
        ordered = [unique[k] for k in sorted(unique)]
        truncated = len(selected) < possible or len(ordered) > config.max_fragments
        result = np.asarray(ordered[:config.max_fragments], dtype=np.float64).reshape(-1, 4)
        result.setflags(write=False)
        parent_mass = float(rdMolDescriptors.CalcExactMolWt(mol))
        if not math.isclose(sum(masses), parent_mass, abs_tol=1e-7):
            return unavailable("unsupported_mass_representation")
        return FragmentRecord("ok", parent_mass, result, len(selected), possible,
            truncated, engine, key)

    def report(self):
        return {"format": FORMAT, "config_sha256": self.config.signature,
            "rdkit_version": rdBase.rdkitVersion, "cache_entries": len(self._cache),
            "cache_hits": self.hits, "cache_misses": self.misses,
            "canonicalize_calls": 0, "complete_metfrag_implementation": False}


def _mode(adduct):
    return "positive" if parse_adduct(adduct).charge > 0 else "negative"


def _fragment_channels(adduct, max_charge):
    spec = parse_adduct(adduct)
    if spec.multiplier != 1:
        raise ValueError("Multimer fragmentation is not modelled")
    if abs(spec.charge) > max_charge:
        raise ValueError("Precursor charge exceeds the fragment charge limit")
    sign = "+" if spec.charge > 0 else "-"
    channels = []
    for magnitude in range(1, abs(spec.charge) + 1):
        operation = "+" if sign == "+" else "-"
        count = "" if magnitude == 1 else str(magnitude)
        suffix = "" if magnitude == 1 else str(magnitude)
        channels.append(parse_adduct(f"[M{operation}{count}H]{suffix}{sign}"))
    # Explicit metal/halide/ammonium retention hypotheses, not all solvent losses.
    for simple in ("[M]+", "[M]-", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M+Cl]-"):
        if spec == parse_adduct(simple) and spec not in channels:
            channels.append(spec)
    return spec, tuple(channels)


def fragment_ion_hypotheses(record, adduct, config=None):
    """Return sorted m/z and neutral-loss banks with exact ionic electron shifts.

    Intrinsically charged connected components retain their charge; neutral
    components use same-polarity proton/deprotonation and limited retained-adduct
    hypotheses. All permitted fragment charges are bounded by the precursor.
    """
    config = config or FragmentationConfig()
    spec, channels = _fragment_channels(adduct, config.max_fragment_charge)
    mzs, loss_channels = [], []
    for channel in channels:
        losses = []
        for mass, h, charge, _ in record.rows:
            if charge != 0:
                continue
            for shift in config.hydrogen_shifts:
                value = mass + shift * HYDROGEN_MASS_DA
                if h + shift < 0 or not 0 < value < record.neutral_mass:
                    continue
                ion = (value + channel.ionic_mass_delta) / abs(channel.charge)
                if ion > 0:
                    mzs.append(ion); losses.append(record.neutral_mass - value)
        loss_channels.append((abs(channel.charge), channel.ionic_mass_delta,
                              np.unique(np.asarray(losses, dtype=np.float64))))
    for charge in sorted(set(int(row[2]) for row in record.rows if row[2] != 0)):
        if (charge * spec.charge <= 0 or abs(charge) > abs(spec.charge)
                or abs(charge) > config.max_fragment_charge):
            continue
        losses = []
        for mass, h, q, _ in record.rows:
            if q != charge:
                continue
            for shift in config.hydrogen_shifts:
                value = mass + shift * HYDROGEN_MASS_DA
                if h + shift < 0 or not 0 < value < record.neutral_mass:
                    continue
                mzs.append((value - charge * ELECTRON_MASS_DA) / abs(charge))
                losses.append(record.neutral_mass - value)
        loss_channels.append((abs(charge), -charge * ELECTRON_MASS_DA,
                              np.unique(np.asarray(losses, dtype=np.float64))))
    return np.unique(np.asarray(mzs, dtype=np.float64)), tuple(loss_channels)


def _matches(observed, theoretical, ppm=None, absolute=None):
    if not len(theoretical):
        return np.zeros(len(observed), dtype=bool)
    indices = np.searchsorted(theoretical, observed)
    result = np.zeros(len(observed), dtype=bool)
    for position in (np.minimum(indices, len(theoretical) - 1), np.maximum(indices - 1, 0)):
        target = theoretical[position]
        tolerance = np.full(len(observed), absolute) if absolute is not None else np.abs(target) * ppm * 1e-6
        result |= np.abs(observed - target) <= tolerance + 1e-12
    return result


def _records(value):
    if hasattr(value, "to_dicts"):
        return value.to_dicts()
    if hasattr(value, "to_pylist"):
        return value.to_pylist()
    return list(value)


def _get(value, key, default=None):
    return value.get(key, default) if isinstance(value, Mapping) else getattr(value, key, default)


@dataclass(frozen=True)
class AsymmetricPPMModel:
    """Molecule-balanced two-piece Gaussian, fitted only on declared train rows."""
    location_ppm: float
    sigma_left_ppm: float
    sigma_right_ppm: float
    empirical_mean_ppm: float
    molecules: int
    excluded_folds: tuple
    purpose: str
    training_manifest_sha256: str
    training_keys_sha256: str
    by_polarity: dict
    diagnostics: dict

    def __post_init__(self):
        parameters = [self.location_ppm, self.sigma_left_ppm, self.sigma_right_ppm, self.empirical_mean_ppm]
        if (any(type(value) not in (int, float) or not math.isfinite(value) for value in parameters)
                or self.sigma_left_ppm <= 0 or self.sigma_right_ppm <= 0
                or type(self.molecules) is not int or self.molecules < 2
                or self.purpose not in {"cv", "production_all_clean"}
                or not _SHA.fullmatch(str(self.training_manifest_sha256))
                or not _SHA.fullmatch(str(self.training_keys_sha256))
                or (self.purpose == "cv" and not self.excluded_folds)
                or any(type(fold) is not int or fold not in range(5) for fold in self.excluded_folds)):
            raise ValueError("Invalid fitted PPM model or training provenance")
        for row in self.by_polarity.values():
            if (any(not math.isfinite(float(row[key])) for key in ("location_ppm", "sigma_left_ppm", "sigma_right_ppm"))
                    or row["sigma_left_ppm"] <= 0 or row["sigma_right_ppm"] <= 0):
                raise ValueError("Invalid polarity PPM calibration")

    @classmethod
    def from_report(cls, report, *, expected_training_manifest_sha256, required_excluded_folds=()):
        if (report.get("format") != "casmi26-train-only-asymmetric-ppm-v1"
                or report.get("training_manifest_sha256") != expected_training_manifest_sha256
                or not set(required_excluded_folds) <= set(report.get("excluded_folds", ()))):
            raise ValueError("PPM model artifact does not match the requested training context")
        fields = dict(report)
        fields.pop("format")
        fields["excluded_folds"] = tuple(fields["excluded_folds"])
        return cls(**fields)

    @classmethod
    def fit(cls, rows, *, allowed_training_keys, held_out_keys, excluded_folds,
            training_manifest_sha256, purpose="cv", min_molecules=8,
            sigma_floor_ppm=.25, max_abs_ppm=50.):
        allowed, held = set(allowed_training_keys), set(held_out_keys)
        excluded = tuple(sorted(set(excluded_folds)))
        if (not allowed or any(not isinstance(key, str) or not key for key in allowed | held)
                or allowed & held or not _SHA.fullmatch(str(training_manifest_sha256))
                or purpose not in {"cv", "production_all_clean"}):
            raise ValueError("Explicit disjoint training keys and a bound manifest are required")
        if purpose == "cv" and not excluded:
            raise ValueError("CV calibration requires explicit excluded folds")
        if (any(type(f) is not int or f not in range(5) for f in excluded)
                or type(min_molecules) is not int or min_molecules < 2
                or not math.isfinite(sigma_floor_ppm) or sigma_floor_ppm <= 0
                or not math.isfinite(max_abs_ppm) or max_abs_ppm <= 0):
            raise ValueError("Invalid calibration bounds")
        samples, rejected = {}, {"not_target_acquisition": 0, "unsupported_or_invalid_mass": 0, "outlier": 0}
        for row in _records(rows):
            key = _get(row, "tautomer_inchikey14", _get(row, "key"))
            fold = _get(row, "fold")
            if key not in allowed or key in held or fold in excluded:
                raise ValueError("Calibration rows violate training/held-out exclusions")
            if purpose == "cv" and (type(fold) is not int or fold not in range(5)):
                raise ValueError("Every CV calibration row needs its molecule fold")
            if (_get(row, "ingest_lib") != "enveda-np-examples"
                    or not _TIMSTOF.search(str(_get(row, "instrument_type", "")))):
                rejected["not_target_acquisition"] += 1
                continue
            try:
                adduct = _get(row, "adduct")
                error = float(precursor_error_ppm(_get(row, "precursor_mz"),
                    _get(row, "exact_neutral_mass", _get(row, "exact_mass")), adduct))
                polarity = _mode(adduct)
                if not math.isfinite(error):
                    raise ValueError("Nonfinite ppm")
            except (TypeError, ValueError):
                rejected["unsupported_or_invalid_mass"] += 1
                continue
            if abs(error) > max_abs_ppm:
                rejected["outlier"] += 1
                continue
            samples.setdefault((key, polarity), []).append(error)
        if len({key for key, _ in samples}) < min_molecules:
            raise ValueError("Insufficient distinct in-fold timsTOF NP calibration molecules")
        balanced = {marker: float(np.median(values)) for marker, values in samples.items()}
        def parameters(values):
            values = np.asarray(values, dtype=float)
            location = float(values.mean())
            residual = values - location
            left, right = residual[residual < 0], residual[residual >= 0]
            scale = lambda side: max(sigma_floor_ppm, float(np.sqrt(np.mean(side ** 2))) if len(side) else sigma_floor_ppm)
            return {"location_ppm": location, "sigma_left_ppm": scale(left), "sigma_right_ppm": scale(right),
                    "empirical_mean_ppm": location, "molecules": len(values)}
        by_molecule = {}
        for (key, _), value in balanced.items():
            by_molecule.setdefault(key, []).append(value)
        global_fit = parameters([float(np.mean(values)) for values in by_molecule.values()])
        by_polarity = {}
        for polarity in ("positive", "negative"):
            selected = [value for (_, p), value in balanced.items() if p == polarity]
            if len(selected) >= min_molecules:
                by_polarity[polarity] = parameters(selected)
        digest = hashlib.sha256("\n".join(sorted(allowed)).encode()).hexdigest()
        return cls(**{key: global_fit[key] for key in ("location_ppm", "sigma_left_ppm", "sigma_right_ppm", "empirical_mean_ppm")},
            molecules=len({key for key, _ in balanced}), excluded_folds=excluded, purpose=purpose,
            training_manifest_sha256=training_manifest_sha256, training_keys_sha256=digest,
            by_polarity=by_polarity, diagnostics={"accepted_spectra": sum(map(len, samples.values())),
                "molecule_polarity_observations": len(balanced), "rejected": rejected,
                "location_estimator": "mean of molecule-level means of polarity-specific median observed-minus-theoretical ppm",
                "fold_source": "explicit supplied train membership; no validation/test truth fitting"})

    def check_reporting_fold(self, reporting_fold):
        if self.purpose != "cv" or type(reporting_fold) is not int or reporting_fold not in self.excluded_folds:
            raise ValueError("PPM calibration did not exclude the reporting fold")

    def log_likelihood(self, ppm_error, *, adduct="[M+H]+", reporting_fold=None):
        if self.purpose == "cv" and reporting_fold is None:
            raise ValueError("CV PPM likelihood requires its explicit reporting fold")
        if reporting_fold is not None:
            self.check_reporting_fold(reporting_fold)
        parameters = self.by_polarity.get(_mode(adduct))
        if parameters is None:
            parameters = {"location_ppm": self.location_ppm, "sigma_left_ppm": self.sigma_left_ppm, "sigma_right_ppm": self.sigma_right_ppm}
        delta = float(ppm_error) - parameters["location_ppm"]
        if not math.isfinite(delta):
            raise ValueError("PPM error must be finite")
        scale = parameters["sigma_left_ppm"] if delta < 0 else parameters["sigma_right_ppm"]
        normalizer = math.sqrt(2 / math.pi) / (parameters["sigma_left_ppm"] + parameters["sigma_right_ppm"])
        return math.log(normalizer) - .5 * (delta / scale) ** 2

    def report(self):
        return {"format": "casmi26-train-only-asymmetric-ppm-v1", **asdict(self)}


class MetFragShield:
    def __init__(self, config=None):
        self.library = FragmentLibrary(config)
        self.config = self.library.config

    def score_candidates(self, candidates, spectra, *, limit=80, ppm_model=None,
            reporting_fold=None, catalogue_manifest_sha256=None):
        if type(limit) is not int or not 1 <= limit <= 80:
            raise ValueError("Fragmentation is bounded to at most the first 80 candidates")
        if ppm_model is not None:
            if ppm_model.purpose == "cv" and reporting_fold is None:
                raise ValueError("CV fragment features require the explicit reporting fold")
            if reporting_fold is not None:
                ppm_model.check_reporting_fold(reporting_fold)
        observed = _records(spectra)
        results = []
        for candidate in itertools.islice(candidates, limit):
            row_id = _get(candidate, "catalog_row_id")
            record = self.library.prepare(_get(candidate, "smiles"), catalog_row_id=row_id,
                catalogue_manifest_sha256=catalogue_manifest_sha256)
            expected_mass = _get(candidate, "exact_neutral_mass", _get(candidate, "exact_mass"))
            if expected_mass is not None and record.status == "ok":
                if not math.isfinite(float(expected_mass)) or not math.isclose(float(expected_mass), record.neutral_mass, abs_tol=1e-5):
                    raise ValueError("Catalogue and parsed candidate neutral mass disagree")
            values = {name: 0. for name in FEATURE_NAMES}
            values["metfrag_fragment_count"] = float(len(record.rows))
            values["metfrag_truncated"] = float(record.truncated)
            supported, empty, unsupported = 0, 0, 0
            explained, dominant, losses, ppm_errors, likelihoods = [], [], [], [], []
            ion_banks = {}  # Share each adduct bank across CE/replicate spectra.
            if record.status == "ok":
                for spectrum in observed:
                    # Precursor evidence remains available even if the fragment
                    # model does not support that adduct or its peaks are empty.
                    try:
                        precursor = float(_get(spectrum, "precursor_mz"))
                        adduct = _get(spectrum, "adduct")
                        spec = parse_adduct(adduct)
                        mode = str(_get(spectrum, "ionization_mode", "")).lower()
                        if ((mode in {"positive", "+", "pos"} and spec.charge < 0)
                                or (mode in {"negative", "-", "neg"} and spec.charge > 0)):
                            raise ValueError("Observed mode/adduct conflict")
                        if not math.isfinite(precursor) or precursor <= 0:
                            raise ValueError("Invalid precursor")
                        with np.errstate(over="ignore", invalid="ignore"):
                            neutral_observed = float(precursor_mz_to_neutral_mass(precursor, adduct))
                            error = float(precursor_error_ppm(precursor, record.neutral_mass, adduct))
                        if not math.isfinite(neutral_observed) or not math.isfinite(error):
                            raise ValueError("Invalid precursor neutral mass/error")
                        if ppm_model is not None and _TIMSTOF.search(str(_get(spectrum, "instrument_type", ""))):
                            likelihood = ppm_model.log_likelihood(error, adduct=adduct, reporting_fold=reporting_fold)
                            if not math.isfinite(likelihood):
                                raise ValueError("Nonfinite precursor log-likelihood")
                            likelihoods.append(likelihood)
                        ppm_errors.append(error)
                    except (TypeError, ValueError, OverflowError):
                        unsupported += 1
                        continue
                    try:
                        mz = np.asarray(_get(spectrum, "ms2_mzs"), dtype=float)
                        intensity = np.asarray(_get(spectrum, "ms2_normalized_intensities"), dtype=float)
                        if mz.ndim != 1 or intensity.ndim != 1 or mz.shape != intensity.shape:
                            raise ValueError("Invalid aligned spectrum")
                        good = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
                        mz, intensity = mz[good], intensity[good]
                        if spec not in ion_banks:
                            ion_banks[spec] = fragment_ion_hypotheses(record, adduct, self.config)
                        theory, loss_channels = ion_banks[spec]
                    except (TypeError, ValueError, OverflowError):
                        unsupported += 1
                        continue
                    supported += 1
                    if not len(mz):
                        empty += 1
                        continue
                    intensity = intensity / intensity.max()
                    hit = _matches(mz, theory, ppm=self.config.ppm)
                    explained.append(float(intensity[hit].sum() / intensity.sum()))
                    order = np.argsort(-intensity, kind="stable")[:15]
                    dominant.append(float(hit[order].mean()))
                    nl_hit = np.zeros(len(mz), dtype=bool)
                    for charge, ionic_delta, theoretical_losses in loss_channels:
                        observed_losses = neutral_observed - (mz * charge - ionic_delta)
                        nl_hit |= _matches(observed_losses, theoretical_losses,
                            absolute=self.config.ppm * record.neutral_mass * 1e-6)
                    losses.append(float(intensity[nl_hit].sum() / intensity.sum()))
            values.update(metfrag_weighted_explained_intensity=float(np.mean(explained)) if explained else 0.,
                metfrag_top15_explained_fraction=float(np.mean(dominant)) if dominant else 0.,
                metfrag_neutral_loss_score=float(np.mean(losses)) if losses else 0.,
                metfrag_precursor_ppm_log_likelihood=float(np.mean(likelihoods)) if likelihoods else 0.,
                metfrag_precursor_ppm_mean=float(np.mean(ppm_errors)) if ppm_errors else 0.,
                metfrag_supported_spectra=float(supported), metfrag_ppm_available=float(bool(likelihoods)))
            results.append({**values, "status": record.status,
                "diagnostics": {"cut_sets_evaluated": record.cut_sets_evaluated,
                    "possible_cut_sets": record.possible_cut_sets, "fragment_enumerator": record.engine,
                    "truncated": record.truncated, "empty_spectra": empty,
                    "unsupported_spectra": unsupported, "precursor_ppm_spectra": len(ppm_errors), "spectrum_aggregation": "equal weight per nonempty supported spectrum",
                    "neutral_loss_tolerance": "ppm relative to candidate parent neutral mass",
                    "fragment_mass_hypotheses": "original-H components; bounded hydrogen rearrangement and explicit ionic channels"}})
        return results
