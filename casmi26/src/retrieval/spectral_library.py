"""Mass-windowed MS/MS retrieval with bounded arrays and fold restrictions.

Entropy uses natural logarithms and the Li et al. intensity transform. Direct
matches get priority over shifted matches and no peak is reused. The peak
alignment is deterministic greedy sorted matching, not a global bipartite
maximum; this tradeoff makes dense library retrieval inexpensive.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, fields
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import polars as pl
from numba import njit

from src.data.spectra import clean_spectrum

LN4 = math.log(4.0)
MASS_WINDOW_POLICY = "max_base_ppm_and_triangulated_instrument_rounding_envelope;_analog_preserves_query_absolute_da"


@dataclass(frozen=True)
class SearchParams:
    mass_ppm: float = 15.0
    fragment_tolerance_da: float = 0.02
    fragment_tolerance_ppm: float = 10.0
    entropy_weight: float = 0.55
    neutral_loss_weight: float = 0.25
    cosine_weight: float = 0.20
    instrument_boost: float = 0.015
    adduct_boost: float = 0.02
    energy_boost: float = 0.01
    max_weight: float = 0.35
    top3_weight: float = 0.0
    quality_weighting: bool = True
    same_mode_only: bool = True
    max_parent_spectra_per_transform: int = 256
    max_mass_hypotheses: int = 3
    min_parent_score: float = 0.05
    query_top_k: int = 128

    def __post_init__(self):
        numeric = (self.mass_ppm, self.fragment_tolerance_da, self.fragment_tolerance_ppm,
                   self.entropy_weight, self.neutral_loss_weight, self.cosine_weight,
                   self.instrument_boost, self.adduct_boost, self.energy_boost,
                   self.max_weight, self.top3_weight, self.min_parent_score)
        if not all(np.isfinite(value) for value in numeric):
            raise ValueError("search parameters must be finite")
        if not np.isfinite(self.mass_ppm) or self.mass_ppm <= 0:
            raise ValueError("mass_ppm must be positive")
        if self.fragment_tolerance_da < 0 or self.fragment_tolerance_ppm < 0:
            raise ValueError("fragment tolerances must be nonnegative")
        if min(self.entropy_weight, self.neutral_loss_weight, self.cosine_weight) < 0:
            raise ValueError("similarity weights must be nonnegative")
        if self.entropy_weight + self.neutral_loss_weight + self.cosine_weight <= 0:
            raise ValueError("at least one similarity weight must be positive")
        if self.max_weight < 0 or self.top3_weight < 0 or self.max_weight + self.top3_weight > 1:
            raise ValueError("aggregation weights must be nonnegative and sum to <= 1")
        if self.max_parent_spectra_per_transform < 1 or self.max_mass_hypotheses < 1 or self.query_top_k < 1:
            raise ValueError("search limits must be positive")


def _params(value=None):
    if value is None:
        return SearchParams()
    if isinstance(value, SearchParams):
        return value
    names = {field.name for field in fields(SearchParams)}
    return SearchParams(**{key: val for key, val in dict(value).items() if key in names})


@njit(cache=True)
def _entropy_weights(probabilities):
    total = 0.0
    for value in probabilities:
        if value > 0 and np.isfinite(value):
            total += value
    result = np.zeros(len(probabilities), dtype=np.float64)
    if total <= 0:
        return result
    entropy = 0.0
    for i in range(len(probabilities)):
        value = probabilities[i] / total
        if value > 0:
            result[i] = value
            entropy -= value * np.log(value)
    if entropy < 3.0:
        exponent = 0.25 + 0.25 * entropy
        total = 0.0
        for i in range(len(result)):
            result[i] = result[i] ** exponent
            total += result[i]
        result /= total
    return result


def weighted_entropy_intensity(intensities):
    """Return dynamically smoothed, L1-normalized entropy intensities."""
    values = np.asarray(intensities, dtype=np.float64)
    if values.ndim != 1 or np.any(~np.isfinite(values)) or np.any(values < 0):
        raise ValueError("intensities must be a finite nonnegative vector")
    return _entropy_weights(values)


@njit(cache=True)
def _pair_entropy(a, b):
    if a <= 0 or b <= 0:
        return 0.0
    return ((a+b)*np.log(a+b) - a*np.log(a) - b*np.log(b)) / LN4


@njit(cache=True)
def _aligned_scores(qmz, qp, qw, rmz, rp, rw, tolerance_da, tolerance_ppm, shift):
    """Direct-first non-reusing entropy/cosine; optional shifted remainder."""
    used_q = np.zeros(len(qmz), dtype=np.bool_)
    used_r = np.zeros(len(rmz), dtype=np.bool_)
    entropy = 0.0
    cosine = 0.0
    i, j = 0, 0
    while i < len(qmz) and j < len(rmz):
        delta = qmz[i] - rmz[j]
        tolerance = max(tolerance_da, max(qmz[i], rmz[j]) * tolerance_ppm * 1e-6)
        if abs(delta) <= tolerance:
            entropy += _pair_entropy(qw[i], rw[j])
            cosine += np.sqrt(qp[i] * rp[j])
            used_q[i], used_r[j] = True, True
            i += 1
            j += 1
        elif delta < 0:
            i += 1
        else:
            j += 1
    if abs(shift) > 1e-9:
        i, j = 0, 0
        while i < len(qmz) and j < len(rmz):
            if used_q[i]:
                i += 1
                continue
            if used_r[j]:
                j += 1
                continue
            shifted = rmz[j] + shift
            delta = qmz[i] - shifted
            tolerance = max(tolerance_da, max(qmz[i], shifted) * tolerance_ppm * 1e-6)
            if abs(delta) <= tolerance:
                entropy += _pair_entropy(qw[i], rw[j])
                cosine += np.sqrt(qp[i] * rp[j])
                used_q[i], used_r[j] = True, True
                i += 1
                j += 1
            elif delta < 0:
                i += 1
            else:
                j += 1
    return min(1.0, max(0.0, entropy)), min(1.0, max(0.0, cosine))


@njit(cache=True)
def _neutral_loss_entropy(qmz, qp, qprecursor, rmz, rp, rprecursor, tolerance_da, tolerance_ppm):
    qn, rn = 0, 0
    for mass in qmz:
        if mass < qprecursor - 0.01:
            qn += 1
    for mass in rmz:
        if mass < rprecursor - 0.01:
            rn += 1
    if qn == 0 or rn == 0:
        return 0.0
    qloss = (qprecursor - qmz[:qn])[::-1].copy()
    rloss = (rprecursor - rmz[:rn])[::-1].copy()
    qprob = qp[:qn][::-1].copy()
    rprob = rp[:rn][::-1].copy()
    qprob /= np.sum(qprob)
    rprob /= np.sum(rprob)
    qw, rw = _entropy_weights(qprob), _entropy_weights(rprob)
    result, _ = _aligned_scores(qloss, qprob, qw, rloss, rprob, rw,
                                tolerance_da, tolerance_ppm, 0.0)
    return result


def _prepared_peaks(mzs, intensities):
    mz = np.asarray(mzs, dtype=np.float64)
    p = np.asarray(intensities, dtype=np.float64)
    if mz.ndim != 1 or p.ndim != 1 or mz.size != p.size:
        raise ValueError("aligned one-dimensional peak arrays required")
    good = np.isfinite(mz) & np.isfinite(p) & (mz > 0) & (p > 0)
    mz, p = mz[good], p[good]
    order = np.argsort(mz, kind="stable")
    mz, p = mz[order], p[order]
    if p.size:
        p /= p.sum()
    return mz, p, _entropy_weights(p)


def entropy_similarity(mz_a, intensity_a, mz_b, intensity_b, *, tolerance_da=0.02,
                       tolerance_ppm=10.0, weighted=True):
    a, ap, aw = _prepared_peaks(mz_a, intensity_a)
    b, bp, bw = _prepared_peaks(mz_b, intensity_b)
    return float(_aligned_scores(a, ap, aw if weighted else ap, b, bp,
                 bw if weighted else bp, tolerance_da, tolerance_ppm, 0.0)[0])


def sqrt_cosine_similarity(mz_a, intensity_a, mz_b, intensity_b, *, tolerance_da=0.02,
                           tolerance_ppm=10.0):
    a, ap, aw = _prepared_peaks(mz_a, intensity_a)
    b, bp, bw = _prepared_peaks(mz_b, intensity_b)
    return float(_aligned_scores(a, ap, aw, b, bp, bw, tolerance_da, tolerance_ppm, 0.0)[1])


def shifted_cosine_similarity(mz_a, intensity_a, mz_b, intensity_b, delta_mass, *,
                             tolerance_da=0.02, tolerance_ppm=10.0):
    a, ap, aw = _prepared_peaks(mz_a, intensity_a)
    b, bp, bw = _prepared_peaks(mz_b, intensity_b)
    return float(_aligned_scores(a, ap, aw, b, bp, bw, tolerance_da, tolerance_ppm, float(delta_mass))[1])


def modified_entropy_similarity(mz_a, intensity_a, mz_b, intensity_b, delta_mass, *,
                                tolerance_da=0.02, tolerance_ppm=10.0):
    a, ap, aw = _prepared_peaks(mz_a, intensity_a)
    b, bp, bw = _prepared_peaks(mz_b, intensity_b)
    return float(_aligned_scores(a, ap, aw, b, bp, bw, tolerance_da, tolerance_ppm, float(delta_mass))[0])


def neutral_loss_entropy_similarity(mz_a, intensity_a, precursor_a, mz_b, intensity_b, precursor_b,
                                    *, tolerance_da=0.02, tolerance_ppm=10.0):
    a, ap, _ = _prepared_peaks(mz_a, intensity_a)
    b, bp, _ = _prepared_peaks(mz_b, intensity_b)
    return float(_neutral_loss_entropy(a, ap, float(precursor_a), b, bp, float(precursor_b),
                                      tolerance_da, tolerance_ppm))


def _energy(value):
    if value is None:
        return float("nan")
    if isinstance(value, str):
        return float("nan")
    values = np.asarray(value if np.ndim(value) else [value], dtype=float)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if values.size else float("nan")


def _finite(value, default=0.0):
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _query_rows(spectra):
    if hasattr(spectra, "to_dicts"):
        return spectra.to_dicts()
    if hasattr(spectra, "to_dict"):
        return spectra.to_dict("records")
    return list(spectra)


def _queries(spectra, params):
    queries = []
    for row in _query_rows(spectra):
        try:
            cleaned = clean_spectrum(row.get("ms2_mzs"), row.get("ms2_normalized_intensities"),
                                     row.get("precursor_mz"), top_k=params.query_top_k)
            if not len(cleaned.mzs):
                continue
            mz, p, w = _prepared_peaks(cleaned.mzs, cleaned.intensities)
            # Deliberately enumerate observation fields; label-derived fields in
            # an accidentally over-wide caller frame cannot affect predictions.
            queries.append({"mz": mz, "p": p, "w": w,
                "precursor_mz": float(row["precursor_mz"]), "adduct": str(row.get("adduct", "")),
                "ionization_mode": str(row.get("ionization_mode", "")),
                "instrument_type": str(row.get("instrument_type", "")),
                "energy": _energy(row.get("collision_energy_ev")),
                "base_peak_intensity": max(0.0, _finite(row.get("base_peak_intensity"), 0.0))})
        except (TypeError, ValueError):
            continue
    return queries


def _hypotheses(rows, provided, params):
    if provided is None:
        from src.chemistry.mass_triangulation import triangulate_mass
        provided = triangulate_mass(rows, ppm_tolerance=params.mass_ppm)
    if isinstance(provided, dict):
        hypotheses = provided.get("mass_hypotheses", [provided])
    else:
        hypotheses = list(provided)
    result = []
    for hypothesis in hypotheses[:params.max_mass_hypotheses]:
        mass = _finite(hypothesis.get("neutral_mass"), 0)
        if mass > 0:
            result.append({"neutral_mass": mass,
                # Triangulation explicitly includes the measurement and decimal
                # rounding envelope. Capping that estimate at the base ppm can
                # discard physically consistent low-mass/rounded acquisitions.
                "ppm_window": max(params.mass_ppm, _finite(hypothesis.get("ppm_window"), params.mass_ppm)),
                "support_fraction": _finite(hypothesis.get("support_fraction"), 1.0),
                "window_policy": MASS_WINDOW_POLICY})
    return result


def _quality_weights(queries, enabled):
    values = np.asarray([q["base_peak_intensity"] for q in queries], dtype=float)
    if enabled and np.any(values > 0):
        positive = values[values > 0]
        values[values <= 0] = np.median(positive)
        values = np.clip(np.sqrt(values / np.median(positive)), 0.5, 2.0)
    else:
        values[:] = 1.0
    return values / values.sum() if values.size else values


def rescore_candidate(candidate, params=None):
    """Reweight cached per-query components without rerunning peak matching."""
    params = _params(params)
    rows = candidate.get("query_components", [])
    if not rows:
        return float(candidate.get("score", 0.0))
    weights = np.asarray(candidate.get("query_quality_weights", [1/len(rows)]*len(rows)))
    total = params.entropy_weight + params.neutral_loss_weight + params.cosine_weight
    scores = np.asarray([(params.entropy_weight*r["entropy"] + params.neutral_loss_weight*r["neutral_loss_entropy"]
                          + params.cosine_weight*r["sqrt_cosine"])/total
                         + params.instrument_boost*r["instrument_match"]
                         + params.adduct_boost*r["adduct_match"]
                         + params.energy_boost*r["energy_match"] for r in rows])
    mean = float(np.dot(scores, weights))
    best = float(np.max(scores))
    top3 = float(np.mean(np.sort(scores)[-3:]))
    return (1-params.max_weight-params.top3_weight)*mean + params.max_weight*best + params.top3_weight*top3


class SpectrumLibrary:
    """Read-only memory maps; reference masks are applied before any scoring.

    A boolean allowed-reference mask is in index order, not raw-row order. Use
    ``prepare_reference_mask`` once per fold. Integer arrays may also be passed;
    their identity is cached, so callers must not mutate them between searches.
    """
    def __init__(self, index_dir):
        self.index_dir = Path(index_dir)
        import json
        self.manifest = json.loads((self.index_dir / "manifest.json").read_text())
        self.metadata = pl.read_parquet(self.index_dir / "metadata.parquet")
        self.mz = np.load(self.index_dir / "mz.npy", mmap_mode="r")
        self.p = np.load(self.index_dir / "intensity.npy", mmap_mode="r")
        self.w = np.load(self.index_dir / "entropy_intensity.npy", mmap_mode="r")
        self.offsets = np.load(self.index_dir / "offsets.npy", mmap_mode="r")
        self.mass_order = np.load(self.index_dir / "mass_order.npy", mmap_mode="r")
        self.sorted_masses = np.load(self.index_dir / "sorted_masses.npy", mmap_mode="r")
        self.row_id_to_index = np.load(self.index_dir / "row_id_to_index.npy", mmap_mode="r")
        self._mask_cache = OrderedDict()
        self._row_ids = self.metadata["row_id"].to_numpy()
        if len(self.offsets) != self.metadata.height + 1 or len(self.mass_order) != self.metadata.height:
            raise ValueError("Index metadata/array dimensions disagree")
        if len(self.mz) != len(self.p) or len(self.p) != len(self.w) or int(self.offsets[-1]) != len(self.mz):
            raise ValueError("Index peak arrays disagree")

    def prepare_reference_mask(self, allowed_reference_ids=None):
        if allowed_reference_ids is None:
            return np.ones(self.metadata.height, dtype=bool)
        values = np.asarray(allowed_reference_ids)
        if values.ndim == 1 and values.size == 0:
            return np.zeros(self.metadata.height, dtype=bool)
        if values.dtype == bool:
            if len(values) != self.metadata.height:
                raise ValueError("Boolean reference mask must have index-spectrum length")
            return values
        if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
            raise ValueError("reference row IDs must be a one-dimensional integer array")
        if len(values) and (values.min() < 0 or values.max() >= len(self.row_id_to_index)):
            raise ValueError("reference row ID outside raw file")
        retained = self.row_id_to_index[values]
        result = np.zeros(self.metadata.height, dtype=bool)
        result[retained[retained >= 0]] = True
        return result

    def _mask(self, values):
        if values is None:
            return None
        array = np.asarray(values)
        if array.dtype == bool:
            return self.prepare_reference_mask(array)
        identity = id(values)
        if identity in self._mask_cache and self._mask_cache[identity][0] is values:
            return self._mask_cache[identity][1]
        result = self.prepare_reference_mask(array)
        self._mask_cache[identity] = (values, result)
        if len(self._mask_cache) > 2:
            self._mask_cache.popitem(last=False)
        return result

    def _window(self, mass, ppm, allowed_mask):
        delta = mass * ppm * 1e-6
        left = np.searchsorted(self.sorted_masses, mass-delta, side="left")
        right = np.searchsorted(self.sorted_masses, mass+delta, side="right")
        indexes = np.asarray(self.mass_order[left:right])
        return indexes if allowed_mask is None else indexes[allowed_mask[indexes]]

    def _reference(self, index):
        lo, hi = int(self.offsets[index]), int(self.offsets[index+1])
        return self.mz[lo:hi], self.p[lo:hi], self.w[lo:hi], self.metadata.row(int(index), named=True)

    def _score(self, query, index, params, delta=0.0, analog=False):
        mz, p, w, row = self._reference(index)
        if params.same_mode_only and query["ionization_mode"] and row.get("ionization_mode"):
            if query["ionization_mode"] != row["ionization_mode"]:
                return None
        entropy, cosine = _aligned_scores(query["mz"], query["p"], query["w"], mz, p, w,
            params.fragment_tolerance_da, params.fragment_tolerance_ppm, float(delta) if analog else 0.0)
        loss = _neutral_loss_entropy(query["mz"], query["p"], query["precursor_mz"], mz, p,
            float(row["precursor_mz"]), params.fragment_tolerance_da, params.fragment_tolerance_ppm)
        energy = _energy(row.get("collision_energy_ev"))
        energy_match = math.exp(-abs(query["energy"]-energy)/20) if math.isfinite(query["energy"]) and math.isfinite(energy) else 0.0
        return {"entropy": float(entropy), "neutral_loss_entropy": float(loss), "sqrt_cosine": float(cosine),
            "instrument_match": float(bool(query["instrument_type"]) and query["instrument_type"].lower() == str(row.get("instrument_type", "")).lower()),
            "adduct_match": float(bool(query["adduct"]) and query["adduct"] == str(row.get("adduct", ""))),
            "energy_match": float(energy_match)}

    def _candidates(self, rows, queries, hypotheses, allowed_mask, candidate_keys, params, transform=None):
        selected = set()
        delta = float(transform["delta_mass"]) if transform else 0.0
        for hypothesis in hypotheses:
            target_parent = hypothesis["neutral_mass"]-delta
            if target_parent <= 0:
                continue
            # A fixed transformation has no measurement error of its own. The
            # query's uncertainty in Da survives subtraction of delta_mass; its
            # relative ppm therefore changes when querying the parent mass.
            window_ppm = hypothesis["ppm_window"]
            if transform:
                window_ppm = max(params.mass_ppm, window_ppm * hypothesis["neutral_mass"] / target_parent)
            indexes = self._window(target_parent, window_ppm, allowed_mask)
            if transform and len(indexes) > params.max_parent_spectra_per_transform:
                masses = self.metadata[indexes.tolist()]["exact_neutral_mass"].to_numpy()
                order = np.argsort(np.abs(masses-target_parent), kind="stable")
                indexes = indexes[order[:params.max_parent_spectra_per_transform]]
            selected.update(int(i) for i in indexes)
        records = {}
        zero = {name: 0.0 for name in ("entropy", "neutral_loss_entropy", "sqrt_cosine", "instrument_match", "adduct_match", "energy_match")}
        for index in sorted(selected):
            row = self.metadata.row(index, named=True)
            key = row["tautomer_inchikey14"]
            if candidate_keys is not None and key not in candidate_keys:
                continue
            if key not in records:
                records[key] = {"normalized_smiles": row["normalized_smiles"], "tautomer_inchikey14": key,
                    "exact_neutral_mass": float(row["exact_neutral_mass"]), "reference_row_id": int(row["row_id"]),
                    "mass_window_policy": MASS_WINDOW_POLICY,
                    "query_components": [dict(zero) for _ in queries], "_mode_eligible": False}
            record = records[key]
            for position, query in enumerate(queries):
                score = self._score(query, index, params, delta, analog=bool(transform))
                if score is None:
                    continue
                # Componentwise maxima preserve every query's evidence and
                # permit subsequent coefficient tuning without peak rescoring.
                record["_mode_eligible"] = True
                current = record["query_components"][position]
                for name, value in score.items():
                    current[name] = max(current[name], value)
        quality = _quality_weights(queries, params.quality_weighting)
        output = []
        for record in records.values():
            if not record.pop("_mode_eligible"):
                continue
            record["query_quality_weights"] = quality.tolist()
            components = {name: float(np.dot([r[name] for r in record["query_components"]], quality)) for name in zero}
            per_query = [params.entropy_weight*r["entropy"] + params.neutral_loss_weight*r["neutral_loss_entropy"]
                         + params.cosine_weight*r["sqrt_cosine"] for r in record["query_components"]]
            components.update({"max_score": float(max(per_query)), "mean_score": float(np.mean(per_query)),
                               "top3_score": float(np.mean(sorted(per_query)[-3:]))})
            record["score"] = rescore_candidate(record, params)
            components["multi_score"] = record["score"]
            if transform:
                components["modified_entropy"] = components["entropy"]
                components["shifted_cosine"] = components["sqrt_cosine"]
                record["transform_id"] = transform["id"]
                record["delta_mass"] = delta
                record["target_neutral_mass"] = min(hypotheses,
                    key=lambda h: abs(h["neutral_mass"]-record["exact_neutral_mass"]-delta))["neutral_mass"]
            record["components"] = components
            record["method"] = "analog_parent" if transform else "exact_mass_spectral"
            output.append(record)
        return sorted(output, key=lambda record: (-record["score"], record["tautomer_inchikey14"]))

    def search(self, query_spectra, allowed_reference_ids=None, *, candidate_keys=None, params=None,
               mass_hypotheses=None, top_k=25, return_components=True):
        params = _params(params)
        rows = _query_rows(query_spectra)
        queries = _queries(rows, params)
        if not queries:
            return []
        hypotheses = _hypotheses(rows, mass_hypotheses, params)
        if not hypotheses:
            return []
        keys = None if candidate_keys is None else set(candidate_keys)
        result = self._candidates(rows, queries, hypotheses, self._mask(allowed_reference_ids), keys, params)
        if not return_components:
            for record in result:
                record.pop("query_components", None)
                record.pop("query_quality_weights", None)
        return result if top_k is None else result[:top_k]

    def search_analog_parents(self, query_spectra, allowed_reference_ids, transformations, *,
                             mass_hypotheses=None, params=None, top_k=32, candidate_keys=None):
        params = _params(params)
        rows = _query_rows(query_spectra)
        queries = _queries(rows, params)
        if not queries:
            return []
        hypotheses = _hypotheses(rows, mass_hypotheses, params)
        if not hypotheses:
            return []
        allowed = self._mask(allowed_reference_ids)
        keys = None if candidate_keys is None else set(candidate_keys)
        result = []
        for transform in transformations:
            transform = dict(transform) if isinstance(transform, dict) else vars(transform)
            delta = _finite(transform.get("delta_mass"), float("nan"))
            if not math.isfinite(delta) or abs(delta) < 1e-8:
                continue
            result.extend(self._candidates(rows, queries, hypotheses, allowed, keys, params, transform))
        result = [r for r in result if r["score"] >= params.min_parent_score]
        result.sort(key=lambda r: (-r["score"], r["tautomer_inchikey14"], r["transform_id"]))
        return result if top_k is None else result[:top_k]

    def nearest_mass_candidates(self, query_spectra, allowed_reference_ids=None, *, mass_hypotheses=None,
                                top_k=25, candidate_keys=None, params=None):
        """Real permitted structures as a labelled mass-only fallback, never dummy labels."""
        params = _params(params)
        rows = _query_rows(query_spectra)
        hypotheses = _hypotheses(rows, mass_hypotheses, params)
        if not hypotheses:
            return []
        allowed = self._mask(allowed_reference_ids)
        keys = None if candidate_keys is None else set(candidate_keys)
        result = {}
        for hypothesis in hypotheses:
            mass = hypothesis["neutral_mass"]
            middle = int(np.searchsorted(self.sorted_masses, mass))
            left, right = middle-1, middle
            # Expand in mass order until enough permitted unique structures
            # are found; disallowed reference rows never supply a prediction.
            while (left >= 0 or right < len(self.mass_order)) and len(result) < top_k:
                dl = abs(float(self.sorted_masses[left])-mass) if left >= 0 else float("inf")
                dr = abs(float(self.sorted_masses[right])-mass) if right < len(self.mass_order) else float("inf")
                position = left if dl <= dr else right
                if position == left:
                    left -= 1
                else:
                    right += 1
                index = int(self.mass_order[position])
                if allowed is not None and not allowed[index]:
                    continue
                row = self.metadata.row(index, named=True)
                key = row["tautomer_inchikey14"]
                if key in result or (keys is not None and key not in keys):
                    continue
                error = abs(float(row["exact_neutral_mass"])-mass)/mass*1e6
                result[key] = {"normalized_smiles": row["normalized_smiles"], "tautomer_inchikey14": key,
                    "exact_neutral_mass": float(row["exact_neutral_mass"]), "reference_row_id": int(row["row_id"]),
                    "score": 0.0, "mass_error_ppm": error, "method": "nearest_mass_fallback",
                    "components": {"mass_error_ppm": error}}
        return sorted(result.values(), key=lambda row: (row["mass_error_ppm"], row["tautomer_inchikey14"]))[:top_k]
