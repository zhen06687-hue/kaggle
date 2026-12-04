"""Observed-only molecular-formula ranking features.

The fragment feature is a deliberately limited neutral-subformula approximation:
for explicitly observed singly charged monomer [M+H]+ / [M-H]- spectra, subtract
the known ionic mass shift from each selected peak and search neutral closed-shell
subformulas within the candidate's atom counts. It does not model rearrangements,
radical ions, charge migration, multiply charged ions or general adduct losses.
Unexplained peaks therefore do not establish that a candidate is incorrect.

Only the highest-intensity positive peaks (at most ``explain_top_peaks`` from each
supported spectrum) enter the feature. The returned explanation fraction is
count-weighted over those selected peaks; diagnostics also report an intensity-
weighted fraction. Neither fraction is a claim of complete fragment recall.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from ..chemistry.adducts import parse_adduct, precursor_error_ppm
from .formula_net import (ELEMENTS, FormulaCandidate, enumerate_formulas,
                          formula_feature_vector)

_SUPPORTED_FRAGMENT_ADDUCTS = frozenset({"[M+H]+", "[M-H]-"})


def _positive_int(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _observed_peaks(row: Mapping) -> tuple[np.ndarray, np.ndarray]:
    # These explicit aliases cover raw official spectra and observed-only cache
    # rows. No structure, label, molecular formula or stored neutral mass is read.
    mz_key = "ms2_mzs" if "ms2_mzs" in row else "mz"
    intensity_key = ("ms2_normalized_intensities" if "ms2_normalized_intensities" in row
                     else "intensity")
    mz = np.asarray(row.get(mz_key, []), dtype=np.float64)
    intensity = np.asarray(row.get(intensity_key, []), dtype=np.float64)
    if mz.ndim != 1 or intensity.ndim != 1 or mz.shape != intensity.shape:
        raise ValueError("Observed m/z and intensity must be equal-length vectors")
    if not np.isfinite(mz).all() or np.any(mz <= 0):
        raise ValueError("Observed peak m/z must be finite and positive")
    if not np.isfinite(intensity).all() or np.any(intensity < 0):
        raise ValueError("Observed peak intensity must be finite and nonnegative")
    return mz, intensity


def observed_formula_feature_details(
    candidate: FormulaCandidate,
    neutral_mass: float,
    observed_spectra: Sequence[Mapping],
    *,
    explain_top_peaks: int = 10,
    fragment_ppm: float = 15.,
    max_fragment_states: int = 100_000,
) -> tuple[np.ndarray, dict]:
    """Return sixteen formula features and explicit approximation diagnostics.

    ``candidate`` is one proposed formula and ``neutral_mass`` must be inferred
    from observed precursor/adduct evidence. Spectrum rows contribute ONLY their
    observed ``precursor_mz``, ``adduct`` and peak arrays (``ms2_mzs`` /
    ``ms2_normalized_intensities`` or explicit ``mz`` / ``intensity`` aliases).
    Added truth/SMILES/formula/mass fields have no effect.

    Precursor ppm errors use the existing chemistry.adducts arithmetic for any
    supported parsed adduct. Fragment explanation is restricted to the two
    adducts above; missing/unsupported adducts contribute no fragment denominator
    and are counted in diagnostics. A zero feature when ``fragment_spectra=0``
    means unavailable evidence, not an exhaustive failed explanation.

    Exact subformula searches are bounded by the candidate's element counts and
    ``max_fragment_states`` PER SELECTED PEAK. EnumerationBudgetExceeded is
    intentionally propagated; incomplete searches never become unexplained zero.
    """
    explain_top_peaks = _positive_int(explain_top_peaks, "explain_top_peaks")
    max_fragment_states = _positive_int(max_fragment_states, "max_fragment_states")
    if not math.isfinite(float(neutral_mass)) or neutral_mass <= 0:
        raise ValueError("neutral_mass must be finite and positive")
    if not math.isfinite(float(fragment_ppm)) or not 0 <= fragment_ppm <= 100_000:
        raise ValueError("fragment_ppm must be finite and in [0,100000]")
    if not isinstance(observed_spectra, Sequence):
        raise TypeError("observed_spectra must be a sequence of mappings")
    if (len(candidate.counts) != len(ELEMENTS) or
            any(isinstance(v, (bool, np.bool_)) or int(v) != v or v < 0
                for v in candidate.counts) or
            not math.isfinite(candidate.exact_mass) or candidate.exact_mass <= 0):
        raise ValueError("Candidate must have valid atom counts and positive exact mass")
    caps = {element: int(n) for element, n in zip(ELEMENTS, candidate.counts)}
    diagnostics = {
        "spectra": len(observed_spectra), "precursor_ppm_spectra": 0,
        "fragment_spectra": 0, "unsupported_fragment_adduct_spectra": 0,
        "missing_or_invalid_adduct_spectra": 0, "missing_precursor_spectra": 0,
        "selected_peaks": 0, "explained_peaks": 0,
        "nonpositive_neutral_fragment_peaks": 0, "over_parent_mass_peaks": 0,
        "explanation_rate": 0., "intensity_weighted_explanation_rate": 0.,
        "selected_intensity": 0., "explained_intensity": 0.,
        "explain_top_peaks": explain_top_peaks, "fragment_ppm": float(fragment_ppm),
        "max_fragment_states_per_peak": max_fragment_states,
        "neutral_fragment_approximation": True, "complete_fragment_recall": False,
        "explanation_weighting": "selected_peak_count",
    }
    ppm_errors: list[float] = []
    selected_intensities: list[float] = []
    explained_intensities: list[float] = []
    # Exact repeats may occur across collision energies. Reuse only an identical
    # observed float mass; no rounding of peaks or approximated formula matching.
    explained_by_mass: dict[float, bool] = {}
    for row in observed_spectra:
        if not isinstance(row, Mapping):
            raise TypeError("Each observed spectrum must be a mapping")
        mz, intensity = _observed_peaks(row)
        precursor = row.get("precursor_mz")
        if precursor is None:
            diagnostics["missing_precursor_spectra"] += 1
        else:
            precursor = float(precursor)
            if not math.isfinite(precursor) or precursor <= 0:
                raise ValueError("Observed precursor m/z must be finite and positive")
        adduct = row.get("adduct")
        compact = adduct.replace(" ", "") if isinstance(adduct, str) else None
        try:
            spec = parse_adduct(adduct)
        except (TypeError, ValueError):
            spec = None
            diagnostics["missing_or_invalid_adduct_spectra"] += 1
        if spec is not None and precursor is not None:
            ppm_errors.append(float(precursor_error_ppm(precursor, candidate.exact_mass, adduct)))
            diagnostics["precursor_ppm_spectra"] += 1
        if compact not in _SUPPORTED_FRAGMENT_ADDUCTS or spec is None:
            diagnostics["unsupported_fragment_adduct_spectra"] += 1
            continue
        diagnostics["fragment_spectra"] += 1
        positive = np.flatnonzero(intensity > 0)
        # Stable ordering makes equal-intensity selection reproducible.
        selected = positive[np.argsort(-intensity[positive], kind="stable")[:explain_top_peaks]]
        for index in selected:
            diagnostics["selected_peaks"] += 1
            weight = float(intensity[index])
            selected_intensities.append(weight)
            fragment_mass = float(mz[index] - spec.ionic_mass_delta)
            if fragment_mass <= 0:
                diagnostics["nonpositive_neutral_fragment_peaks"] += 1
                continue
            # No subformula can be heavier than its complete parent. This exact
            # bound avoids unsupported >1500Da enumeration on impossible noise.
            if fragment_mass * (1 - fragment_ppm * 1e-6) > candidate.exact_mass + 1e-9:
                diagnostics["over_parent_mass_peaks"] += 1
                continue
            if fragment_mass not in explained_by_mass:
                matches = enumerate_formulas(fragment_mass, ppm=fragment_ppm,
                                             max_counts=caps, max_states=max_fragment_states)
                explained_by_mass[fragment_mass] = bool(matches)
            if explained_by_mass[fragment_mass]:
                diagnostics["explained_peaks"] += 1
                explained_intensities.append(weight)
    selected_count = diagnostics["selected_peaks"]
    rate = diagnostics["explained_peaks"] / selected_count if selected_count else 0.
    # Scale before accumulation to keep a finite ratio even when several very
    # large but finite acquisition intensities would overflow their raw sum.
    intensity_scale = max(selected_intensities, default=0.)
    scaled_selected = math.fsum(w / intensity_scale for w in selected_intensities) if intensity_scale else 0.
    scaled_explained = math.fsum(w / intensity_scale for w in explained_intensities) if intensity_scale else 0.
    diagnostics["explanation_rate"] = rate
    diagnostics["intensity_weighted_explanation_rate"] = (
        scaled_explained / scaled_selected if scaled_selected else 0.)
    # Diagnostics express scaled totals explicitly to avoid nonfinite JSON.
    diagnostics["intensity_scale"] = intensity_scale
    diagnostics["selected_intensity"] = scaled_selected
    diagnostics["explained_intensity"] = scaled_explained
    diagnostics["intensity_totals_are_scaled"] = True
    features = formula_feature_vector(candidate, neutral_mass, rate, ppm_errors)
    return features, diagnostics


def observed_formula_features(
    candidate: FormulaCandidate,
    neutral_mass: float,
    observed_spectra: Sequence[Mapping],
    *,
    explain_top_peaks: int = 10,
    fragment_ppm: float = 15.,
    max_fragment_states: int = 100_000,
) -> np.ndarray:
    """Convenience feature-only wrapper; use details to audit unavailable evidence."""
    features, _ = observed_formula_feature_details(
        candidate, neutral_mass, observed_spectra, explain_top_peaks=explain_top_peaks,
        fragment_ppm=fragment_ppm, max_fragment_states=max_fragment_states)
    return features


def observed_formula_features_batch(
    candidates: Sequence[FormulaCandidate],
    neutral_masses: Sequence[float],
    observed_spectra: Sequence[Mapping],
    *,
    explain_top_peaks: int = 10,
    fragment_ppm: float = 15.,
    max_fragment_states: int = 100_000,
) -> tuple[np.ndarray, dict]:
    """Compute the same sixteen features for many candidate parents efficiently.

    Peak selection and explicit adduct handling match the single-parent helper.
    Each unique observed neutral fragment mass is enumerated ONCE under the
    componentwise maximum atom caps of all proposed parents. A fragment explains
    a parent only if its complete count vector fits that parent's caps and the
    single-parent mass bound also passes. Count-vector comparisons are chunked;
    the temporary dominance matrix is bounded by 128 parents x 256 fragments.

    If broader union caps exhaust the enumeration budget, retry the existing
    per-parent helper. Thus an expensive union never incorrectly turns a feasible
    narrow search into failed or missing evidence. Any individual budget failure
    still propagates. No partial feature matrix is returned on failure.

    ``neutral_masses`` supplies one observed mass hypothesis per parent. The
    returned diagnostics summarize the batch rather than storing a large JSON
    object for every candidate. Empty batches return shape (0, 16).
    """
    from .formula_net import EnumerationBudgetExceeded, FORMULA_FEATURE_DIM

    explain_top_peaks = _positive_int(explain_top_peaks, "explain_top_peaks")
    max_fragment_states = _positive_int(max_fragment_states, "max_fragment_states")
    if not math.isfinite(float(fragment_ppm)) or not 0 <= fragment_ppm <= 100_000:
        raise ValueError("fragment_ppm must be finite and in [0,100000]")
    if not isinstance(candidates, Sequence) or not isinstance(observed_spectra, Sequence):
        raise TypeError("candidates and observed_spectra must be sequences")
    masses = np.asarray(neutral_masses, dtype=np.float64)
    if masses.shape != (len(candidates),) or not np.isfinite(masses).all() or np.any(masses <= 0):
        raise ValueError("neutral_masses must contain one finite positive mass per candidate")
    caps_rows = []
    parent_masses = []
    for candidate in candidates:
        if (len(candidate.counts) != len(ELEMENTS) or
                any(isinstance(v, (bool, np.bool_)) or int(v) != v or v < 0
                    for v in candidate.counts) or
                not math.isfinite(candidate.exact_mass) or candidate.exact_mass <= 0):
            raise ValueError("Candidate must have valid atom counts and positive exact mass")
        caps_rows.append(candidate.counts)
        parent_masses.append(candidate.exact_mass)
    summary = {
        "mode": "union_subformula_search", "candidates": len(candidates),
        "spectra": len(observed_spectra), "precursor_ppm_spectra": 0,
        "fragment_spectra": 0, "unsupported_fragment_adduct_spectra": 0,
        "missing_or_invalid_adduct_spectra": 0, "missing_precursor_spectra": 0,
        "selected_peaks": 0, "unique_neutral_fragment_masses": 0,
        "union_fragment_searches": 0, "union_budget_failures": 0,
        "per_candidate_fallbacks": 0, "explained_peak_parent_pairs": 0,
        "selected_peak_parent_pairs": 0, "explanation_feature_sum": 0.,
        "explain_top_peaks": explain_top_peaks, "fragment_ppm": float(fragment_ppm),
        "max_fragment_states_per_peak": max_fragment_states,
        "matching_parent_chunk": 128, "matching_fragment_chunk": 256,
        "neutral_fragment_approximation": True, "complete_fragment_recall": False,
        "explanation_weighting": "selected_peak_count",
    }
    if not candidates:
        return np.empty((0, FORMULA_FEATURE_DIM), dtype=np.float32), summary
    parent_caps = np.asarray(caps_rows, dtype=np.int64)
    parent_masses_array = np.asarray(parent_masses, dtype=np.float64)
    union_caps = dict(zip(ELEMENTS, parent_caps.max(axis=0).tolist()))
    precursor_observations: list[tuple[float, str]] = []
    # Dictionary values count repeated selected masses across spectra. Store
    # masses and counts only; do not retain every fragment formula for every peak.
    fragment_multiplicity: dict[float, int] = {}
    for row in observed_spectra:
        if not isinstance(row, Mapping):
            raise TypeError("Each observed spectrum must be a mapping")
        mz, intensity = _observed_peaks(row)
        precursor = row.get("precursor_mz")
        if precursor is None:
            summary["missing_precursor_spectra"] += 1
        else:
            precursor = float(precursor)
            if not math.isfinite(precursor) or precursor <= 0:
                raise ValueError("Observed precursor m/z must be finite and positive")
        adduct = row.get("adduct")
        compact = adduct.replace(" ", "") if isinstance(adduct, str) else None
        try:
            spec = parse_adduct(adduct)
        except (TypeError, ValueError):
            spec = None
            summary["missing_or_invalid_adduct_spectra"] += 1
        if spec is not None and precursor is not None:
            precursor_observations.append((precursor, adduct))
            summary["precursor_ppm_spectra"] += 1
        if compact not in _SUPPORTED_FRAGMENT_ADDUCTS or spec is None:
            summary["unsupported_fragment_adduct_spectra"] += 1
            continue
        summary["fragment_spectra"] += 1
        positive = np.flatnonzero(intensity > 0)
        selected = positive[np.argsort(-intensity[positive], kind="stable")[:explain_top_peaks]]
        summary["selected_peaks"] += len(selected)
        for index in selected:
            fragment_mass = float(mz[index] - spec.ionic_mass_delta)
            if fragment_mass > 0:
                fragment_multiplicity[fragment_mass] = fragment_multiplicity.get(fragment_mass, 0) + 1
    summary["unique_neutral_fragment_masses"] = len(fragment_multiplicity)
    summary["selected_peak_parent_pairs"] = summary["selected_peaks"] * len(candidates)
    explained_counts = np.zeros(len(candidates), dtype=np.int64)
    try:
        for fragment_mass, multiplicity in fragment_multiplicity.items():
            eligible = (fragment_mass * (1 - fragment_ppm * 1e-6)
                        <= parent_masses_array + 1e-9)
            if not eligible.any():
                continue
            summary["union_fragment_searches"] += 1
            fragments = enumerate_formulas(fragment_mass, ppm=fragment_ppm,
                                           max_counts=union_caps,
                                           max_states=max_fragment_states)
            if not fragments:
                continue
            fragment_counts = np.asarray([fragment.counts for fragment in fragments], dtype=np.int64)
            matched = np.zeros(len(candidates), dtype=bool)
            for start in range(0, len(candidates), summary["matching_parent_chunk"]):
                stop = min(start + summary["matching_parent_chunk"], len(candidates))
                possible_parents = eligible[start:stop]
                if not possible_parents.any():
                    continue
                parent_chunk = parent_caps[start:stop]
                found = np.zeros(stop - start, dtype=bool)
                for frag_start in range(0, len(fragments), summary["matching_fragment_chunk"]):
                    chunk = fragment_counts[frag_start:frag_start + summary["matching_fragment_chunk"]]
                    found |= (chunk[None, :, :] <= parent_chunk[:, None, :]).all(axis=2).any(axis=1)
                    if np.all(found | ~possible_parents):
                        break
                matched[start:stop] = found & possible_parents
            explained_counts += matched.astype(np.int64) * multiplicity
    except EnumerationBudgetExceeded:
        # A union can be much broader than any physically proposed parent. Retry
        # each original search rather than treating a union budget as evidence.
        summary["mode"] = "per_candidate_fallback"
        summary["union_budget_failures"] += 1
        summary["per_candidate_fallbacks"] = len(candidates)
        output = np.empty((len(candidates), FORMULA_FEATURE_DIM), dtype=np.float32)
        explained_total = 0
        for index, candidate in enumerate(candidates):
            output[index], details = observed_formula_feature_details(
                candidate, float(masses[index]), observed_spectra,
                explain_top_peaks=explain_top_peaks, fragment_ppm=fragment_ppm,
                max_fragment_states=max_fragment_states)
            explained_total += details["explained_peaks"]
        summary["explained_peak_parent_pairs"] = explained_total
        summary["explanation_feature_sum"] = float(output[:, 14].astype(np.float64).sum())
        return output, summary
    output = np.empty((len(candidates), FORMULA_FEATURE_DIM), dtype=np.float32)
    denominator = summary["selected_peaks"]
    for index, candidate in enumerate(candidates):
        ppm_errors = [float(precursor_error_ppm(precursor, candidate.exact_mass, adduct))
                      for precursor, adduct in precursor_observations]
        rate = int(explained_counts[index]) / denominator if denominator else 0.
        output[index] = formula_feature_vector(candidate, float(masses[index]), rate, ppm_errors)
    summary["explained_peak_parent_pairs"] = int(explained_counts.sum())
    summary["explanation_feature_sum"] = float(output[:, 14].astype(np.float64).sum())
    return output, summary
