"""Label-free neutral mass hypotheses from a molecule's precursor acquisitions.

For isotope offset k, adduct multiplier n and signed charge z, the model is
``m/z = (n*M + atomic_delta - z*electron_mass + k*C13_DELTA) / abs(z)``.
Thus a C13 substitution shifts m/z by C13_DELTA/abs(z), but shifts the inferred
monomer neutral mass by C13_DELTA/n. An unresolved isotope assignment is retained
as another hypothesis rather than reported as a certain monoisotopic mass.

The returned windows are conservative instrument/rounding tolerance envelopes,
not statistically calibrated confidence intervals. No molecular formula, true
mass, structure, or recorded precursor-error annotation is read as a feature.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from .adducts import parse_adduct, precursor_mz_to_neutral_mass


C13_MASS_DIFFERENCE_DA = 1.00335483507
OBSERVED_FIELDS = ("molecule_id", "precursor_mz", "adduct", "ionization_mode", "base_peak_intensity")
_POSITIVE = {"positive", "pos", "+", "+1", "1", "positive mode", "positive ion mode"}
_NEGATIVE = {"negative", "neg", "-", "-1", "negative mode", "negative ion mode"}


@dataclass(frozen=True)
class _Observation:
    index: int
    adduct: str
    mz: float
    multiplier: int
    charge: int
    neutral_mass: float
    half_width_da: float
    intensity: float | None


def _records(spectra: Any) -> list[Mapping[str, Any]]:
    # Project before conversion so even accidental DataFrame label columns are
    # not materialized by this module. Only the observed whitelist is consulted.
    if hasattr(spectra, "to_dicts") and hasattr(spectra, "columns"):
        return spectra.select([name for name in OBSERVED_FIELDS if name in spectra.columns]).to_dicts()
    if hasattr(spectra, "columns") and hasattr(spectra, "to_dict"):
        return spectra.loc[:, [name for name in OBSERVED_FIELDS if name in spectra.columns]].to_dict(orient="records")
    if isinstance(spectra, Mapping):
        return [spectra]
    if not isinstance(spectra, Iterable):
        raise TypeError("spectra must be records or a pandas/polars DataFrame")
    records = list(spectra)
    if any(not isinstance(row, Mapping) for row in records):
        raise TypeError("Each spectrum must be a mapping of observed fields")
    return records


def _positive_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values, kind="stable")
    selected = np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2, side="left")
    return float(values[order[selected]])


def triangulate_mass(
    spectra: Any,
    *,
    ppm_tolerance: float = 15.0,
    max_isotope_offset: int = 2,
    max_hypotheses: int = 8,
    mz_rounding_decimals: int | None = 4,
) -> dict[str, Any]:
    """Return robust neutral-mass alternatives for one molecule's 1--16 spectra.

    Inputs are records or a DataFrame with precursor_mz, adduct and explicit
    ionization_mode. base_peak_intensity is optional and provides only a bounded
    tie-breaking weight, never an acquisition precision estimate. Bad masses,
    unsupported adducts and mode/charge conflicts are rejected with diagnostics.
    molecule_id is optional, but mixing distinct IDs raises ValueError.

    ``mass_hypotheses`` contains the maximum-consensus isotope assignments, each
    with ``neutral_mass``, ``ppm_window``, ``mass_window_da`` ([low, high]), and
    supporting spectrum indices. Top-level neutral_mass is a ranking convenience;
    callers must search every returned hypothesis when ``ambiguous`` is true.
    No unsupported-adduct fallback or use of recorded ppm errors is performed.
    """
    if not math.isfinite(ppm_tolerance) or not 0 < ppm_tolerance < 10000:
        raise ValueError("ppm_tolerance must be finite and between 0 and 10000")
    if isinstance(max_isotope_offset, bool) or not isinstance(max_isotope_offset, int) or not 0 <= max_isotope_offset <= 8:
        raise ValueError("max_isotope_offset must be an integer between 0 and 8")
    if isinstance(max_hypotheses, bool) or not isinstance(max_hypotheses, int) or max_hypotheses < 1:
        raise ValueError("max_hypotheses must be a positive integer")
    if mz_rounding_decimals is not None and (
        isinstance(mz_rounding_decimals, bool) or not isinstance(mz_rounding_decimals, int)
        or not 0 <= mz_rounding_decimals <= 12
    ):
        raise ValueError("mz_rounding_decimals must be None or an integer between 0 and 12")
    records = _records(spectra)
    identifiers = {str(row.get("molecule_id")) for row in records if row.get("molecule_id") is not None}
    if len(identifiers) > 1:
        raise ValueError("triangulate_mass accepts spectra from only one molecule_id")
    observations: list[_Observation] = []
    issues: list[dict[str, Any]] = []
    rounding_mz = 0.0 if mz_rounding_decimals is None else 0.5 * 10.0 ** -mz_rounding_decimals
    for index, row in enumerate(records):
        mz = _positive_float(row.get("precursor_mz"))
        if mz is None:
            issues.append({"spectrum_index": index, "reason": "invalid_precursor_mz"})
            continue
        try:
            adduct = row.get("adduct")
            spec = parse_adduct(adduct)
            neutral_mass = precursor_mz_to_neutral_mass(mz, adduct)
        except (TypeError, ValueError):
            issues.append({"spectrum_index": index, "reason": "unsupported_adduct_or_nonpositive_mass"})
            continue
        mode = str(row.get("ionization_mode", "")).strip().lower()
        mode_sign = 1 if mode in _POSITIVE else -1 if mode in _NEGATIVE else 0
        if not mode_sign or mode_sign != (1 if spec.charge > 0 else -1):
            issues.append({"spectrum_index": index, "reason": "ionization_mode_adduct_charge_conflict"})
            continue
        observations.append(_Observation(
            index=index, adduct=adduct, mz=mz, multiplier=spec.multiplier, charge=spec.charge,
            neutral_mass=neutral_mass,
            half_width_da=max(mz * ppm_tolerance * 1e-6, rounding_mz) * abs(spec.charge) / spec.multiplier,
            intensity=_positive_float(row.get("base_peak_intensity")),
        ))

    result: dict[str, Any] = {
        "neutral_mass": None, "ppm_window": None, "mass_window_da": None,
        "mass_hypotheses": [], "ambiguous": False, "consistent": False,
        "valid_spectra": len(observations), "rejected_spectra": len(issues), "issues": issues,
        "multi_adduct_consistent": None, "outlier_indices": [],
        "window_kind": "instrument_and_rounding_tolerance_not_calibrated_probability",
        "c13_mass_difference_da": C13_MASS_DIFFERENCE_DA,
        "hypotheses_truncated": False,
    }
    if not observations:
        return result

    # Base peak intensities are not comparable across all acquisitions. Bound
    # their effect to [1, 2], and rank support count before this tie breaker.
    available_intensities = [obs.intensity for obs in observations if obs.intensity is not None]
    median_intensity = float(np.median(available_intensities)) if available_intensities else 1.0
    weights = np.array([
        1.0 if obs.intensity is None else 1.0 + min(math.log1p(obs.intensity / median_intensity) / math.log(10), 1.0)
        for obs in observations
    ])
    candidates: list[tuple[int, int, float, float]] = []
    for obs_index, obs in enumerate(observations):
        for isotope in range(max_isotope_offset + 1):
            mass = obs.neutral_mass - isotope * C13_MASS_DIFFERENCE_DA / obs.multiplier
            if mass > 0:
                candidates.append((obs_index, isotope, mass, obs.half_width_da))
    # At most 16*(k+1) intervals. Every distinct maximum overlap is represented
    # by an endpoint or the midpoint between consecutive endpoints, including
    # estimates at opposite edges of their allowed rounding intervals.
    boundaries = np.unique([edge for _, _, mass, width in candidates for edge in (mass - width, mass + width)])
    probes = np.concatenate((boundaries, (boundaries[:-1] + boundaries[1:]) / 2))
    groups: dict[tuple[tuple[int, int], ...], list[tuple[int, int, float, float]]] = {}
    epsilon = 1e-10
    for probe in probes:
        matched: dict[int, tuple[int, int, float, float]] = {}
        for candidate in candidates:
            obs_index, isotope, mass, width = candidate
            if abs(probe - mass) <= width + epsilon:
                previous = matched.get(obs_index)
                if previous is None or (abs(probe - mass), isotope) < (abs(probe - previous[2]), previous[1]):
                    matched[obs_index] = candidate
        if matched:
            signature = tuple(sorted((i, item[1]) for i, item in matched.items()))
            groups[signature] = list(matched.values())
    maximum_support = max(map(len, groups.values()))
    hypotheses = []
    for signature, group in groups.items():
        if len(group) != maximum_support:
            continue
        indices = np.array([item[0] for item in group], dtype=int)
        masses = np.array([item[2] for item in group])
        widths = np.array([item[3] for item in group])
        center = _weighted_median(masses, weights[indices])
        # Keep the robust center inside all supporting tolerance intervals.
        low_intersection = float(np.max(masses - widths))
        high_intersection = float(np.min(masses + widths))
        center = float(np.clip(center, low_intersection, high_intersection))
        # The wider envelope retains instrument uncertainty and decimal rounding
        # even if several measurements happen to agree exactly.
        half_width = max(center * ppm_tolerance * 1e-6, float(np.max(np.abs(masses - center) + widths)))
        offsets: list[int | None] = [None] * len(records)
        residuals: list[float | None] = [None] * len(records)
        adjustments = []
        for obs_index, isotope, mass, _ in group:
            obs = observations[obs_index]
            offsets[obs.index] = isotope
            residuals[obs.index] = (mass - center) / center * 1e6
            adjustments.append({
                "spectrum_index": obs.index, "isotope_offset": isotope,
                "mz_shift_da": isotope * C13_MASS_DIFFERENCE_DA / abs(obs.charge),
                "neutral_mass_shift_da": isotope * C13_MASS_DIFFERENCE_DA / obs.multiplier,
            })
        hypotheses.append({
            "neutral_mass": center, "ppm_window": half_width / center * 1e6,
            "mass_window_da": [max(0.0, center - half_width), center + half_width],
            "support_count": len(group), "support_fraction": len(group) / len(observations),
            "weighted_support": float(weights[indices].sum()),
            "support_indices": sorted(observations[i].index for i in indices),
            "adducts": sorted({observations[i].adduct for i in indices}),
            "isotope_offsets": offsets, "residual_ppm": residuals,
            "isotope_adjustments": adjustments,
            "isotope_offset_sum": sum(isotope for _, isotope in signature),
        })
    # A monoisotopic assignment is a ranking prior, not evidence eliminating
    # lower-mass alternatives; retain all equal-consensus assignments.
    hypotheses.sort(key=lambda item: (
        -item["support_count"], -item["weighted_support"], item["isotope_offset_sum"],
        max(abs(value) for value in item["residual_ppm"] if value is not None),
        -item["neutral_mass"],
    ))
    result["hypotheses_truncated"] = len(hypotheses) > max_hypotheses
    result["ambiguous"] = len(hypotheses) > 1
    result["mass_hypotheses"] = hypotheses[:max_hypotheses]
    primary = hypotheses[0]
    for name in ("neutral_mass", "ppm_window", "mass_window_da"):
        result[name] = primary[name]
    result["consistent"] = maximum_support == len(observations)
    result["outlier_indices"] = [obs.index for obs in observations if obs.index not in primary["support_indices"]]
    if len({obs.adduct for obs in observations}) > 1:
        result["multi_adduct_consistent"] = len(primary["adducts"]) > 1 and result["consistent"]
    return result
