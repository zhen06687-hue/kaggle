"""Monoisotopic adduct arithmetic, including the mass of removed/added electrons.

Formula terms are neutral atomic masses. For signed charge z the ionic shift is
``sum(atomic terms) - z * electron_mass``; m/z also divides by abs(z). This avoids
mixing neutral Na/Cl masses with ionic proton or chloride masses.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re

import numpy as np
from rdkit import Chem

ELECTRON_MASS_DA = 0.000548579909065
# Named neutral solvent/addition aliases seen in common open spectral libraries.
FORMULA_ALIASES = {"ACN": "C2H3N", "MeOH": "CH4O", "FA": "CH2O2", "HAc": "C2H4O2", "DMSO": "C2H6OS"}
TEST_ADDUCTS = (
    "[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+",
    "[M+K]+", "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-",
)
_ADDUCT = re.compile(r"^\[(\d*)M((?:[+-][^\[\]]+)*)\](\d*)([+-])$")
_TERM = re.compile(r"([+-])(\d*)([A-Za-z][A-Za-z0-9]*)")
_ATOM = re.compile(r"([A-Z][a-z]?)(\d*)")


@dataclass(frozen=True)
class AdductSpec:
    multiplier: int
    charge: int
    atomic_mass_delta: float

    @property
    def ionic_mass_delta(self) -> float:
        return self.atomic_mass_delta - self.charge * ELECTRON_MASS_DA


def formula_monoisotopic_mass(formula: str) -> float:
    formula = FORMULA_ALIASES.get(formula, formula)
    table = Chem.GetPeriodicTable()
    mass = 0.0
    consumed = ""
    for match in _ATOM.finditer(formula):
        consumed += match.group(0)
        symbol, count = match.groups()
        try:
            atomic_number = table.GetAtomicNumber(symbol)
        except RuntimeError as exc:
            raise ValueError(f"Unsupported element in formula {formula!r}") from exc
        if atomic_number <= 0 or int(count or 1) <= 0:
            raise ValueError(f"Invalid formula {formula!r}")
        mass += table.GetMostCommonIsotopeMass(atomic_number) * int(count or 1)
    if not consumed or consumed != formula:
        raise ValueError(f"Unsupported formula {formula!r}")
    return float(mass)


@lru_cache(maxsize=1024)
def parse_adduct(adduct: str) -> AdductSpec:
    if not isinstance(adduct, str):
        raise ValueError("adduct must be a string")
    compact = adduct.replace(" ", "")
    match = _ADDUCT.fullmatch(compact)
    if match is None:
        raise ValueError(f"Unsupported adduct: {adduct!r}")
    multiplier, terms, charge_magnitude, sign = match.groups()
    multiplier = int(multiplier or 1)
    charge = int(charge_magnitude or 1) * (1 if sign == "+" else -1)
    if multiplier < 1 or charge == 0:
        raise ValueError(f"Invalid adduct: {adduct!r}")
    delta = 0.0
    consumed = ""
    for term in _TERM.finditer(terms):
        consumed += term.group(0)
        operation, amount, formula = term.groups()
        amount = int(amount or 1)
        if amount < 1:
            raise ValueError(f"Invalid adduct coefficient: {adduct!r}")
        delta += (1 if operation == "+" else -1) * amount * formula_monoisotopic_mass(formula)
    if consumed != terms:
        raise ValueError(f"Unsupported adduct terms: {adduct!r}")
    return AdductSpec(multiplier, charge, delta)


def _positive_finite(value, label):
    array = np.asarray(value, dtype=np.float64)
    if np.any(~np.isfinite(array)) or np.any(array <= 0):
        raise ValueError(f"{label} must contain finite positive values")
    return array


def _scalar_or_array(array):
    return float(array) if np.ndim(array) == 0 else array


def precursor_mz_to_neutral_mass(precursor_mz, adduct: str):
    spec = parse_adduct(adduct)
    mz = _positive_finite(precursor_mz, "precursor_mz")
    neutral = (mz * abs(spec.charge) - spec.ionic_mass_delta) / spec.multiplier
    if np.any(neutral <= 0):
        raise ValueError("adduct implies a nonpositive neutral mass")
    return _scalar_or_array(neutral)


def neutral_mass_to_precursor_mz(neutral_mass, adduct: str):
    spec = parse_adduct(adduct)
    mass = _positive_finite(neutral_mass, "neutral_mass")
    mz = (mass * spec.multiplier + spec.ionic_mass_delta) / abs(spec.charge)
    if np.any(mz <= 0):
        raise ValueError("adduct implies a nonpositive precursor m/z")
    return _scalar_or_array(mz)


def precursor_error_ppm(precursor_mz, exact_neutral_mass, adduct: str):
    """Observed minus theoretical m/z, divided by theoretical m/z, times 1e6."""
    expected = np.asarray(neutral_mass_to_precursor_mz(exact_neutral_mass, adduct))
    measured = _positive_finite(precursor_mz, "precursor_mz")
    return _scalar_or_array((measured - expected) / expected * 1e6)


def precursor_ppm_metadata_residual(precursor_mz, exact_neutral_mass, adduct, recorded_ppm):
    """Compare recomputed ppm with metadata, not with zero acquisition error."""
    return _scalar_or_array(
        np.asarray(precursor_error_ppm(precursor_mz, exact_neutral_mass, adduct))
        - np.asarray(recorded_ppm, dtype=float)
    )
