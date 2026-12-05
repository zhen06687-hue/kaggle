"""Bounded exact-mass formula enumeration and MIST-CF style ranking.

Enumeration uses integer-mass suffix dynamic programming only as a conservative
pruning index. Every returned mass is checked in float64 against the original
ppm interval. Exhausting a budget raises: incomplete candidate sets must never
be presented as exhaustive formula inference.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn

ELEMENTS = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I")
ATOMIC_MASSES = {
    "C": 12.0, "H": 1.00782503223, "N": 14.00307400443,
    "O": 15.99491461957, "P": 30.97376199842, "S": 31.9720711744,
    "F": 18.99840316273, "Cl": 34.968852682, "Br": 78.9183376,
    "I": 126.9044719,
}
_BASE_VALENCES = {"C": 4, "H": 1, "N": 3, "O": 2, "P": 3,
                  "S": 2, "F": 1, "Cl": 1, "Br": 1, "I": 1}
FORMULA_FEATURE_DIM = 16


class EnumerationBudgetExceeded(RuntimeError):
    """The requested complete formula search exceeded its explicit budget."""


@dataclass(frozen=True)
class FormulaCandidate:
    formula: str
    counts: tuple[int, ...]
    exact_mass: float
    rdbe: float

    def ppm_error(self, measured_mass: float) -> float:
        return (float(measured_mass) - self.exact_mass) / self.exact_mass * 1e6


def formula_counts(formula: str) -> tuple[int, ...]:
    """Parse an uncharged, isotope-free formula in the supported element set."""
    result = dict.fromkeys(ELEMENTS, 0)
    tokens = list(re.finditer(r"([A-Z][a-z]?)([0-9]*)", formula))
    if not tokens or "".join(m.group(0) for m in tokens) != formula:
        raise ValueError("Expected an uncharged molecular formula")
    for token in tokens:
        element, amount = token.groups()
        if element not in result:
            raise ValueError("Unsupported formula element")
        count = int(amount or 1)
        if count < 1:
            raise ValueError("Element counts must be positive")
        result[element] += count
    return tuple(result[element] for element in ELEMENTS)


def _as_counts(counts: Mapping[str, int] | Sequence[int]) -> dict[str, int]:
    if isinstance(counts, Mapping):
        if set(counts) - set(ELEMENTS):
            raise ValueError("Unsupported formula element")
        values = {e: counts.get(e, 0) for e in ELEMENTS}
    else:
        if len(counts) != len(ELEMENTS):
            raise ValueError("Expected ten element counts")
        values = dict(zip(ELEMENTS, counts))
    if any(isinstance(v, bool) or int(v) != v or v < 0 for v in values.values()):
        raise ValueError("Counts must be nonnegative integers")
    return {e: int(v) for e, v in values.items()}


def exact_formula_mass(counts: Mapping[str, int] | Sequence[int]) -> float:
    values = _as_counts(counts)
    return math.fsum(ATOMIC_MASSES[e] * n for e, n in values.items())


def rdbe(counts: Mapping[str, int] | Sequence[int]) -> float:
    n = _as_counts(counts)
    # P(III), S(II) convention, with monovalent halogens counted like H.
    return 1 + n["C"] + (n["N"] + n["P"] - n["H"] -
             sum(n[e] for e in ("F", "Cl", "Br", "I"))) / 2


def senior_valid(counts: Mapping[str, int] | Sequence[int]) -> bool:
    """Senior's necessary connected neutral-valence graph conditions.

    P may have valence 3/5 and S 2/4/6. This is a formula filter, not a claim
    that any surviving composition has a stable realizable molecular graph.
    """
    n = _as_counts(counts)
    atoms = sum(n.values())
    if not atoms or rdbe(n) < -0.5:
        return False
    base_sum = sum(_BASE_VALENCES[e] * n[e] for e in ELEMENTS)
    if base_sum % 2:
        return False
    # Test each possible upper valence. Contributions differ by two, so every
    # same-parity total between base and maximum is attainable.
    for upper in range(1, 7):
        if any(n[e] and _BASE_VALENCES[e] > upper for e in ELEMENTS):
            continue
        attainable_sum = base_sum
        if upper >= 5:
            attainable_sum += 2 * n["P"]
        if upper >= 4:
            attainable_sum += 2 * n["S"]
        if upper >= 6:
            attainable_sum += 2 * n["S"]
        required = max(2 * (atoms - 1), 2 * upper)
        if attainable_sum >= required:
            return True
    return False


def _formula_string(counts: Mapping[str, int]) -> str:
    order = (["C", "H"] + sorted(set(ELEMENTS) - {"C", "H"})
             if counts["C"] else sorted(ELEMENTS))
    return "".join(e + (str(counts[e]) if counts[e] > 1 else "")
                   for e in order if counts[e])


def _enumerate_formulas_python(
    neutral_mass: float, ppm: float = 15.0,
    max_counts: Mapping[str, int] | None = None,
    max_states: int = 2_000_000, max_candidates: int = 50_000,
) -> list[FormulaCandidate]:
    """Enumerate supported neutral formulas inside ``mass +/- ppm``.

    With ``max_counts=None`` every count is bounded only by the target mass.
    With a mapping, omitted elements are disabled, making chemistry-specific
    bounds explicit. Large unrestricted searches can legitimately exceed the
    budget; callers must widen the budget or declare their chemistry limits.

    ``max_states`` counts scalar recursion-node visits, including rejected
    branches. Narrow N/C/H tails are vectorized, but charge the same C/H child
    nodes and mass-valid hydrogen leaf visits before chemistry filtering. The
    optimization therefore does not turn a bounded search into an unbounded one.
    """
    if not math.isfinite(neutral_mass) or neutral_mass <= 0:
        raise ValueError("neutral_mass must be finite and positive")
    if not math.isfinite(ppm) or ppm < 0 or ppm > 100_000:
        raise ValueError("ppm must be finite and in [0, 100000]")
    if max_states < 1 or max_candidates < 1:
        raise ValueError("Search budgets must be positive")
    lo = neutral_mass * (1 - ppm * 1e-6)
    hi = neutral_mass * (1 + ppm * 1e-6)
    # Prevent accidental gigantic DP allocations from a bad unit or charged m/z.
    if hi > 1500:
        raise ValueError("Formula search supports neutral masses up to 1500 Da")
    caps = ({e: int(hi // ATOMIC_MASSES[e]) for e in ELEMENTS}
            if max_counts is None else _as_counts(max_counts))
    caps = {e: min(caps[e], int(hi // ATOMIC_MASSES[e])) for e in ELEMENTS}
    heavy = sorted((e for e in ELEMENTS if e != "H" and caps[e]),
                   key=lambda e: -ATOMIC_MASSES[e])
    variables = heavy + (["H"] if caps["H"] else [])
    if not variables:
        return []
    # Bounded subset-sum DP at 0.001 Da. Its rounding envelope is conservative;
    # the final exact-mass test, not this index, decides membership.
    scale = 1000
    max_bin = int(math.ceil(hi * scale)) + int(hi / ATOMIC_MASSES["H"]) + 2
    limit_bits = (1 << (max_bin + 1)) - 1
    reachable = [0] * (len(variables) + 1)
    reachable[-1] = 1
    for i in range(len(variables) - 1, -1, -1):
        element = variables[i]
        unit = round(ATOMIC_MASSES[element] * scale)
        bits = reachable[i + 1]
        remaining, group = caps[element], 1
        while remaining:
            take = min(group, remaining)
            bits = (bits | (bits << (unit * take))) & limit_bits
            remaining -= take
            group *= 2
        reachable[i] = bits

    results: list[FormulaCandidate] = []
    counts = dict.fromkeys(ELEMENTS, 0)
    states = 0
    tolerance = 1e-9

    def possible(i: int, total: float) -> bool:
        low, high = max(0., lo - total), hi - total
        if high < -tolerance:
            return False
        if i == len(variables):
            return low <= tolerance and high >= -tolerance
        min_atom = min(ATOMIC_MASSES[e] for e in variables[i:])
        rounding = (max(0., high) / min_atom + 1) * .0005
        lower = max(0, math.floor((low - rounding) * scale))
        upper = min(max_bin, math.ceil((high + rounding) * scale))
        if upper < lower:
            return False
        return bool((reachable[i] >> lower) & ((1 << (upper - lower + 1)) - 1))

    def charge(amount: int) -> None:
        nonlocal states
        states += amount
        if states > max_states:
            raise EnumerationBudgetExceeded("Formula state budget exceeded; search is incomplete")

    def carbon_hydrogen_tail(total: float) -> None:
        """Vectorize C choices and their unique possible H in a narrow interval.

        The C node has already been visited. Every C choice would visit an H
        node even if suffix DP later rejected it, so all those visits are charged.
        Each mass-valid H would also visit a leaf, before any Senior/RDBE filter.
        """
        previous_c, previous_h = counts["C"], counts["H"]
        try:
            carbon_max = min(caps["C"], int((hi - total + tolerance) // ATOMIC_MASSES["C"]))
            if carbon_max < 0:
                return
            carbons = np.arange(carbon_max + 1, dtype=np.int64)
            charge(len(carbons))
            heavy_mass = total + carbons * ATOMIC_MASSES["C"]
            # The padded interval is strictly narrower than one hydrogen mass;
            # consequently a valid integer H is unique and nearest its midpoint.
            hydrogens = np.rint(((lo + hi) / 2 - heavy_mass) / ATOMIC_MASSES["H"]).astype(np.int64)
            masses = heavy_mass + hydrogens * ATOMIC_MASSES["H"]
            mass_valid = ((hydrogens >= 0) & (hydrogens <= caps["H"]) &
                          (masses >= lo - tolerance) & (masses <= hi + tolerance))
            charge(int(np.count_nonzero(mass_valid)))
            fixed_rdbe = 1 + counts["C"] + (counts["N"] + counts["P"] - counts["H"] -
                         sum(counts[e] for e in ("F", "Cl", "Br", "I"))) / 2
            fixed_valence = sum(_BASE_VALENCES[e] * counts[e] for e in ELEMENTS)
            chemistry_possible = (mass_valid &
                                  (fixed_rdbe + carbons - hydrogens / 2 >= -.5) &
                                  ((fixed_valence + 4 * carbons + hydrogens) % 2 == 0))
            for index in np.flatnonzero(chemistry_possible):
                counts["C"] = int(carbons[index])
                counts["H"] = int(hydrogens[index])
                if not senior_valid(counts):
                    continue
                values = tuple(counts[e] for e in ELEMENTS)
                exact_mass = exact_formula_mass(values)
                if not lo - tolerance <= exact_mass <= hi + tolerance:
                    continue
                if len(results) >= max_candidates:
                    raise EnumerationBudgetExceeded("Formula candidate budget exceeded; search is incomplete")
                results.append(FormulaCandidate(_formula_string(counts), values, exact_mass, rdbe(values)))
        finally:
            counts["C"], counts["H"] = previous_c, previous_h

    def vectorized_tail(i: int, total: float) -> bool:
        # Preserve full scalar/DP handling whenever multiple hydrogen integers
        # might fit or either C/H variable is absent.
        if hi - lo + 2 * tolerance >= ATOMIC_MASSES["H"]:
            return False
        tail = variables[i:]
        if tail == ["C", "H"]:
            carbon_hydrogen_tail(total)
            return True
        if tail != ["N", "C", "H"]:
            return False
        previous_n = counts["N"]
        try:
            nitrogen_max = min(caps["N"], int((hi - total + tolerance) // ATOMIC_MASSES["N"]))
            for nitrogen in range(nitrogen_max + 1):
                counts["N"] = nitrogen
                nitrogen_mass = total + nitrogen * ATOMIC_MASSES["N"]
                charge(1)  # The C node visited by this N choice, even if pruned.
                if possible(i + 1, nitrogen_mass):
                    carbon_hydrogen_tail(nitrogen_mass)
        finally:
            counts["N"] = previous_n
        return True

    def visit(i: int, total: float) -> None:
        charge(1)
        if not possible(i, total):
            return
        if vectorized_tail(i, total):
            return
        if i == len(variables):
            if lo - tolerance <= total <= hi + tolerance and senior_valid(counts):
                if len(results) >= max_candidates:
                    raise EnumerationBudgetExceeded("Formula candidate budget exceeded; search is incomplete")
                values = tuple(counts[e] for e in ELEMENTS)
                results.append(FormulaCandidate(_formula_string(counts), values,
                                               exact_formula_mass(values), rdbe(values)))
            return
        element = variables[i]
        mass = ATOMIC_MASSES[element]
        upper = min(caps[element], int((hi - total + tolerance) // mass))
        if i == len(variables) - 1:
            lower = max(0, math.ceil((lo - total - tolerance) / mass))
        else:
            lower = 0
        for count in range(lower, upper + 1):
            counts[element] = count
            visit(i + 1, total + count * mass)
        counts[element] = 0

    visit(0, 0.)
    return sorted(results, key=lambda c: (abs(c.ppm_error(neutral_mass)), c.formula))


def enumerate_formulas(
    neutral_mass: float, ppm: float = 15.0,
    max_counts: Mapping[str, int] | None = None,
    max_states: int = 2_000_000, max_candidates: int = 50_000,
) -> list[FormulaCandidate]:
    """Use the parity-checked compiled engine when its optional dependency exists.

    ImportError alone selects the preserved reference implementation. Search
    budgets, validation errors and runtime/compiler failures are not suppressed.
    Explicit reference injection prevents numerical-boundary fallback recursion.
    """
    try:
        from .formula_enum_accel import enumerate_formulas_compiled
    except ImportError:
        return _enumerate_formulas_python(neutral_mass, ppm, max_counts, max_states, max_candidates)
    return enumerate_formulas_compiled(neutral_mass, ppm, max_counts, max_states, max_candidates,
                                      reference_enumerator=_enumerate_formulas_python)


def formula_feature_vector(
    candidate: FormulaCandidate, neutral_mass: float,
    explanation_rate: float = 0., ppm_errors: Sequence[float] | None = None,
) -> np.ndarray:
    """Sixteen features: counts, RDBE, errors, mass and peak explanation rate.

    ``explanation_rate`` and per-spectrum ``ppm_errors`` must be computed from
    the observed peaks and candidate, never from validation truth identities.
    """
    if not 0 <= explanation_rate <= 1:
        raise ValueError("explanation_rate must lie in [0,1]")
    errors = np.asarray(ppm_errors if ppm_errors is not None else [], dtype=np.float64)
    if errors.ndim != 1 or not np.isfinite(errors).all():
        raise ValueError("ppm_errors must be a finite vector")
    ppm_error = candidate.ppm_error(neutral_mass)
    result = np.asarray(
        [n / 100 for n in candidate.counts] +
        [candidate.rdbe / 30, ppm_error / 15, abs(ppm_error) / 15,
         candidate.exact_mass / 1200, explanation_rate,
         float(errors.std()) / 15 if errors.size else 0.], dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Formula features must be finite")
    return result


class FormulaNet(nn.Module):
    """Multi-spectrum embedding conditioned molecular-formula ranker.

    Formula candidates are local to each sample; ``candidate_mask=True`` means
    a real candidate. The ranker returns logits, with masked candidates -inf.
    """
    def __init__(self, formula_feature_dim: int = FORMULA_FEATURE_DIM,
                 spectrum_encoder: nn.Module | None = None,
                 embedding_dim: int = 256, hidden_dim: int = 256,
                 **encoder_options):
        super().__init__()
        if spectrum_encoder is None:
            from .jestr_mist_retriever import HierarchicalSpectrumEncoder
            spectrum_encoder = HierarchicalSpectrumEncoder(
                embedding_dim=embedding_dim, **encoder_options)
        self.spectrum_encoder = spectrum_encoder
        self.formula_feature_dim = formula_feature_dim
        self.ranker = nn.Sequential(nn.Linear(embedding_dim + formula_feature_dim, hidden_dim),
                                    nn.GELU(), nn.Linear(hidden_dim, 1))

    def forward(self, mz: Tensor, intensity: Tensor, peak_mask: Tensor,
                precursor_mz: Tensor, metadata: Tensor, spectrum_mask: Tensor,
                formula_features: Tensor, candidate_mask: Tensor | None = None) -> Tensor:
        if formula_features.ndim != 3 or formula_features.shape[-1] != self.formula_feature_dim:
            raise ValueError("Expected formula_features [B,C,formula_feature_dim]")
        if not torch.isfinite(formula_features).all():
            raise ValueError("Formula features must be finite")
        encoded = self.spectrum_encoder(mz, intensity, peak_mask, precursor_mz,
                                        metadata, spectrum_mask)["embedding"]
        expanded = encoded[:, None, :].expand(-1, formula_features.shape[1], -1)
        logits = self.ranker(torch.cat((expanded, formula_features), dim=-1)).squeeze(-1)
        if candidate_mask is not None:
            if candidate_mask.dtype != torch.bool or candidate_mask.shape != logits.shape:
                raise ValueError("candidate_mask must be bool [B,C]")
            if not candidate_mask.any(dim=1).all():
                raise ValueError("Each spectrum needs at least one formula candidate")
            logits = logits.masked_fill(~candidate_mask, -torch.inf)
        return logits
