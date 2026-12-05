"""Optional compiled exact-search engine for the reference formula enumerator.

This module is mechanical chemistry only. It preserves suffix-DP pruning,
scalar-node budget charging, Senior/RDBE filtering and the reference C/H and
N/C/H tail accounting. The Python wrapper constructs the same immutable
FormulaCandidate records and uses the same final mass summation and sorting.
Rare floating boundary cases fall back to the reference implementation.
"""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np
from numba import njit

BACKEND_VERSION = "casmi26-numba-enumeration-v1"


@njit(cache=True)
def _has_reachable(bits, index, lower, upper):
    first, last = lower // 64, upper // 64
    low_offset, high_offset = lower % 64, upper % 64
    first_mask = np.uint64(0xffffffffffffffff) << np.uint64(low_offset)
    last_mask = (np.uint64(0xffffffffffffffff) if high_offset == 63
                 else (np.uint64(1) << np.uint64(high_offset + 1)) - np.uint64(1))
    if first == last:
        return (bits[index, first] & first_mask & last_mask) != 0
    if (bits[index, first] & first_mask) != 0 or (bits[index, last] & last_mask) != 0:
        return True
    for block in range(first + 1, last):
        if bits[index, block] != 0:
            return True
    return False


@njit(cache=True)
def _possible(i, total, lo, hi, variable_count, suffix_min, reachable, max_bin):
    tolerance = 1e-9
    low, high = max(0., lo - total), hi - total
    if high < -tolerance:
        return False
    if i == variable_count:
        return low <= tolerance and high >= -tolerance
    rounding = (max(0., high) / suffix_min[i] + 1) * .0005
    lower = max(0, math.floor((low - rounding) * 1000))
    upper = min(max_bin, math.ceil((high + rounding) * 1000))
    if upper < lower:
        return False
    return _has_reachable(reachable, i, lower, upper)


@njit(cache=True)
def _rdbe(counts):
    return 1 + counts[0] + (counts[2] + counts[4] - counts[1] -
                            (counts[6] + counts[7] + counts[8] + counts[9])) / 2.


@njit(cache=True)
def _senior(counts, valences):
    atoms, base_sum = 0, 0
    for j in range(10):
        atoms += counts[j]
        base_sum += valences[j] * counts[j]
    if not atoms or _rdbe(counts) < -.5 or base_sum % 2:
        return False
    for upper in range(1, 7):
        impossible = False
        for j in range(10):
            if counts[j] and valences[j] > upper:
                impossible = True
                break
        if impossible:
            continue
        attainable = base_sum
        if upper >= 5:
            attainable += 2 * counts[4]
        if upper >= 4:
            attainable += 2 * counts[5]
        if upper >= 6:
            attainable += 2 * counts[5]
        if attainable >= max(2 * (atoms - 1), 2 * upper):
            return True
    return False


@njit(cache=True)
def _sum_mass(counts, masses):
    # Accurate positive summation. The wrapper uses CPython math.fsum for final
    # records and falls back at numerical acceptance boundaries.
    partials = np.empty(10, dtype=np.float64)
    length = 0
    for j in range(10):
        x = masses[j] * counts[j]
        out = 0
        for k in range(length):
            y = partials[k]
            if abs(x) < abs(y):
                x, y = y, x
            hi = x + y
            lo = y - (hi - x)
            if lo != 0.:
                partials[out] = lo
                out += 1
            x = hi
        partials[out] = x
        length = out + 1
    result = 0.
    for j in range(length - 1, -1, -1):
        result += partials[j]
    return result


@njit(cache=True)
def _carbon_hydrogen(total, counts, caps, masses, valences, lo, hi,
                     states, max_states, result, found, max_candidates, ambiguous):
    carbon_max = min(caps[0], int((hi - total + 1e-9) // masses[0]))
    if carbon_max < 0:
        return states, found, 0, ambiguous
    states += carbon_max + 1
    if states > max_states:
        return states, found, 1, ambiguous
    midpoint = (lo + hi) / 2
    valid = 0
    for carbon in range(carbon_max + 1):
        heavy_mass = total + carbon * masses[0]
        hydrogen = int(np.rint((midpoint - heavy_mass) / masses[1]))
        mass = heavy_mass + hydrogen * masses[1]
        if 0 <= hydrogen <= caps[1] and lo - 1e-9 <= mass <= hi + 1e-9:
            valid += 1
    states += valid
    if states > max_states:
        return states, found, 1, ambiguous
    old_c, old_h = counts[0], counts[1]
    fixed_rdbe = _rdbe(counts)
    fixed_valence = 0
    for j in range(10):
        fixed_valence += valences[j] * counts[j]
    margin = 64 * np.finfo(np.float64).eps * max(1., hi)
    for carbon in range(carbon_max + 1):
        heavy_mass = total + carbon * masses[0]
        hydrogen = int(np.rint((midpoint - heavy_mass) / masses[1]))
        mass = heavy_mass + hydrogen * masses[1]
        if not (0 <= hydrogen <= caps[1] and lo - 1e-9 <= mass <= hi + 1e-9):
            continue
        if fixed_rdbe + carbon - hydrogen / 2 < -.5 or (fixed_valence + 4 * carbon + hydrogen) % 2:
            continue
        counts[0], counts[1] = carbon, hydrogen
        if not _senior(counts, valences):
            continue
        exact = _sum_mass(counts, masses)
        if abs(exact - (lo - 1e-9)) <= margin or abs(exact - (hi + 1e-9)) <= margin:
            ambiguous = True
        if not lo - 1e-9 <= exact <= hi + 1e-9:
            continue
        if found >= max_candidates:
            counts[0], counts[1] = old_c, old_h
            return states, found, 2, ambiguous
        if found >= len(result):
            counts[0], counts[1] = old_c, old_h
            return states, found, 3, ambiguous
        for j in range(10):
            result[found, j] = counts[j]
        found += 1
    counts[0], counts[1] = old_c, old_h
    return states, found, 0, ambiguous


@njit(cache=True)
def _enumerate_kernel(lo, hi, caps, masses, valences, variables, suffix_min,
                      reachable, max_bin, max_states, max_candidates):
    n = len(variables)
    counts = np.zeros(10, dtype=np.int64)
    result = np.empty((min(max_candidates, 50_000), 10), dtype=np.int64)
    totals = np.zeros(n + 1, dtype=np.float64)
    entered = np.zeros(n + 1, dtype=np.uint8)
    next_counts = np.zeros(n + 1, dtype=np.int64)
    upper_counts = np.zeros(n + 1, dtype=np.int64)
    depth, found, states = 0, 0, 0
    ambiguous = False
    margin = 64 * np.finfo(np.float64).eps * max(1., hi)
    while depth >= 0:
        total = totals[depth]
        if not entered[depth]:
            states += 1
            if states > max_states:
                return result[:found], states, 1, ambiguous
            if not _possible(depth, total, lo, hi, n, suffix_min, reachable, max_bin):
                depth -= 1
                continue
            narrow = hi - lo + 2e-9 < masses[1]
            ch_tail = depth + 2 == n and variables[depth] == 0 and variables[depth + 1] == 1
            nch_tail = (depth + 3 == n and variables[depth] == 2
                        and variables[depth + 1] == 0 and variables[depth + 2] == 1)
            if narrow and ch_tail:
                states, found, status, ambiguous = _carbon_hydrogen(
                    total, counts, caps, masses, valences, lo, hi, states,
                    max_states, result, found, max_candidates, ambiguous)
                if status:
                    return result[:found], states, status, ambiguous
                depth -= 1
                continue
            if narrow and nch_tail:
                old_n = counts[2]
                nitrogen_max = min(caps[2], int((hi - total + 1e-9) // masses[2]))
                for nitrogen in range(nitrogen_max + 1):
                    counts[2] = nitrogen
                    nitrogen_mass = total + nitrogen * masses[2]
                    states += 1
                    if states > max_states:
                        return result[:found], states, 1, ambiguous
                    if _possible(depth + 1, nitrogen_mass, lo, hi, n, suffix_min, reachable, max_bin):
                        states, found, status, ambiguous = _carbon_hydrogen(
                            nitrogen_mass, counts, caps, masses, valences, lo, hi,
                            states, max_states, result, found, max_candidates, ambiguous)
                        if status:
                            return result[:found], states, status, ambiguous
                counts[2] = old_n
                depth -= 1
                continue
            if depth == n:
                if abs(total - (lo - 1e-9)) <= margin or abs(total - (hi + 1e-9)) <= margin:
                    ambiguous = True
                if lo - 1e-9 <= total <= hi + 1e-9 and _senior(counts, valences):
                    if found >= max_candidates:
                        return result[:found], states, 2, ambiguous
                    if found >= len(result):
                        return result[:found], states, 3, ambiguous
                    for j in range(10):
                        result[found, j] = counts[j]
                    found += 1
                depth -= 1
                continue
            element = variables[depth]
            mass = masses[element]
            upper_counts[depth] = min(caps[element], int((hi - total + 1e-9) // mass))
            next_counts[depth] = max(0, math.ceil((lo - total - 1e-9) / mass)) if depth == n - 1 else 0
            entered[depth] = 1
        if next_counts[depth] <= upper_counts[depth]:
            element = variables[depth]
            count = next_counts[depth]
            next_counts[depth] += 1
            counts[element] = count
            totals[depth + 1] = total + count * masses[element]
            depth += 1
            entered[depth] = 0
        else:
            counts[variables[depth]] = 0
            entered[depth] = 0
            depth -= 1
    return result[:found], states, 0, ambiguous


def _prepare_search(neutral_mass, ppm, max_counts):
    from . import formula_net as reference
    if not math.isfinite(neutral_mass) or neutral_mass <= 0:
        raise ValueError("neutral_mass must be finite and positive")
    if not math.isfinite(ppm) or ppm < 0 or ppm > 100_000:
        raise ValueError("ppm must be finite and in [0, 100000]")
    lo, hi = neutral_mass * (1 - ppm * 1e-6), neutral_mass * (1 + ppm * 1e-6)
    if hi > 1500:
        raise ValueError("Formula search supports neutral masses up to 1500 Da")
    caps = ({e: int(hi // reference.ATOMIC_MASSES[e]) for e in reference.ELEMENTS}
            if max_counts is None else reference._as_counts(max_counts))
    caps = {e: min(caps[e], int(hi // reference.ATOMIC_MASSES[e])) for e in reference.ELEMENTS}
    heavy = sorted((e for e in reference.ELEMENTS if e != "H" and caps[e]),
                   key=lambda e: -reference.ATOMIC_MASSES[e])
    names = heavy + (["H"] if caps["H"] else [])
    if not names:
        return lo, hi, None
    max_bin = int(math.ceil(hi * 1000)) + int(hi / reference.ATOMIC_MASSES["H"]) + 2
    limit_bits = (1 << (max_bin + 1)) - 1
    reachable = [0] * (len(names) + 1)
    reachable[-1] = 1
    for i in range(len(names) - 1, -1, -1):
        element = names[i]
        unit = round(reference.ATOMIC_MASSES[element] * 1000)
        bits, remaining, group = reachable[i + 1], caps[element], 1
        while remaining:
            take = min(group, remaining)
            bits = (bits | (bits << (unit * take))) & limit_bits
            remaining -= take
            group *= 2
        reachable[i] = bits
    words = (max_bin + 64) // 64
    bit_rows = np.empty((len(reachable), words), dtype=np.uint64)
    for i, bits in enumerate(reachable):
        bit_rows[i] = np.frombuffer(bits.to_bytes(words * 8, "little"), dtype="<u8")
    variable_ids = np.asarray([reference.ELEMENTS.index(e) for e in names], dtype=np.int64)
    suffix_min = np.asarray([min(reference.ATOMIC_MASSES[e] for e in names[i:])
                             for i in range(len(names))], dtype=np.float64)
    values = (np.asarray([caps[e] for e in reference.ELEMENTS], dtype=np.int64),
              np.asarray([reference.ATOMIC_MASSES[e] for e in reference.ELEMENTS], dtype=np.float64),
              np.asarray([reference._BASE_VALENCES[e] for e in reference.ELEMENTS], dtype=np.int64),
              variable_ids, suffix_min, bit_rows, max_bin)
    return lo, hi, values


def enumerate_formulas_compiled(neutral_mass: float, ppm: float = 15.,
                                max_counts: Mapping[str, int] | None = None,
                                max_states: int = 2_000_000, max_candidates: int = 50_000,
                                *, reference_enumerator=None):
    """Drop-in optional engine, returning the reference immutable record type.

    State and candidate limits are identical to the reference traversal. Near
    acceptance-rounding boundaries the slower reference is the explicit oracle.
    No search limit, candidate truncation, or chemistry cap is silently changed.
    A dispatcher replacing the reference entry point must pass the preserved
    Python implementation as ``reference_enumerator`` to avoid recursion.
    """
    from . import formula_net as reference
    fallback = reference_enumerator or getattr(reference, '_enumerate_formulas_python', reference.enumerate_formulas)
    # The reference accepts integer-valued non-int limits as well. Keep those
    # unusual calls out of the compiled allocation/signature without changing
    # their validation or search semantics.
    if (type(neutral_mass) not in (int, float) or type(ppm) not in (int, float)
            or type(max_states) is not int or type(max_candidates) is not int
            or max_states > np.iinfo(np.int64).max or max_candidates > np.iinfo(np.int64).max):
        return fallback(neutral_mass, ppm, max_counts, max_states, max_candidates)
    if not math.isfinite(neutral_mass) or neutral_mass <= 0:
        raise ValueError("neutral_mass must be finite and positive")
    if not math.isfinite(ppm) or ppm < 0 or ppm > 100_000:
        raise ValueError("ppm must be finite and in [0, 100000]")
    if max_states < 1 or max_candidates < 1:
        raise ValueError("Search budgets must be positive")
    lo, hi, search = _prepare_search(neutral_mass, ppm, max_counts)
    if search is None:
        return []
    raw, states, status, ambiguous = _enumerate_kernel(
        lo, hi, *search, max_states, max_candidates)
    if ambiguous or status == 3:
        return fallback(neutral_mass, ppm, max_counts, max_states, max_candidates)
    if status == 1:
        raise reference.EnumerationBudgetExceeded("Formula state budget exceeded; search is incomplete")
    if status == 2:
        raise reference.EnumerationBudgetExceeded("Formula candidate budget exceeded; search is incomplete")
    results = []
    for row in raw:
        counts = tuple(int(value) for value in row)
        mapping = dict(zip(reference.ELEMENTS, counts))
        results.append(reference.FormulaCandidate(reference._formula_string(mapping), counts,
            reference.exact_formula_mass(counts), reference.rdbe(counts)))
    return sorted(results, key=lambda candidate: (abs(candidate.ppm_error(neutral_mass)), candidate.formula))
