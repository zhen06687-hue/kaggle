"""Compiled enumeration parity; no model optimization or GPU access."""
import math
import random

import numpy as np
import pytest

pytest.importorskip('numba')
from src.models import formula_net as ref
from src.models.formula_enum_accel import (
    _enumerate_kernel, _has_reachable, _prepare_search, _senior,
    enumerate_formulas_compiled,
)

PYTHON_ENUMERATOR = getattr(ref, '_enumerate_formulas_python', ref.enumerate_formulas)

CAPS = {'C':80,'H':160,'N':12,'O':40,'P':3,'S':6,'F':2,'Cl':2,'Br':1,'I':1}


def compare(mass, ppm=15., caps=None, states=2_000_000, candidates=50_000):
    args = (mass, ppm, caps, states, candidates)
    try:
        expected = PYTHON_ENUMERATOR(*args)
    except (ValueError, ref.EnumerationBudgetExceeded) as error:
        with pytest.raises(type(error)) as caught:
            enumerate_formulas_compiled(*args)
        assert str(caught.value) == str(error)
    else:
        assert enumerate_formulas_compiled(*args) == expected


@pytest.mark.parametrize('formula', ['C6H12O6','C15H10O7','C26H28O10','C47H51NO14'])
def test_full_ten_element_declared_caps_match_all_reference_candidates(formula):
    compare(ref.exact_formula_mass(ref.formula_counts(formula)), caps=CAPS, states=10_000_000)


def test_suffix_bit_ranges_match_python_arbitrary_integer_index():
    rng = random.Random(42)
    integers = [rng.getrandbits(4096) for _ in range(4)]
    blocks = np.asarray([np.frombuffer(bits.to_bytes(512, 'little'), dtype='<u8') for bits in integers])
    for _ in range(2000):
        row = rng.randrange(4)
        lower = rng.randrange(4096)
        upper = rng.randrange(lower, 4096)
        expected = bool((integers[row] >> lower) & ((1 << (upper - lower + 1)) - 1))
        assert _has_reachable(blocks, row, lower, upper) == expected
    for lower, upper in [(0,0),(0,63),(63,63),(63,64),(64,127),(0,4095),(4095,4095)]:
        assert _has_reachable(blocks, 0, lower, upper) == bool((integers[0] >> lower) & ((1 << (upper - lower + 1)) - 1))


def test_senior_and_rdbe_match_reference_for_positive_and_hypervalent_compositions():
    rng = random.Random(73)
    valences = np.asarray([ref._BASE_VALENCES[e] for e in ref.ELEMENTS], dtype=np.int64)
    for _ in range(3000):
        counts = tuple(rng.randrange(15 if e in {'C','H'} else 4) for e in ref.ELEMENTS)
        assert _senior(np.asarray(counts), valences) == ref.senior_valid(counts)


def test_random_bounded_narrow_and_wide_searches_match_reference():
    rng = random.Random(52)
    for _ in range(50):
        caps = {e: rng.randrange(4 if e not in {'C','H'} else 10) for e in ref.ELEMENTS}
        values = tuple(rng.randrange(caps[e] + 1) for e in ref.ELEMENTS)
        mass = ref.exact_formula_mass(values)
        if mass <= 0:
            continue
        compare(mass + rng.choice([0., 1e-9, -1e-9, .001]),
                rng.choice([0., 15., 1000., 50_000.]), caps, states=2_000_000)


@pytest.mark.parametrize('caps,mass,ppm', [
    ({'H':10},2.01565006446,15.),
    ({'C':8,'O':8},72.,15.),
    ({'N':4,'O':8,'S':2},100.,1000.),
    ({'C':12,'H':20,'N':4,'O':8},180.,50_000.),
    ({'C':5,'H':12},74.,15.),
    ({},180.,15.),
])
def test_missing_tail_elements_and_wide_interval(caps,mass,ppm):
    compare(mass,ppm,caps)


@pytest.mark.parametrize('caps,mass,ppm', [
    ({'C':8,'H':18,'N':3,'O':8},180.06338810418,15.),
    ({'C':8,'H':18,'O':8},180.06338810418,15.),
    ({'C':8,'H':18,'N':3,'O':8},180.,50_000.),
    ({'N':5,'O':8,'S':2},180.,1000.),
    (CAPS,302.04265265929,15.),
])
def test_exact_scalar_state_budget_boundaries(caps,mass,ppm):
    lo, hi, prepared = _prepare_search(mass,ppm,caps)
    raw, states, status, ambiguous = _enumerate_kernel(lo,hi,*prepared,10_000_000,50_000)
    assert status == 0
    assert PYTHON_ENUMERATOR(mass,ppm,caps,max_states=int(states)) == enumerate_formulas_compiled(mass,ppm,caps,max_states=int(states))
    if states > 1:
        with pytest.raises(ref.EnumerationBudgetExceeded, match='state budget'):
            PYTHON_ENUMERATOR(mass,ppm,caps,max_states=int(states)-1)
        with pytest.raises(ref.EnumerationBudgetExceeded, match='state budget'):
            enumerate_formulas_compiled(mass,ppm,caps,max_states=int(states)-1)
    else:
        compare(mass,ppm,caps,states=0)
    for budget in [1,2,3,10,100,int(states)//2]:
        if budget > 0:
            compare(mass,ppm,caps,states=budget)


def test_candidate_budget_boundaries_match_and_never_return_partial_sets():
    mass=302.04265265929
    expected=PYTHON_ENUMERATOR(mass,max_counts=CAPS,max_states=10_000_000)
    for limit in [1,2,10,len(expected)-1,len(expected),len(expected)+1]:
        compare(mass,caps=CAPS,states=10_000_000,candidates=limit)


def test_acceptance_boundary_uses_explicit_reference_oracle():
    mass=ref.exact_formula_mass(ref.formula_counts('C6H12O6'))+1e-9
    calls=[]
    def oracle(*args):
        calls.append(args)
        return PYTHON_ENUMERATOR(*args)
    result=enumerate_formulas_compiled(mass,0.,{'C':8,'H':18,'O':8},reference_enumerator=oracle)
    assert result==PYTHON_ENUMERATOR(mass,0.,{'C':8,'H':18,'O':8})
    assert calls


@pytest.mark.parametrize('mass,ppm,caps,states,candidates', [
    (float('nan'),15.,{},10,10),(-1.,15.,{},10,10),(180.,-1.,{},10,10),
    (180.,float('inf'),{},10,10),(1501.,15.,{},10,10),
    (180.,15.,{'He':1},10,10),(180.,15.,{'C':-1},10,10),
    (180.,15.,{},0,10),(180.,15.,{},10,0),
    (180.,15.,{'C':8,'H':18,'O':8},100000.,10.),
])
def test_validation_and_unusual_limit_types_follow_reference(mass,ppm,caps,states,candidates):
    compare(mass,ppm,caps,states,candidates)


def test_sparse_and_zero_bit_ranges():
    rng = random.Random(527)
    values = [0, 1, 1 << 4095, sum(1 << rng.randrange(4096) for _ in range(15))]
    blocks = np.asarray([np.frombuffer(value.to_bytes(512, 'little'), dtype='<u8') for value in values])
    for _ in range(1500):
        index = rng.randrange(len(values))
        lower = rng.randrange(4096)
        upper = rng.randrange(lower, 4096)
        assert _has_reachable(blocks,index,lower,upper) == bool((values[index] >> lower) & ((1 << (upper-lower+1))-1))


def test_numpy_scalar_requests_preserve_reference_promotion_rules():
    for kind in [np.float32, np.float64]:
        compare(kind(180.06339),kind(15.),{'C':8,'H':18,'O':8})
