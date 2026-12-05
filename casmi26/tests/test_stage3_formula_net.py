"""Independent formula search/valence and candidate-ranking contracts."""
import itertools
import math

import numpy as np
import pytest
import torch
from torch import nn

from src.models.formula_net import (
    ELEMENTS, FormulaCandidate, FormulaNet, EnumerationBudgetExceeded,
    enumerate_formulas, exact_formula_mass, formula_counts, formula_feature_vector,
    rdbe, senior_valid,
)


def test_exact_mass_and_halogens():
    assert math.isclose(exact_formula_mass(formula_counts('C6H12O6')), 180.06338810418,
                        abs_tol=1e-9)
    mass = exact_formula_mass(formula_counts('C7H7Cl'))
    result = enumerate_formulas(mass, ppm=.1, max_counts={'C': 9, 'H': 20, 'Cl': 2})
    assert 'C7H7Cl' in {r.formula for r in result}
    assert all(abs(r.ppm_error(mass)) <= .1 + 1e-8 for r in result)


def test_dp_matches_independent_small_brute_force():
    target = exact_formula_mass(formula_counts('C3H8O'))
    cap = {'C': 5, 'H': 14, 'N': 2, 'O': 3}
    ppm = 2000.
    expected = set()
    for c, h, n, o in itertools.product(range(6), range(15), range(3), range(4)):
        counts = {'C': c, 'H': h, 'N': n, 'O': o}
        mass = exact_formula_mass(counts)
        # Independent closed-shell CHNO Senior conditions.
        valence_sum = 4*c + h + 3*n + 2*o
        atoms = c+h+n+o
        vmax = max(([4] if c else []) + ([3] if n else []) +
                   ([2] if o else []) + ([1] if h else []) + [0])
        dbe = 1+c+(n-h)/2
        valid = (atoms and valence_sum % 2 == 0 and valence_sum >= 2*(atoms-1)
                 and valence_sum >= 2*vmax and dbe >= -.5)
        if valid and abs(mass-target) <= target*ppm*1e-6:
            expected.add(tuple(counts.get(e, 0) for e in ELEMENTS))
    actual = {r.counts for r in enumerate_formulas(target, ppm, cap)}
    assert actual == expected
    assert actual


def test_senior_rejects_impossible_and_odd_valence_formulas():
    assert senior_valid(formula_counts('C6H12O6'))
    assert rdbe(formula_counts('C6H6')) == 4
    assert not senior_valid(formula_counts('CH6'))
    assert not senior_valid(formula_counts('C6H11O6'))
    assert not senior_valid(formula_counts('CH'))


def test_budget_exhaustion_never_returns_partial_set():
    with pytest.raises(EnumerationBudgetExceeded, match='incomplete'):
        enumerate_formulas(180.06338810418, max_states=1)
    with pytest.raises(ValueError):
        enumerate_formulas(float('nan'))
    with pytest.raises(ValueError):
        enumerate_formulas(100, max_counts={'Xe': 2})


def test_features_have_fixed_size_and_observed_error():
    counts = formula_counts('C6H12O6')
    mass = exact_formula_mass(counts)
    candidate = FormulaCandidate('C6H12O6', counts, mass, rdbe(counts))
    features = formula_feature_vector(candidate, mass*(1+3e-6), .7, [1., -1.])
    assert features.shape == (16,)
    assert features.dtype == np.float32
    assert features[11] == pytest.approx(.2)
    assert features[14] == pytest.approx(.7)
    assert features[15] == pytest.approx(1/15)


class DummyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Parameter(torch.arange(8, dtype=torch.float32))

    def forward(self, mz, intensity, peak_mask, precursor_mz, metadata, spectrum_mask):
        return {'embedding': self.embedding[None].expand(mz.shape[0], -1)}


def test_formula_ranker_mask_and_gradient():
    model = FormulaNet(spectrum_encoder=DummyEncoder(), embedding_dim=8, hidden_dim=16)
    mz = torch.ones(2, 1, 3)
    features = torch.randn(2, 4, 16, requires_grad=True)
    candidate_mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]], dtype=torch.bool)
    logits = model(mz, mz, mz.bool(), mz[:, :, 0], torch.zeros(2,1,8),
                   torch.ones(2,1,dtype=torch.bool), features, candidate_mask)
    assert logits.shape == (2,4)
    assert torch.isneginf(logits[~candidate_mask]).all()
    loss = nn.functional.cross_entropy(logits, torch.tensor([1,2]))
    loss.backward()
    assert features.grad is not None and torch.isfinite(features.grad).all()
    assert model.spectrum_encoder.embedding.grad is not None


def _independent_scalar_compositions(target, ppm, caps):
    """Small dense oracle: no DP, nearest-H inference or vectorized tails."""
    symbols = list(caps)
    expected = set()
    low, high = target*(1-ppm*1e-6), target*(1+ppm*1e-6)
    for amounts in itertools.product(*(range(caps[e]+1) for e in symbols)):
        counts = dict(zip(symbols, amounts))
        mass = exact_formula_mass(counts)
        if low-1e-9 <= mass <= high+1e-9 and senior_valid(counts):
            expected.add(tuple(counts.get(e, 0) for e in ELEMENTS))
    return expected


@pytest.mark.parametrize('formula,caps,ppm', [
    ('C3H8O', {'C': 4, 'H': 12, 'N': 2, 'O': 3}, 15.),
    # Wide mass interval must retain the full scalar DP fallback.
    ('C3H8O', {'C': 4, 'H': 12, 'N': 2, 'O': 3}, 20000.),
    # Fixed S/halogen prefixes must survive the optimized N/C/H suffix.
    ('CH3ClS', {'C': 2, 'H': 8, 'N': 1, 'O': 1, 'P': 1, 'S': 1,
                'F': 1, 'Cl': 1, 'Br': 1, 'I': 1}, 15.),
    ('C2H5Br', {'C': 2, 'H': 8, 'N': 1, 'O': 1, 'P': 1, 'S': 1,
                'F': 1, 'Cl': 1, 'Br': 1, 'I': 1}, 15.),
    # Missing H and missing C each retain scalar fallback coverage.
    ('CO2', {'C': 2, 'O': 3, 'N': 1}, 15.),
    ('H2O', {'H': 8, 'O': 2, 'N': 1}, 15.),
])
def test_optimized_tail_matches_dense_scalar_search(formula, caps, ppm):
    target = exact_formula_mass(formula_counts(formula))
    expected = _independent_scalar_compositions(target, ppm, caps)
    actual = enumerate_formulas(target, ppm=ppm, max_counts=caps, max_states=1_000_000)
    assert {candidate.counts for candidate in actual} == expected
    assert formula in {candidate.formula for candidate in actual}
    assert all(abs(candidate.exact_mass-target) <= target*ppm*1e-6+1e-9
               for candidate in actual)


def test_vectorized_tail_charges_rejected_h_nodes_and_mass_valid_leaf():
    target = exact_formula_mass(formula_counts('CH4'))
    # Root C visit + two H nodes (C=0 and C=1) + one CH4 leaf = four.
    # The C=0 branch is chemically/mass invalid but still consumes its node.
    with pytest.raises(EnumerationBudgetExceeded, match='state budget'):
        enumerate_formulas(target, max_counts={'C': 1, 'H': 8}, max_states=3)
    result = enumerate_formulas(target, max_counts={'C': 1, 'H': 8}, max_states=4)
    assert [candidate.formula for candidate in result] == ['CH4']
    with pytest.raises(EnumerationBudgetExceeded, match='incomplete'):
        enumerate_formulas(target, max_counts={'C': 1, 'H': 8}, max_states=1)


def test_vectorized_tail_candidate_budget_is_not_silently_truncated():
    target = exact_formula_mass(formula_counts('C6H12O6'))
    with pytest.raises(EnumerationBudgetExceeded, match='candidate budget'):
        enumerate_formulas(target, max_counts={'C': 30, 'H': 80, 'N': 10, 'O': 20,
                                              'P': 2, 'S': 3}, max_candidates=1)


@pytest.mark.parametrize('edge', [-1, 1])
def test_vectorized_tail_keeps_formulas_at_both_ppm_interval_edges(edge):
    exact = exact_formula_mass(formula_counts('C3H8O'))
    ppm = 15.
    measured = exact / (1 + edge*ppm*1e-6)
    result = enumerate_formulas(measured, ppm=ppm,
                                max_counts={'C': 4, 'H': 12, 'N': 2, 'O': 3})
    assert 'C3H8O' in {candidate.formula for candidate in result}


def test_vectorized_tail_charges_mass_leaf_even_when_valence_filter_rejects():
    target = exact_formula_mass(formula_counts('CH3'))
    with pytest.raises(EnumerationBudgetExceeded, match='state budget'):
        enumerate_formulas(target, max_counts={'C': 1, 'H': 8}, max_states=3)
    # Radical CH3 fails the neutral Senior parity condition, but its inspected
    # mass-valid leaf still consumes the fourth state.
    assert enumerate_formulas(target, max_counts={'C': 1, 'H': 8}, max_states=4) == []


def test_public_dispatch_falls_back_only_when_accelerator_import_is_unavailable(monkeypatch):
    import builtins
    from src.models import formula_net as module
    original = builtins.__import__
    def unavailable(name, *args, **kwargs):
        if name == 'formula_enum_accel' or name.endswith('.formula_enum_accel'):
            raise ImportError('optional numba dependency unavailable')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', unavailable)
    mass = exact_formula_mass(formula_counts('C6H12O6'))
    options = {'max_counts': {'C':8, 'H':18, 'O':8}}
    assert module.enumerate_formulas(mass, **options) == module._enumerate_formulas_python(mass, **options)


@pytest.mark.parametrize('error', [EnumerationBudgetExceeded('state budget incomplete'),
                                   ValueError('invalid search'), RuntimeError('compiler failure'),
                                   ImportError('backend runtime import failure')])
def test_public_dispatch_injects_reference_and_preserves_backend_errors(monkeypatch, error):
    import sys
    import types
    from src.models import formula_net as module
    fake = types.ModuleType('src.models.formula_enum_accel')
    calls = []
    def fail(*args, reference_enumerator=None):
        calls.append(reference_enumerator)
        raise error
    fake.enumerate_formulas_compiled = fail
    monkeypatch.setitem(sys.modules, 'src.models.formula_enum_accel', fake)
    with pytest.raises(type(error), match=str(error)):
        module.enumerate_formulas(180.)
    assert calls == [module._enumerate_formulas_python]
