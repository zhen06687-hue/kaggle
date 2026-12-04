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
