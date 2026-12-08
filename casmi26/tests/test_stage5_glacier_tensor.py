import os
from pathlib import Path

import numpy as np
import pytest
import torch
from rdkit import Chem

from src.models.stage5_glacier_tensor import weighted_random_walk_pe, GlacierTensorBackend
from src.models.forward_sim_wrapper import ForwardRequest


def test_weighted_random_walk_uses_bond_orders_and_row_normalization():
    mol = Chem.MolFromSmiles("CC=O")
    actual = weighted_random_walk_pe(mol, 3)
    transition = torch.tensor([[0., 1., 0.], [1 / 3, 0., 2 / 3], [0., 1., 0.]])
    expected = torch.stack([torch.diagonal(torch.linalg.matrix_power(transition, k))
                            for k in (1, 2, 3)], dim=-1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_isolated_atom_has_real_zero_landing_probability():
    actual = weighted_random_walk_pe(Chem.MolFromSmiles("C"), 14)
    assert actual.shape == (1, 14)
    assert torch.count_nonzero(actual) == 0


@pytest.mark.skipif(not os.getenv("CASMI26_AUTHOR_MS_PRED"), reason="author source/checkpoint integration fixture absent")
def test_real_released_glacier_batch_has_finite_spectra_and_strict_state_dict():
    source = Path(os.environ["CASMI26_AUTHOR_MS_PRED"])
    checkpoint = Path(os.environ["CASMI26_GLACIER_CKPT"])
    model = GlacierTensorBackend("glacier_msg", {"joint": checkpoint}, source, "cpu")
    assert model.runtime["state_dict_strict"]
    rows = model.predict_batch([
        ForwardRequest("public-fixture-a", "CCO", "[M+H]+", 10., 47.0491),
        ForwardRequest("public-fixture-a", "CCO", "[M+H]+", 30., 47.0491),
        ForwardRequest("public-fixture-b", "CC(=O)Oc1ccccc1C(=O)O", "[M+H]+", 30., 181.0495),
    ])
    assert len(rows) == 3
    assert len(model._graphormer_cache) == 2  # Chemistry computed once across CE conditions.
    assert all(row.ndim == 2 and row.shape[1] == 2 and np.isfinite(row).all() for row in rows)
    assert all((row[:, 1] > 0).any() for row in rows)
