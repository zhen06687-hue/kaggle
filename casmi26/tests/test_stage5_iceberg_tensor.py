"""Tensor graph semantics and optional real author-checkpoint/DGL parity."""
from pathlib import Path
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.models.stage5_iceberg_tensor import (AvgPooling, GatedGraphConv, TensorGraph,
    batch_graphs, node_subgraph, scatter, scatter_extreme, scatter_softmax)


def graph():
    value = TensorGraph((torch.tensor([0, 1, 1, 2]), torch.tensor([1, 0, 2, 1])), 3)
    value.ndata = {"h": torch.tensor([[1., 0.], [0., 1.], [1., 1.]]), "n_id": torch.arange(3)}
    value.edata = {"e": torch.eye(2)[[0, 0, 1, 1]], "e_ind": torch.tensor([0, 0, 1, 1])}
    return value


def test_batch_subgraph_preserves_immediate_parent_ids_and_node_feature_labels():
    batched = batch_graphs([graph(), graph()])
    assert batched.batch_num_nodes().tolist() == [3, 3]
    assert batched.batch_num_edges().tolist() == [4, 4]
    sub = node_subgraph(batched, torch.tensor([True, False, True, False, True, True]))
    assert sub.ndata["_ID"].tolist() == [0, 2, 4, 5]
    assert sub.ndata["n_id"].tolist() == [0, 2, 1, 2]
    assert sub.edges()[0].tolist() == [2, 3]
    assert sub.edges()[1].tolist() == [3, 2]
    nested = node_subgraph(sub, [1, 2, 3])
    assert nested.ndata["_ID"].tolist() == [1, 2, 3]
    assert nested.ndata["n_id"].tolist() == [2, 1, 2]


def test_average_pooling_and_local_scope_restore_original_features():
    value = batch_graphs([graph(), graph()])
    expected = torch.tensor([[2 / 3, 2 / 3], [2 / 3, 2 / 3]])
    assert torch.allclose(AvgPooling()(value, value.ndata["h"]), expected)
    assert "_pool" not in value.ndata
    original = value.ndata["h"]
    with value.local_scope():
        value.ndata["h"] = original * 2
    assert value.ndata["h"] is original


def test_ggnn_matches_direct_edge_type_linear_sum_gru_equations():
    torch.manual_seed(7)
    value = graph()
    model = GatedGraphConv(2, 2, 3, 2)
    actual = model(value, value.ndata["h"], value.edata["e_ind"])
    expected = value.ndata["h"].clone()
    for _ in range(3):
        incoming = torch.zeros_like(expected)
        for source, target, edge_type in zip(value.src, value.dst, value.edata["e_ind"]):
            incoming[target] += model.linears[edge_type](expected[source])
        expected = model.gru(incoming, expected)
    torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)


def test_scatter_sum_min_max_and_group_softmax_with_missing_groups():
    values = torch.tensor([[1., 4., 2., -1.], [2., 2., 0., 0.]])
    indices = torch.tensor([[0, 0, 2, 2], [1, 1, 2, 2]])
    sums = scatter(values, indices, dim=-1, dim_size=4)
    assert sums.tolist() == [[5., 0., 1., 0.], [0., 4., 0., 0.]]
    maximum, arg = scatter_extreme(values, indices, dim=-1, dim_size=4, reduce="max")
    assert maximum.tolist() == [[4., 0., 2., 0.], [0., 2., 0., 0.]]
    assert arg[0].tolist() == [1, 4, 2, 4]
    probability = scatter_softmax(values, indices, dim=-1, dim_size=4)
    expected = torch.stack([torch.cat((row[:2].softmax(0), row[2:].softmax(0))) for row in values])
    torch.testing.assert_close(probability, expected)
    minimum, _ = scatter_extreme(torch.tensor([4, 2, 8]), torch.tensor([1, 1, 3]),
        dim=0, dim_size=5, reduce="min")
    assert minimum.tolist() == [0, 2, 0, 8, 0]


def _real_assets():
    folder = os.environ.get("CASMI26_FORWARD_RESEARCH")
    if not folder:
        pytest.skip("Real author weights require an explicit local research directory")
    root = Path(folder)
    source = root / "source/ms-pred-e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6"
    return source, {"gen": root / "iceberg_msg_all/gen/best.ckpt",
        "inten": root / "iceberg_msg_all/inten_contr/best.ckpt"}


def requests():
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    structures = ["CCOC(=O)c1ccccc1", "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
        "OC1OC(CO)C(O)C(O)C1O", "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
        "Nc1ccc(Cl)cc1", "CC(O)C(=O)O"]
    return [SimpleNamespace(smiles=text, collision_energy_ev=15. + index * 7,
        precursor_mz=ExactMolWt(Chem.MolFromSmiles(text)) + 1.00727647,
        adduct="[M+H]+", instrument="QTOF") for index, text in enumerate(structures)]


def test_real_checkpoint_cpu_smoke_has_finite_nonzero_condition_dependent_spectra():
    from src.models.stage5_iceberg_tensor import IcebergTensorBackend
    source, checkpoints = _real_assets()
    backend = IcebergTensorBackend("iceberg_msg_all", checkpoints, source, "cpu")
    outputs = backend.predict_batch(requests())
    assert len(outputs) == 6
    for spectrum in outputs:
        assert spectrum.ndim == 2 and spectrum.shape[1] == 2
        assert np.isfinite(spectrum).all() and spectrum[:, 1].max() > 0
        assert (spectrum[:, 1] >= 0).all()
    assert backend.runtime["generation_parameters"] == 3637718
    assert backend.runtime["intensity_parameters"] == 3427745


def test_real_checkpoint_native_dgl_full_spectrum_parity():
    from src.models.stage5_iceberg_tensor import IcebergTensorBackend
    source, checkpoints = _real_assets()
    pytest.importorskip("dgl")
    tensor = IcebergTensorBackend("iceberg_msg_all", checkpoints, source, "cpu")
    reference = IcebergTensorBackend("iceberg_msg_all", checkpoints, source, "cpu", native_dgl_reference=True)
    actual, expected = tensor.predict_batch(requests()), reference.predict_batch(requests())
    for produced, original in zip(actual, expected):
        np.testing.assert_allclose(produced, original, atol=2e-6, rtol=2e-5)
