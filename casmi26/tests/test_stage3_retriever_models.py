"""Batch invariance, chemistry invariance and training-gradient contracts."""
import torch

from src.models.jestr_mist_retriever import (
    HierarchicalSpectrumEncoder, MolecularGraphEncoder, molecular_graph_batch,
    domain_training_weights, retrieval_multitask_loss,
)


def tiny_encoder():
    return HierarchicalSpectrumEncoder(d_model=32, num_layers=2, aggregation_layers=2,
                                       embedding_dim=16, fingerprint_dim=4263,
                                       heads=4, dropout=0., n_frequencies=8)


def test_fp32_batch1_vs_32_and_adversarial_padding_are_invariant():
    torch.manual_seed(391)
    torch.set_num_threads(2)
    model = tiny_encoder().eval().float()
    mz = torch.tensor([[[71.0123, 100.9912, 150.0528]]])
    intensity = torch.tensor([[[.6, 1., .2]]])
    metadata = torch.randn(1, 1, 8)
    precursor = torch.tensor([[201.042]])
    mask = torch.ones_like(mz, dtype=torch.bool)
    kwargs = dict(mz=mz, intensity=intensity, peak_mask=mask, metadata=metadata,
                  precursor_mz=precursor, spectrum_mask=torch.ones(1, 1, dtype=torch.bool))
    with torch.no_grad():
        alone = model(**kwargs)
        # Other batch members vary from 1 to 4 spectra and 1 to 41 peaks.
        mixed_mz = torch.rand(32, 4, 41) * 700
        mixed_intensity = torch.rand_like(mixed_mz)
        mixed_peak_mask = torch.arange(41)[None, None, :] < torch.randint(1, 42, (32, 4, 1))
        mixed_spec_mask = torch.arange(4)[None, :] < torch.randint(1, 5, (32, 1))
        mixed_peak_mask &= mixed_spec_mask.unsqueeze(-1)
        mixed_meta = torch.randn(32, 4, 8)
        mixed_precursor = torch.full((32, 4), 800.)
        mixed_spec_mask[0] = torch.tensor([True, False, False, False])
        mixed_peak_mask[0] = False
        mixed_peak_mask[0, 0, :3] = True
        mixed_mz[0] = torch.nan
        mixed_intensity[0] = torch.nan
        mixed_mz[0, 0, :3] = mz[0, 0]
        mixed_intensity[0, 0, :3] = intensity[0, 0]
        mixed_meta[0] = torch.nan
        mixed_meta[0, 0] = metadata[0, 0]
        mixed_precursor[0] = torch.nan
        mixed_precursor[0, 0] = precursor[0, 0]
        mixed = model(mixed_mz, mixed_intensity, mixed_peak_mask,
                      mixed_precursor, mixed_meta, mixed_spec_mask)
    for head in ('embedding', 'fingerprint_logits'):
        difference = (alone[head][0] - mixed[head][0]).abs().max().item()
        assert difference < 1e-5, (head, difference)
    assert torch.allclose(mixed['embedding'].norm(dim=-1), torch.ones(32), atol=1e-6)


def test_set_aggregation_ignores_spectrum_order_and_padded_peaks():
    torch.manual_seed(31)
    model = tiny_encoder().eval()
    mz = torch.rand(2, 3, 7) * 150
    intensity = torch.rand_like(mz)
    mask = torch.ones_like(mz, dtype=torch.bool)
    precursor = torch.ones(2, 3) * 300
    meta = torch.randn(2, 3, 8)
    spec = torch.ones(2, 3, dtype=torch.bool)
    order = torch.tensor([2, 0, 1])
    with torch.no_grad():
        a = model(mz, intensity, mask, precursor, meta, spec)
        b = model(mz[:, order], intensity[:, order], mask[:, order],
                  precursor[:, order], meta[:, order], spec[:, order])
    for head in a:
        assert (a[head] - b[head]).abs().max() < 1e-5


def test_molecular_graph_uses_same_stereofree_tautomer_and_no_text_order():
    torch.manual_seed(82)
    model = MolecularGraphEncoder(hidden=32, embedding_dim=16, layers=2).eval()
    batch = molecular_graph_batch(['C[C@H](O)C(=O)O', 'OC(=O)[C@@H](O)C',
                                   'CC(=O)CC', 'C=C(O)CC'])
    with torch.no_grad():
        embedding = model(**batch)
    assert batch['node_features'].shape[-1] == 32
    assert batch['edge_features'].shape[-1] == 8
    assert batch['fingerprints'].shape[-1] == 4263
    assert torch.allclose(embedding[0], embedding[1], atol=1e-6)
    assert torch.allclose(embedding[2], embedding[3], atol=1e-6)
    assert torch.allclose(embedding.norm(dim=-1), torch.ones(4), atol=1e-6)


def test_combined_objective_backpropagates_to_both_towers_and_hard_negatives():
    torch.manual_seed(3)
    spectrum = torch.randn(3, 16, requires_grad=True)
    molecule = torch.randn(3, 16, requires_grad=True)
    negatives = torch.randn(3, 15, 16, requires_grad=True)
    logits = torch.randn(3, 10, requires_grad=True)
    result = retrieval_multitask_loss(
        torch.nn.functional.normalize(spectrum, dim=-1),
        torch.nn.functional.normalize(molecule, dim=-1), logits,
        torch.randint(0, 2, (3, 10)).float(),
        torch.nn.functional.normalize(negatives, dim=-1),
        identity_labels=torch.tensor([0, 0, 1]))
    assert torch.isfinite(result['loss'])
    result['loss'].backward()
    for value in (spectrum, molecule, negatives, logits):
        assert value.grad is not None
        assert torch.isfinite(value.grad).all()
        assert value.grad.abs().sum() > 0


def test_enveda_timstof_weight_excludes_other_sources_and_instruments():
    weights = domain_training_weights(['Enveda', 'GNPS', 'Enveda'],
                                      ['timsTOF Pro', 'timsTOF', 'Orbitrap'])
    assert weights.tolist() == [5., 1., 1.]


def test_original_net_neutral_components_and_unknown_atoms_preserve_graph_identity():
    import pytest
    torch.manual_seed(93)
    model = MolecularGraphEncoder(hidden=32, embedding_dim=16, layers=2).eval()
    salt = 'C[N+](C)(C)C.[Cl-]'
    batch = molecular_graph_batch([salt, '[Cl-].C[N+](C)(C)C', '[Na+].[Cl-]'])
    # No largest-fragment selection: both isolated salt atoms remain present.
    assert (batch['batch'] == 2).sum() == 2
    sodium = batch['node_features'][batch['batch'] == 2]
    assert ((sodium[:, :10].sum(-1) == 0) & (sodium[:, 20] > 0)).any()
    with torch.no_grad():
        output = model(**batch)
    assert torch.isfinite(output).all()
    assert torch.allclose(output[0], output[1], atol=1e-6)
    with pytest.raises(ValueError, match='single-component'):
        molecular_graph_batch([salt], require_single_component=True)
    with pytest.raises(ValueError, match='unsupported graph element'):
        molecular_graph_batch(['[Na+].[Cl-]'], allow_unknown_elements=False)


def test_structural_cache_is_bounded_policy_keyed_and_return_mutations_are_isolated():
    import pytest
    from src.models.jestr_mist_retriever import (configure_molecular_graph_cache,
        molecular_graph_cache_info, clear_molecular_graph_cache)
    configure_molecular_graph_cache(2)
    try:
        text = ['CCO', 'c1ccccc1']
        original = molecular_graph_batch(text)
        saved = {key: value.clone() for key, value in original.items()}
        assert molecular_graph_cache_info().currsize == 2
        for value in original.values():
            value.fill_(0)
        again = molecular_graph_batch(text)
        for key in saved:
            assert torch.equal(saved[key], again[key])
        assert molecular_graph_cache_info().hits >= 2
        molecular_graph_batch(['CCCO'])
        assert molecular_graph_cache_info().currsize == 2
        molecular_graph_batch(['[Na+].[Cl-]'])
        # A cached permissive result cannot bypass either stricter policy flag.
        with pytest.raises(ValueError, match='unsupported graph element'):
            molecular_graph_batch(['[Na+].[Cl-]'], allow_unknown_elements=False)
        with pytest.raises(ValueError, match='single-component'):
            molecular_graph_batch(['[Na+].[Cl-]'], require_single_component=True)
    finally:
        configure_molecular_graph_cache(32768)
        clear_molecular_graph_cache()


def test_graph_cache_cannot_hide_bad_input_policy_types_or_changed_rdkit_version(monkeypatch):
    import pytest
    import rdkit
    with pytest.raises(ValueError, match='sequence'):
        molecular_graph_batch('CCO')
    with pytest.raises(ValueError, match='booleans'):
        molecular_graph_batch(['CCO'], allow_unknown_elements='False')
    molecular_graph_batch(['CCO'])
    monkeypatch.setattr(rdkit, '__version__', 'unsupported')
    with pytest.raises(RuntimeError, match='RDKit'):
        molecular_graph_batch(['CCO'])  # Cached structural bytes cannot bypass pin.


def test_graph_cache_preserve_existing_keeps_hits_only_at_same_capacity():
    from src.models.jestr_mist_retriever import configure_molecular_graph_cache,molecular_graph_cache_info
    configure_molecular_graph_cache(2)
    try:
        molecular_graph_batch(['CCO'])
        configure_molecular_graph_cache(2, preserve_existing=True)
        assert molecular_graph_cache_info().currsize == 1
        molecular_graph_batch(['CCO'])
        assert molecular_graph_cache_info().hits == 1
        configure_molecular_graph_cache(3, preserve_existing=True)
        assert molecular_graph_cache_info().currsize == 0
        molecular_graph_batch(['CCO'])
        configure_molecular_graph_cache(3)
        assert molecular_graph_cache_info().currsize == 0
    finally:
        configure_molecular_graph_cache(32768)
