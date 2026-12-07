"""Coverage/resume and fingerprint-gradient regression tests; no GPU claim."""
from dataclasses import asdict
from types import SimpleNamespace
import hashlib
import json

import numpy as np
import pytest
import torch

from src.models.stage4_losses import (debiased_fingerprint_logits, fingerprint_metrics,
    weighted_fingerprint_loss, stage4_retrieval_loss, fingerprint_gradient_probe)
from src.pipeline.stage4_training import (Stage4RetrieverTrainingConfig, TrainingWindow,
    allowed_phase_rows, build_training_windows, window_batch_indices, epoch_index_batches,
    validate_epoch_cursor, validate_stage4_retriever_resume, molecule_pool_sha256,
    completed_training_phases, _validate_molecules)


def molecule(key, rows, *, domain=(), natural=()):
    return SimpleNamespace(key=key, smiles='C' + key, row_ids=list(rows),
        domain_row_ids=list(domain), natural_row_ids=list(natural), exact_mass=120., formula='C8H24')


def test_epoch_schedule_is_exact_no_replacement_and_resume_is_the_same_suffix():
    full = list(epoch_index_batches(517, 256, seed=19, epoch=2))
    assert list(map(len, full)) == [256, 256, 5]
    assert sorted(sum(full, [])) == list(range(517))
    assert list(epoch_index_batches(517, 256, seed=19, epoch=2, start_batch=1)) == full[1:]
    assert full == list(epoch_index_batches(517, 256, seed=19, epoch=2))
    assert full != list(epoch_index_batches(517, 256, seed=19, epoch=3))
    assert full != list(epoch_index_batches(517, 256, seed=19, epoch=2, phase='formula'))


def test_full_spectral_epoch_does_not_omit_more_than_sixteen_observations():
    molecules = [molecule('a', range(71), domain=(0, 1), natural=(2,)),
                 molecule('b', range(71, 79), domain=(71,), natural=(72, 73))]
    windows = build_training_windows(molecules, phase='pretrain', max_spectra=16, seed=1, epoch=0)
    for index, item in enumerate(molecules):
        covered = [r for w in windows if w.molecule_index == index for r in w.row_ids]
        assert sorted(covered) == item.row_ids
        assert len(covered) == len(set(covered))
    assert all(1 <= len(w.row_ids) <= 16 for w in windows)
    next_epoch = build_training_windows(molecules, phase='pretrain', max_spectra=16, seed=1, epoch=1)
    assert windows != next_epoch
    assert sorted(r for w in next_epoch for r in w.row_ids) == list(range(79))
    domain = build_training_windows(molecules, phase='domain_finetune', max_spectra=16, seed=1, epoch=0)
    assert sorted(r for w in domain for r in w.row_ids) == [0, 1, 2, 71, 72, 73]


def test_bucketed_batches_keep_every_window_and_final_singleton():
    windows = [TrainingWindow(i, tuple(range(n))) for i, n in enumerate([1, 1, 2, 3, 4, 5, 8, 9, 16])]
    batches = window_batch_indices(windows, 2, seed=13, epoch=1, phase='pretrain')
    assert sorted(sum(batches, [])) == list(range(len(windows)))
    assert len(sum(batches, [])) == len(set(sum(batches, [])))
    assert any(len(batch) == 1 for batch in batches)
    assert window_batch_indices(windows, 2, seed=13, epoch=1, phase='pretrain', start_batch=2) == batches[2:]
    for batch in batches:
        assert len({1 << (len(windows[i].row_ids) - 1).bit_length() for i in batch}) == 1


def test_domain_pool_never_includes_other_observations_or_empty_phase():
    m = molecule('a', [0, 1, 2], domain=[1], natural=[1, 2])
    assert allowed_phase_rows(m, 'domain_finetune') == [1, 2]
    with pytest.raises(ValueError, match='no eligible'):
        build_training_windows([molecule('b', [3])], phase='domain_finetune', max_spectra=16, seed=1, epoch=0)


@pytest.mark.parametrize('progress', [
    {'phase_index': 0, 'epoch_index': 0, 'next_batch': 1, 'optimizer_steps': 1},
    {'phase_index': 0, 'epoch_index': 1, 'next_batch': 0, 'optimizer_steps': 3},
    {'phase_index': 1, 'epoch_index': 0, 'next_batch': 0, 'optimizer_steps': 6},
    {'phase_index': 2, 'epoch_index': 0, 'next_batch': 0, 'optimizer_steps': 8},
])
def test_cursor_matches_exact_completed_optimization_steps(progress):
    assert validate_epoch_cursor(progress, phase_epochs=[2, 1], batches_per_epoch=[3, 2]) == progress


@pytest.mark.parametrize('progress', [
    {'phase_index': 0, 'epoch_index': 0, 'next_batch': 3, 'optimizer_steps': 3},
    {'phase_index': 1, 'epoch_index': 0, 'next_batch': 0, 'optimizer_steps': 5},
    {'phase_index': 2, 'epoch_index': 0, 'next_batch': 1, 'optimizer_steps': 9},
    {'phase_index': True, 'epoch_index': 0, 'next_batch': 0, 'optimizer_steps': 6},
    {'phase_index': 0, 'epoch_index': 2, 'next_batch': 0, 'optimizer_steps': 6},
])
def test_wrong_epoch_cursor_cannot_skip_or_double_train_examples(progress):
    with pytest.raises(ValueError):
        validate_epoch_cursor(progress, phase_epochs=[2, 1], batches_per_epoch=[3, 2])


def test_resume_rejects_fold_recipe_source_or_pool_change():
    cfg = Stage4RetrieverTrainingConfig()
    binding = {'excluded_training_folds': [0]}
    state = {'format': 'casmi26-stage4-retriever-training-state-v1', 'config': asdict(cfg),
        'training_provenance': binding, 'molecule_pool_sha256': 'a' * 64,
        'implementation_binding': {'source': 'b' * 64},
        'completed_phases': [], 'epoch_coverage': [],
        'training_progress': {'phase_index': 0, 'epoch_index': 0, 'next_batch': 1, 'optimizer_steps': 1}}
    assert validate_stage4_retriever_resume(state, cfg, binding, 'a' * 64, [2, 3], {'source': 'b' * 64})
    for field, value in [('training_provenance', {'excluded_training_folds': [1]}),
                         ('molecule_pool_sha256', 'c' * 64),
                         ('implementation_binding', {'source': 'd' * 64})]:
        with pytest.raises(ValueError):
            validate_stage4_retriever_resume({**state, field: value}, cfg, binding, 'a' * 64, [2, 3], {'source': 'b' * 64})
    with pytest.raises(ValueError):
        validate_stage4_retriever_resume(state, Stage4RetrieverTrainingConfig(batch_size=512),
            binding, 'a' * 64, [2, 3], {'source': 'b' * 64})


def test_resume_cannot_claim_completed_epochs_without_actual_coverage():
    cfg = Stage4RetrieverTrainingConfig()
    state = {'format': 'casmi26-stage4-retriever-training-state-v1', 'config': asdict(cfg),
        'training_provenance': {}, 'molecule_pool_sha256': 'a', 'implementation_binding': {},
        'completed_phases': [], 'epoch_coverage': [],
        'training_progress': {'phase_index': 0, 'epoch_index': 1, 'next_batch': 0, 'optimizer_steps': 2}}
    with pytest.raises(ValueError, match='coverage'):
        validate_stage4_retriever_resume(state, cfg, {}, 'a', [2, 3], {})


def test_full_pool_binding_changes_for_any_spectrum_or_domain_change():
    m = molecule('a', [0, 1], domain=[1])
    initial = molecule_pool_sha256([m])
    assert initial != molecule_pool_sha256([molecule('a', [0, 2], domain=[2])])
    assert initial != molecule_pool_sha256([molecule('a', [0, 1], domain=[])])


def test_training_rows_cannot_overlap_molecules_or_escape_the_observed_cache():
    _validate_molecules([molecule('a', [0, 1]), molecule('b', [2])], 3)
    for rows in ([molecule('a', [0]), molecule('b', [0])],
                 [molecule('a', [3])], [molecule('a', [0], domain=[1])]):
        with pytest.raises(ValueError):
            _validate_molecules(rows, 3)


@pytest.mark.parametrize('updates', [{'batch_size': 128}, {'pretrain_epochs': 5},
                                    {'pretrain_epochs': 9}, {'finetune_epochs': 2},
                                    {'pretrain_epochs': 6.5}, {'batch_size': True}])
def test_formal_recipe_never_silently_reduces_batch_or_epochs(updates):
    with pytest.raises(ValueError):
        Stage4RetrieverTrainingConfig(**updates).validate()


def test_smoke_cannot_be_loaded_as_formal_even_if_all_phase_cursors_complete():
    assert completed_training_phases(2, smoke=True) == []
    assert completed_training_phases(2, smoke=False) == ['pretrain', 'domain_finetune']
    Stage4RetrieverTrainingConfig(batch_size=2, pretrain_epochs=1, finetune_epochs=1, smoke_steps=1).validate()


def test_positive_weight_really_scales_rare_positive_gradient_twentyfold():
    targets = torch.tensor([[1., 0., 0., 0.]])
    weighted = torch.full((1, 4), -4.6, requires_grad=True)
    base = weighted.detach().clone().requires_grad_()
    a = weighted_fingerprint_loss(weighted, targets, pos_weight=20., tanimoto_weight=0., cosine_weight=0.)['loss']
    b = weighted_fingerprint_loss(base, targets, pos_weight=1., tanimoto_weight=0., cosine_weight=0.)['loss']
    a.backward(); b.backward()
    assert weighted.grad[0, 0].abs() == pytest.approx(float(base.grad[0, 0].abs() * 20))
    assert weighted.grad[0, 1] == pytest.approx(float(base.grad[0, 1]))
    assert float(a.detach()) > float(b.detach())


def test_sparse_fingerprint_objective_and_shared_gradient_remain_finite_and_nonzero():
    torch.manual_seed(12)
    shared = torch.nn.Parameter(torch.randn(4, 6))
    z = torch.nn.functional.normalize(shared @ torch.randn(6, 3), dim=-1)
    mol = torch.nn.functional.normalize(torch.randn(4, 3), dim=-1)
    fp = shared @ torch.randn(6, 4263)
    target = torch.zeros(4, 4263); target[:, :64] = 1
    losses = stage4_retrieval_loss(z, mol, fp, target)
    probe = fingerprint_gradient_probe(losses, shared)
    assert probe['fingerprint_shared_gradient_l2'] > 0
    assert probe['retrieval_shared_gradient_l2'] > 0
    assert np.isfinite(probe['fingerprint_to_retrieval_shared_gradient_ratio'])
    losses['loss'].backward()
    assert torch.isfinite(shared.grad).all() and shared.grad.norm() > 0


def test_same_molecule_windows_do_not_become_contrastive_false_negatives():
    z = torch.tensor([[1., 0.], [1., 0.]])
    fp = torch.zeros(2, 4, requires_grad=True)
    targets = torch.tensor([[1., 0., 0., 0.]] * 2)
    masked = stage4_retrieval_loss(z, z, fp, targets, identity_labels=torch.tensor([3, 3]))
    unmasked = stage4_retrieval_loss(z, z, fp, targets, identity_labels=torch.tensor([3, 4]))
    assert float(masked['info_nce']) == pytest.approx(0.)
    assert float(unmasked['info_nce']) == pytest.approx(np.log(2))


def test_fingerprint_metrics_measure_known_rankings_and_safe_empty_targets():
    logits = torch.tensor([[9., 3., -2., -3.], [1., 0., -1., -2.]])
    target = torch.tensor([[1., 0., 1., 0.], [0., 0., 0., 0.]])
    value = fingerprint_metrics(logits, target)
    assert value['positive_bit_recall_at_half'] == pytest.approx(.5)
    assert value['sample_average_precision'] == pytest.approx((1 + 2/3) / 4)
    assert torch.allclose(debiased_fingerprint_logits(logits), logits - np.log(20))


def test_large_correct_logits_make_similarity_losses_small():
    target = torch.tensor([[1., 0., 1., 0.]])
    correct = weighted_fingerprint_loss(torch.where(target > .5, 12., -12.), target)
    wrong = weighted_fingerprint_loss(torch.where(target > .5, -12., 12.), target)
    assert float(correct['soft_tanimoto']) < 1e-4
    assert float(correct['soft_cosine']) < 1e-4
    assert float(correct['loss']) < float(wrong['loss'])


def test_capacity_smoke_preserves_formal_recipe_and_cannot_publish_formal_status(tmp_path, monkeypatch):
    from src.pipeline import stage4_training as S
    seen = {}
    def fake_train(molecules, store, output, config, **kwargs):
        seen['config'] = config
        return {'formal_training_completed': False, 'completed_phases': [],
            'history': [{'actual_batch_size': 256}], 'synthetic_fixture': True}
    monkeypatch.setattr(S, 'train_stage4_retriever_fold', fake_train)
    report = S.run_stage4_retriever_smoke([], None, tmp_path, training_provenance={}, steps=4)
    cfg = seen['config']
    assert (cfg.batch_size, cfg.pretrain_epochs, cfg.finetune_epochs, cfg.smoke_steps) == (256, 6, 3, 4)
    assert report['status'] == 'STAGE4_RETRIEVER_GPU_SMOKE_ONLY'
    assert report['release_eligible'] is False and report['actual_full_configured_batch_observed'] is True
    with pytest.raises(ValueError, match='batch 256'):
        S.run_stage4_retriever_smoke([], None, tmp_path, S.Stage4RetrieverTrainingConfig(batch_size=128),
                                    training_provenance={})


def audit_fixture(tmp_path, molecules):
    import polars as pl
    from src.utils.artifacts import sha256_file
    ids = tmp_path / 'train_indices.parquet'
    pl.DataFrame({'row_id': [r for m in molecules for r in m.row_ids]}).write_parquet(ids)
    audit = {'training_indices_path': str(ids), 'excluded_training_folds': [0],
        'train_spectra': sum(len(m.row_ids) for m in molecules), 'train_molecules': len(molecules),
        'metadata_sha256': 'b' * 64, 'train_indices_sha256': sha256_file(ids),
        'official_identity_overlap': 0, 'legacy_identity_overlap': 0, 'exact_spectrum_overlap': 0}
    path = tmp_path / 'fold_training_audit.json';path.write_text(json.dumps(audit))
    return {'training_audit_sha256': sha256_file(path), 'train_indices_sha256': sha256_file(ids),
        'metadata_sha256': 'b' * 64, 'excluded_training_folds': [0]}


def test_formal_pool_is_the_actual_audited_row_set_not_a_smoke_subset(tmp_path):
    from src.pipeline.stage4_training import verify_audited_molecule_pool
    molecules = [molecule('a', [0, 1]), molecule('b', [2, 3])]
    provenance = audit_fixture(tmp_path, molecules)
    verified = verify_audited_molecule_pool(molecules, tmp_path, provenance, smoke=False)
    assert verified['formal_full_pool_verified'] is True
    with pytest.raises(ValueError, match='subset'):
        verify_audited_molecule_pool(molecules[:1], tmp_path, provenance, smoke=False)
    assert verify_audited_molecule_pool(molecules[:1], tmp_path, provenance, smoke=True)['scope'] == 'audited_subset_smoke'
    with pytest.raises(ValueError, match='exceed'):
        verify_audited_molecule_pool([molecule('c', [4])], tmp_path, provenance, smoke=True)


def test_formal_pool_requires_adjacent_verifiable_audit(tmp_path):
    from src.pipeline.stage4_training import verify_audited_molecule_pool
    with pytest.raises(FileNotFoundError):
        verify_audited_molecule_pool([molecule('a', [0])], tmp_path, {}, smoke=False)
    assert verify_audited_molecule_pool([molecule('a', [0])], tmp_path, {}, smoke=True)['formal_full_pool_verified'] is False


def test_completed_resume_reuses_weight_bytes_without_cuda_or_reserialization(tmp_path, monkeypatch):
    """Mock CUDA availability only; this returns before constructing a model."""
    from src.pipeline import stage4_training as S
    from src.pipeline import stage3
    from src.utils.artifacts import sha256_file
    molecules = [molecule(str(i), [i], domain=[i]) for i in range(256)]
    provenance = audit_fixture(tmp_path, molecules)
    cache = tmp_path / 'cache';cache.mkdir();(cache / 'manifest.json').write_text('{}')
    provenance.update(raw_train_sha256='c' * 64,
        observed_cache_manifest_sha256=sha256_file(cache / 'manifest.json'))
    store = SimpleNamespace(root=cache, hashes_verified=True, manifest={'rows':256, 'raw_sha256':'c'*64})
    cfg = S.Stage4RetrieverTrainingConfig()
    target = {'molecules':256, 'spectra':256, 'windows':256}
    coverage = [{'phase': phase, 'epoch': epoch + 1, 'molecules_covered':256,
        'spectra_covered':256, 'training_windows':256, 'expected':target,
        'all_molecules_covered':True, 'all_spectra_covered':True}
        for phase, n in [('pretrain',6),('domain_finetune',3)] for epoch in range(n)]
    binding = {'synthetic_test': 'd' * 64}
    diagnostic_sha = S.molecule_pool_sha256([])
    state = {'format':'casmi26-stage4-retriever-training-state-v1','config':asdict(cfg),
        'training_provenance':provenance,'molecule_pool_sha256':S.molecule_pool_sha256(molecules),
        'implementation_binding':binding,'diagnostic_pool_sha256':diagnostic_sha,
        'training_progress':{'phase_index':2,'epoch_index':0,'next_batch':0,'optimizer_steps':9},
        'completed_phases':['pretrain','domain_finetune'],'epoch_coverage':coverage,
        'epoch_windows_seen':0,'epoch_seen_rows':torch.zeros(256,dtype=torch.bool),
        'epoch_seen_molecules':torch.zeros(256,dtype=torch.bool),
        'total_window_presentations':2304,'total_spectrum_presentations':2304}
    resume = tmp_path / 'training_state.pt';torch.save(state,resume)
    weights = tmp_path / 'retriever_weights.pt';weights.write_bytes(b'synthetic-weight-byte-identity')
    report = {'formal_training_completed':True,'config':asdict(cfg),
        'training_provenance':provenance,'molecule_pool_sha256':S.molecule_pool_sha256(molecules),
        'implementation_binding':binding,'diagnostic_pool_sha256':diagnostic_sha,
        'optimizer_steps':9,'epoch_coverage':coverage,'checkpoint_sha256':sha256_file(weights)}
    (tmp_path / 'training_report.json').write_text(json.dumps(report))
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'is_bf16_supported',lambda:True)
    monkeypatch.setattr(S,'_implementation_binding',lambda:binding)
    monkeypatch.setattr(stage3,'atomic_torch_save',lambda *a,**k:pytest.fail('completed weights must not be rewritten'))
    before = (weights.read_bytes(), weights.stat().st_mtime_ns)
    reused = S.train_stage4_retriever_fold(molecules,store,tmp_path,cfg,
        training_provenance=provenance,resume_path=resume)
    assert reused['reuse_verified_no_weight_rewrite'] is True
    assert (weights.read_bytes(), weights.stat().st_mtime_ns) == before
