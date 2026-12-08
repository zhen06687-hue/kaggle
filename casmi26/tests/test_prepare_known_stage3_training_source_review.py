"""Evidence-join unit fixtures, never original training/execution evidence."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

MODULE = (Path(__file__).resolve().parents[1] / 'scripts' / 'prepare_known_stage3_training_source_review.py')


def module():
    spec = importlib.util.spec_from_file_location('known_stage3_review_unit', MODULE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fixture(tmp_path, kind='retriever'):
    m = module()
    name = 'fold_0_' + kind
    checkpoint = {'path': f'stage3/models/fold_0/{kind}/{kind}_weights.pt',
        'sha256': m.ALLOWLIST[name], 'bytes': 10, 'role': 'deployment_checkpoint_hash_only',
        'used_for_deployment': True, 'used_for_current_evaluation': True}
    provenance = {'raw_train_sha256': m.RAW_SHA, 'excluded_training_folds': [0], 'training_audit_sha256': '2'*64}
    training = {'checkpoint_sha256': m.ALLOWLIST[name], 'training_provenance': provenance,
        'optimizer_steps': 12000 if kind=='retriever' else 10000,
        'config': {'pretrain_steps': 10000, 'finetune_steps': 2000} if kind=='retriever' else {'steps': 10000},
        'history': [{'step': 1, 'optimizer_steps': 1, 'loss': 4.0},
                    {'step': 2000, 'optimizer_steps': 12000, 'loss': 1.5}] if kind=='retriever' else
                   [{'step': 0, 'loss': 4.0}, {'step': 9980, 'loss': 1.5}]}
    if kind == 'formula':
        provenance['spectrum_initialization'] = {'checkpoint_sha256': m.ALLOWLIST['fold_0_retriever'],
            'raw_train_sha256': m.RAW_SHA, 'excluded_training_folds': [0]}
        training['excluded_training_folds'] = [0]
        training['init_spectrum_checkpoint_sha256'] = m.ALLOWLIST['fold_0_retriever']
    wrapper = {'context': 'fold_0', 'kind': kind, 'used_for_deployment': True, 'production_all_clean': False,
        'checkpoint': checkpoint, 'training': training, 'audit': {'excluded_training_folds': [0]},
        'report_sha256': '1'*64, 'audit_sha256': '2'*64}
    p = tmp_path/(name+'.json')
    p.write_text(json.dumps(wrapper))
    actual = m.actual(p)
    inventory = {'checkpoints': [copy.deepcopy(checkpoint)], 'evidence_sources': [
        {'path': f'stage3/models/fold_0/{kind}/report.json', 'role': 'training_report_projected', 'sha256': '1'*64},
        {'path': f'stage3/models/fold_0/{kind}/audit.json', 'role': 'training_audit_projected', 'sha256': '2'*64}]}
    files = [{'path': 'training/'+name+'.json', 'sha256': actual['sha256'], 'bytes': actual['bytes']}]
    payload, archive = {'files': copy.deepcopy(files)}, {'files': copy.deepcopy(files)}
    return m, name, wrapper, actual, inventory, payload, archive


@pytest.mark.parametrize('kind', ['retriever', 'formula'])
def test_record_join_keeps_code_gap_explicit_without_models(tmp_path, kind):
    m, name, wrapper, actual, inv, payload, archive = fixture(tmp_path, kind)
    row = m.review_record(name, wrapper, actual, inv, payload, archive)
    assert row['checkpoint_sha256'] == m.ALLOWLIST[name]
    assert row['excluded_training_folds'] == [0]
    assert row['actual_optimizer_steps'] > 0 and row['history_entries'] == 2
    assert row['code_evidence_scope'] == 'preserved reproduction sources; original per-checkpoint execution digest absent'
    assert not row['checkpoint_bytes_rehashed_by_this_review']
    assert not row['original_report_bytes_rehashed_by_this_review']


def test_unknown_checkpoint_cannot_be_admitted_by_known_directory_prefix(tmp_path):
    m, name, wrapper, actual, inv, payload, archive = fixture(tmp_path)
    wrapper['checkpoint']['sha256'] = wrapper['training']['checkpoint_sha256'] = 'e'*64
    inv['checkpoints'][0]['sha256'] = 'e'*64
    with pytest.raises(ValueError, match='SHA mismatch|unknown weight'):
        m.review_record(name, wrapper, actual, inv, payload, archive)
    with pytest.raises(ValueError, match='outside the exact'):
        m.review_record('fold_99_retriever', wrapper, actual, inv, payload, archive)


def test_inventory_and_training_checkpoint_fields_must_match(tmp_path):
    m, name, wrapper, actual, inv, payload, archive = fixture(tmp_path)
    wrapper['training']['checkpoint_sha256'] = 'f'*64
    with pytest.raises(ValueError, match='Checkpoint/wrapper/training'):
        m.review_record(name, wrapper, actual, inv, payload, archive)
    wrapper['training']['checkpoint_sha256'] = m.ALLOWLIST[name]
    inv['checkpoints'][0]['sha256'] = 'f'*64
    with pytest.raises(ValueError, match='inventory/wrapper'):
        m.review_record(name, wrapper, actual, inv, payload, archive)


@pytest.mark.parametrize('field,value', [('raw_train_sha256','f'*64),('excluded_training_folds',[])])
def test_raw_source_and_fold_exclusion_are_mandatory(tmp_path, field, value):
    m, name, wrapper, actual, inv, payload, archive = fixture(tmp_path)
    wrapper['training']['training_provenance'][field] = value
    with pytest.raises(ValueError, match='raw source or excluded-fold'):
        m.review_record(name, wrapper, actual, inv, payload, archive)


def test_training_requires_positive_steps_and_finite_history(tmp_path):
    m, name, wrapper, actual, inv, payload, archive = fixture(tmp_path)
    wrapper['training']['optimizer_steps'] = 0
    with pytest.raises(ValueError, match='Positive actual'):
        m.review_record(name, wrapper, actual, inv, payload, archive)
    wrapper['training']['optimizer_steps'] = 12000
    wrapper['training']['history'][0]['loss'] = float('nan')
    with pytest.raises(ValueError, match='finite numeric'):
        m.review_record(name, wrapper, actual, inv, payload, archive)


def test_formula_cannot_substitute_unknown_or_other_fold_parent(tmp_path):
    m, name, wrapper, actual, inv, payload, archive = fixture(tmp_path, 'formula')
    parent = m.ALLOWLIST['fold_1_retriever']
    wrapper['training']['init_spectrum_checkpoint_sha256'] = parent
    wrapper['training']['training_provenance']['spectrum_initialization']['checkpoint_sha256'] = parent
    with pytest.raises(ValueError, match='same-fold known own'):
        m.review_record(name, wrapper, actual, inv, payload, archive)


def test_wrapper_must_be_bound_in_both_public_payload_and_archive_manifest(tmp_path):
    m, name, wrapper, actual, inv, payload, archive = fixture(tmp_path)
    payload['files'][0]['sha256'] = 'f'*64
    with pytest.raises(ValueError, match='public archive leaf'):
        m.review_record(name, wrapper, actual, inv, payload, archive)
    payload['files'][0]['sha256'] = actual['sha256']
    archive['files'].append(copy.deepcopy(archive['files'][0]))
    with pytest.raises(ValueError, match='ambiguous historical'):
        m.review_record(name, wrapper, actual, inv, payload, archive)


def test_arbitrary_or_absent_historical_evidence_has_no_success_output(tmp_path):
    m = module()
    from types import SimpleNamespace
    args = SimpleNamespace(public_root=tmp_path/'missing', archive_manifest=tmp_path/'a.json',
        queue=tmp_path/'q.json', archive=tmp_path/'x.tar.gz', reproduction_source_root=tmp_path/'source', output=tmp_path/'out')
    with pytest.raises(ValueError, match='absent'):
        m.prepare(args)
    assert not args.output.exists()
