"""Synthetic schema/source tests only; no AutoDL, CUDA, API or submission runs."""
from copy import deepcopy
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


hooks = load('_autodl_production_hook_fixture', ROOT / 'fusion_hooks.py')
builder = load('_autodl_production_builder_fixture', ROOT / 'production_builder.py')
existing_fixture = load('_autodl_existing_verifier_fixtures', ROOT / 'tests/test_autodl_diagnostic_verification.py')


def canonical(report):
    return hashlib.sha256(json.dumps(report, sort_keys=True, separators=(',', ':'),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def activation_fixture(tmp_path, n=8):
    """Derive a verifier schema fixture; it is never persisted as actual success."""
    args = existing_fixture.fixture(tmp_path, n)
    qualification = existing_fixture.m.verify_autodl_diagnostic(*args)
    assert qualification['status'] == 'ACTUAL_AUTODL_GPU_DIAGNOSTIC_VERIFIED'
    report = json.loads(args[0].read_text())
    for key, value in {
        'adapter_source_sha256': hashlib.sha256((ROOT / 'ours_adapter.py').read_bytes()).hexdigest(),
        'bundle_manifest_sha256': builder.MANIFEST_SHA256,
    }.items():
        report[key] = qualification[key] = value
        report['source_commitments'][key] = qualification['source_commitments'][key] = value
    qualification['report_canonical_sha256'] = canonical(report)
    return report, qualification


def activate(report, qualification):
    return hooks.require_fixed_prior_autodl_diagnostic(report, qualification,
        expected_adapter_sha256=hashlib.sha256((ROOT / 'ours_adapter.py').read_bytes()).hexdigest(),
        expected_manifest_sha256=builder.MANIFEST_SHA256)


@pytest.mark.parametrize('n', [8, 12, 30])
def test_autodl_is_separate_technical_activation_not_T4_or_cv(tmp_path, n):
    report, qualification = activation_fixture(tmp_path, n)
    result = activate(report, qualification)
    assert result['activation_platform'] == 'autodl'
    assert result['actual_diagnostic_molecules'] == n
    assert result['formal_kaggle_t4x2_validation_still_required']
    assert result['new_250_np_validation_waived_by_user']
    assert not result['actual_t4x2_verified'] and not result['kaggle_t4_runtime_measured']
    assert not result['validation_or_leaderboard_gain_claimed']
    with pytest.raises(ValueError):
        hooks.require_fixed_prior_diagnostic(report,
            expected_adapter_sha256=report['adapter_source_sha256'], expected_manifest_sha256=builder.MANIFEST_SHA256)


@pytest.mark.parametrize('change', [
    lambda r, q: r.update(molecules=3),
    lambda r, q: r.update(platform='kaggle'),
    lambda r, q: r.update(full400_runtime_measured=True),
    lambda r, q: q.update(report_canonical_sha256='0' * 64),
    lambda r, q: q.update(actual_memory_and_timing_checks_passed=False),
    lambda r, q: q.update(actual_t4x2_verified=True),
    lambda r, q: q.update(scores_file_sha256='0' * 64),
    lambda r, q: q['checks'].update(actual_finite_aligned_top25_candidate_arrays=False),
    lambda r, q: q['source_commitments'].update(runtime_source_sha256='0' * 64),
])
def test_changed_or_unqualified_evidence_cannot_activate(tmp_path, change):
    report, qualification = activation_fixture(tmp_path)
    change(report, qualification)
    with pytest.raises(ValueError):
        activate(report, qualification)


@pytest.mark.parametrize('change', [
    lambda r: r['actual_gpu_forward_audit'][0].update(checkpoint_sha256='0' * 64),
    lambda r: r['actual_gpu_forward_audit'][0].update(tensor_devices=['cpu']),
    lambda r: r['actual_gpu_forward_audit'][0].update(forward_calls=0),
    lambda r: r['gpus'][0].update(name='Tesla T4'),
    lambda r: r.update(kaggle_t4_runtime_measured=True),
])
def test_rebound_canonical_does_not_bypass_platform_and_model_checks(tmp_path, change):
    report, qualification = activation_fixture(tmp_path)
    change(report)
    qualification['report_canonical_sha256'] = canonical(report)
    with pytest.raises(ValueError):
        activate(report, qualification)


def test_autodl_builder_retains_production_T4_gate_and_protected_original(tmp_path):
    report, qualification = activation_fixture(tmp_path, 12)
    baseline_path = ROOT / 'baseline/casmi26-lb-0-531-neural-rank-1-swap.ipynb'
    baseline = baseline_path.read_bytes()
    original_sha = hashlib.sha256(baseline).hexdigest()
    metadata = json.loads((ROOT / 'baseline/kernel-metadata.json').read_text())
    notebook, result_metadata, receipt = builder.build_notebook_from_autodl(
        baseline, metadata, report, qualification)
    prep = notebook['cells'][0]['source']
    final = notebook['cells'][-1]['source']
    assert "_S6B_DIAGNOSTIC_PROVIDER='autodl_rtx_pro_6000'" in prep
    assert 'require_fixed_prior_autodl_diagnostic' in prep
    assert '_S6B_GPU_PROBE=_S6B_RUNTIME.gpu_probe()' in prep
    assert 'diagnostic_qualification=_S6B_DIAGNOSTIC_QUALIFICATION' in final
    assert 'new_250_np_validation_run' in final
    assert receipt['diagnostic_provider'] == 'autodl_rtx_pro_6000'
    assert receipt['status'] == 'SOURCE_BUILT_NOT_EXECUTED'
    assert not receipt['models_executed_by_builder'] and not receipt['competition_submission_performed']
    assert set(metadata['dataset_sources']) < set(result_metadata['dataset_sources'])
    assert result_metadata['enable_gpu'] and not result_metadata['enable_internet']
    original_intro = json.loads(baseline)['cells'][0]['source']
    original_intro = ''.join(original_intro) if isinstance(original_intro, list) else original_intro
    assert original_intro in notebook['cells'][2]['source']
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            ast.parse(''.join(cell['source']) if isinstance(cell['source'], list) else cell['source'])
    assert len(json.dumps(notebook, separators=(',', ':')).encode()) < 1_000_000
    assert hashlib.sha256(baseline_path.read_bytes()).hexdigest() == original_sha
    with pytest.raises(ValueError):
        builder.build_notebook(baseline, metadata, report)
