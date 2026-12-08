"""Static CPU checks of the new source generator; no diagnostic execution."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location('_stage6b_autodl_diagnostic_builder',
    Path(__file__).parents[1] / 'build_autodl_diagnostic.py')
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)


def test_generated_sources_are_reproducible_and_keep_frozen_adapter(tmp_path):
    first = builder.build(tmp_path)
    second = builder.build(tmp_path)
    assert first == second
    runtime = (tmp_path / 'stage6b_autodl_diagnostic.py').read_bytes()
    assert hashlib.sha256(runtime).hexdigest() == first['runtime_source_sha256']
    assert hashlib.sha256((tmp_path / 'ours_adapter.py').read_bytes()).hexdigest() == builder.ADAPTER_PIN
    ast.parse(runtime.decode())
    assert first['GPU_inference_executed_by_builder'] is False
    assert first['remote_or_API_action_performed'] is False
    assert first['existing_Kaggle_diagnostic_modified'] is False


def test_single_RTX_and_all_real_twelve_Top25_inputs_have_explicit_guards():
    source, _ = builder.source_text()
    assert 'torch.cuda.device_count()!=1' in source
    assert "'RTX PRO 6000' not in" in source
    assert "device='cuda:0'" in source
    assert 'cuda:1' not in source
    assert "dest='molecules',type=int,default=12" in source
    assert 'len(real_rows)!=12 or not 8<=args.molecules<=12' in source
    assert 'Only the twelve genuine Top25 pools exist; never fabricate thirty' in source
    assert 'test_paths=[args.test_path]' in source
    assert 'EXPECTED_PUBLIC_TEST_SHA256' in source
    assert 'columns=columns' in source
    assert 'args.runtime_source_sha256' in source
    assert "proof['checkpoint_sha256']!=expected_models" in source


def test_report_schema_distinguishes_AutoDL_and_does_not_write_competition_csv():
    source, _ = builder.source_text()
    tree = ast.parse(source)
    assert 'stage6b-stage5-topk-autodl-diagnostic-v1' in source
    assert 'ACTUAL_AUTODL_GPU_DIAGNOSTIC_COMPLETED' in source
    for field in ('actual_cuda_device_count', 'actual_cuda_available', 'physical_memory_total_bytes',
        'effective_memory_limit_bytes', 'expected_checkpoint_sha256_by_fold', 'runtime_source_sha256',
        'request_payload_sha256', 'actual_gpu_forward_audit', 'python_executable'):
        assert field in source
    assert 'kaggle_t4_runtime_measured=False,t4x2_verified=False,full400_runtime_measured=False' in source
    source_map = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == 'source_commitments' for target in node.targets))
    assert {key.value for key in source_map.value.keys} == {'adapter_source_sha256', 'bundle_manifest_sha256',
        'public_test_sha256', 'baseline_submission_sha256', 'runtime_source_sha256', 'request_payload_sha256'}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {'write_text', 'write_bytes', 'write_csv', 'to_csv'}:
            assert 'submission.csv' not in ast.unparse(node.func.value)
    assert 'subprocess' not in source and 'kaggle kernels' not in source


def test_prior_different_source_is_never_overwritten(tmp_path):
    path = tmp_path / 'stage6b_autodl_diagnostic.py'
    path.write_text('previous distinct diagnostic source\n')
    with pytest.raises(ValueError, match='Refusing to overwrite'):
        builder.build(tmp_path)
    assert path.read_text() == 'previous distinct diagnostic source\n'
