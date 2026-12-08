"""Notebook construction contracts; no Kaggle/API or GPU execution occurs."""
import ast
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location('stage6b_adapter_diagnostic_builder',
    Path(__file__).parents[1] / 'build_adapter_diagnostic.py')
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)


def csv_fixture(path, real_rows=12):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['molecule_id', 'smiles'])
        writer.writeheader()
        for index in range(400):
            writer.writerow({'molecule_id': f'public_{index:03d}',
                'smiles': ';'.join(['CCO'] * 25) if index < real_rows else 'CCO'})
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_builder_embeds_exact_eight_query_candidate_order_and_source(tmp_path, monkeypatch):
    source = tmp_path / 'baseline.csv'
    digest = csv_fixture(source)
    monkeypatch.setattr(builder, 'BASELINE_CSV_SHA256', digest)
    output = tmp_path / 'diagnostic'
    result = builder.build(baseline_csv=source, output_dir=output)
    notebook = json.loads((output / 'stage5-topk-diagnostic.ipynb').read_text())
    values = {}
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            ast.parse(''.join(cell['source']))
            assert cell['execution_count'] is None and cell['outputs'] == []
    # This cell assigns data/source literals only: it performs no inference.
    exec(compile(''.join(notebook['cells'][1]['source']), '<literal-parameters>', 'exec'), values)
    candidates = values['DIAGNOSTIC_CANDIDATES']
    assert [row['molecule_id'] for row in candidates] == [f'public_{i:03d}' for i in range(8)]
    assert all(len(row['candidates']) == 25 for row in candidates)
    assert candidates[0]['candidates'][0]['candidate_id'] == 'baseline_rank_01'
    assert candidates[-1]['candidates'][-1]['candidate_id'] == 'baseline_rank_25'
    assert hashlib.sha256(values['ADAPTER_SOURCE'].encode()).hexdigest() == values['ADAPTER_SOURCE_SHA256']
    assert result['model_inference_executed_by_builder'] is False
    assert result['competition_submission_created'] is False


def test_metadata_uses_separate_private_t4_offline_kernel_and_only_required_mounts(tmp_path, monkeypatch):
    source = tmp_path / 'baseline.csv'
    monkeypatch.setattr(builder, 'BASELINE_CSV_SHA256', csv_fixture(source))
    output = tmp_path / 'diagnostic'
    builder.build(baseline_csv=source, output_dir=output)
    metadata = json.loads((output / 'kernel-metadata.json').read_text())
    assert metadata['id'] == 'zgs6666/casmi26-slot1-stage5-topk-diagnostic'
    assert metadata['is_private'] is True and metadata['enable_gpu'] is True
    assert metadata['enable_internet'] is False and metadata['machine_shape'] == 'NvidiaTeslaT4'
    assert metadata['dataset_sources'] == ['zgs6666/casmi26-stage5-clean-gpu-assets/2']
    assert metadata['competition_sources'] == ['enveda-CASMI26-molecule-id-mass-spectra']
    assert metadata['kernel_sources'] == metadata['model_sources'] == []


def test_wrong_output_bytes_and_wrong_real_query_count_fail(tmp_path, monkeypatch):
    source = tmp_path / 'baseline.csv'
    csv_fixture(source, real_rows=13)
    with pytest.raises(ValueError, match='exact independently downloaded'):
        builder.select_candidates(source)
    monkeypatch.setattr(builder, 'BASELINE_CSV_SHA256', hashlib.sha256(source.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match='twelve real'):
        builder.select_candidates(source)


def test_diagnostic_runtime_has_real_forward_probe_and_no_competition_csv_writer():
    tree = ast.parse(builder.RUNTIME)
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    writer_paths = []
    for node in calls:
        if isinstance(node.func, ast.Attribute) and node.func.attr in {'write_text', 'write_bytes', 'to_csv', 'write_csv'}:
            writer_paths.append(ast.unparse(node.func.value))
    assert all('submission.csv' not in target for target in writer_paths)
    assert 'torch.cuda.device_count()!=2' in builder.RUNTIME
    assert "device='cuda:1'" in builder.RUNTIME
    assert 'torch.is_inference_mode_enabled()' in builder.RUNTIME
    assert "record['forward_calls']+=1" in builder.RUNTIME
    assert 'EXPECTED_PUBLIC_TEST_SHA256' in builder.RUNTIME
    assert 'columns=columns' in builder.RUNTIME  # Whitelisted parquet projection.
    assert 'CV_or_leaderboard_gain_claimed' in builder.RUNTIME
