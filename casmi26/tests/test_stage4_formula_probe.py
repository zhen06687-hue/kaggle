"""CPU-only selection/padding checks for the separately scheduled CUDA probe."""
from __future__ import annotations

import importlib.util
from dataclasses import asdict, replace
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pytest
import torch

from test_stage4_formula_training import prepared, bounded_torch_threads
from test_stage4_shared_formula_cache import compact_source, build as build_compact
from src.utils.artifacts import sha256_file


def load_probe():
    path = Path(__file__).resolve().parents[1] / 'scripts/probe_stage4_formula.py'
    spec = importlib.util.spec_from_file_location('stage4_formula_capacity_probe', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def cache():
    connection = sqlite3.connect(':memory:')
    connection.execute('CREATE TABLE examples(key TEXT PRIMARY KEY,formula_keys TEXT,row_ids TEXT,status TEXT,target INTEGER)')
    keys = []
    for i in range(160):
        key, candidates, spectra = f'key-{i:04d}', 300 + i, 8
        keys.append(key)
        connection.execute('INSERT INTO examples VALUES(?,?,?,?,?)',
            (key, json.dumps(['C'] * candidates), json.dumps(list(range(spectra))), 'ok', 0))
    for key, candidates, spectra in [('max-candidates', 1000, 1), ('max-spectra', 2, 16)]:
        keys.append(key)
        connection.execute('INSERT INTO examples VALUES(?,?,?,?,?)',
            (key, json.dumps(['C'] * candidates), json.dumps(list(range(spectra))), 'ok', 0))
    yield connection, sorted(keys)
    connection.close()


@pytest.mark.parametrize('batch', [64, 128])
def test_heavy_batch_forces_both_global_memory_axes(cache, batch):
    module = load_probe()
    connection, keys = cache
    selected, stats = module.select_heavy_formula_keys(connection, keys, batch)
    assert selected == sorted(set(selected)) and len(selected) == batch
    assert {'max-candidates', 'max-spectra'} <= set(selected)
    assert stats['maximum_candidates_in_eligible_cache'] == 1000
    assert stats['maximum_spectra_in_eligible_cache'] == 16
    assert stats['one_full_batch_includes_both_global_maxima'] is True
    assert module.select_heavy_formula_keys(connection, keys, batch)[0] == selected


def test_heavy_selection_never_silently_uses_an_unbound_key(cache):
    module = load_probe()
    connection, keys = cache
    with pytest.raises(ValueError, match='bound eligible'):
        module.select_heavy_formula_keys(connection, keys[1:], 64)


def test_missing_eligible_key_is_rejected(cache):
    module = load_probe()
    connection, keys = cache
    with pytest.raises(ValueError, match='scan every eligible'):
        module.select_heavy_formula_keys(connection, keys + ['missing'], 64)


@pytest.mark.parametrize('batch', [1, 32, 65, True])
def test_probe_does_not_downsize_or_accept_an_unsupported_batch(cache, batch):
    module = load_probe()
    connection, keys = cache
    with pytest.raises(ValueError, match='batch64/128'):
        module.select_heavy_formula_keys(connection, keys, batch)


def test_probe_does_not_duplicate_examples_to_manufacture_a_large_batch(cache):
    module = load_probe()
    connection, keys = cache
    with pytest.raises(ValueError, match='distinct eligible'):
        module.select_heavy_formula_keys(connection, keys[:20], 64)


def test_peak_padding_adds_only_masked_zeros_without_changing_observations():
    module = load_probe()
    inputs = {'mz': torch.tensor([[[10., 20., 30.]]]),
        'intensity': torch.tensor([[[.2, 1., .4]]]),
        'peak_mask': torch.ones((1, 1, 3), dtype=torch.bool),
        'metadata': torch.randn(1, 1, 8), 'precursor_mz': torch.tensor([[100.]]),
        'spectrum_mask': torch.ones((1, 1), dtype=torch.bool)}
    class Store:
        manifest = {'top_peaks': 8}
        def collate(self, groups, device=None):
            return dict(inputs)
    wrapped = module._CapacityPeakPadding(Store())
    result = wrapped.collate([[0]], device='cpu')
    assert result['mz'].shape == (1, 1, 8)
    assert torch.equal(result['mz'][..., :3], inputs['mz'])
    assert torch.equal(result['intensity'][..., :3], inputs['intensity'])
    assert not result['peak_mask'][..., 3:].any()
    assert not result['mz'][..., 3:].any() and not result['intensity'][..., 3:].any()
    assert result['metadata'] is inputs['metadata'] and result['precursor_mz'] is inputs['precursor_mz']
    assert wrapped.padded_batches == 1 and wrapped.last_observed_peak_axis == 3


def test_probe_source_guard_matches_the_frozen_formula_module():
    import hashlib
    module = load_probe()
    path = Path(__file__).resolve().parents[1] / 'src/pipeline/stage4_formula_training.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == module.EXPECTED_FORMULA_SOURCE_SHA256


@pytest.mark.parametrize('shared', [False, True])
def test_real_probe_report_hash_uses_path_after_strict_cache_opening(compact_source, monkeypatch, tmp_path, shared):
    """Exercise the failed production boundary with the actual Path-only hasher.

    Only CUDA availability/name/memory are stubbed.  Actual raw/cache hashes,
    audits, both cache-opening branches and the script digest are verified on
    real files.  An explicit stop occurs before any model or optimizer step;
    the resulting FAILED report is a CPU fixture, never a capacity pass.
    """
    import src.pipeline.stage4_formula_training as training
    import src.pipeline.stage4_shared_formula_cache as shared_cache
    module = load_probe()
    p = compact_source
    cfg = replace(p['config'], batch_size=64, epochs=5)
    config_path = tmp_path / 'probe-config.json'
    config_path.write_text(json.dumps(asdict(cfg)))
    if shared:
        build_compact(p)
        examples = p['output'] / 'fold_0'
        opener_module, opener_name = shared_cache, 'open_verified_shared_formula_examples'
    else:
        examples = p['directory']
        opener_module, opener_name = training, 'open_verified_formula_examples'
    connections = []
    original_opener = getattr(opener_module, opener_name)
    def capture_actual_connection(*args, **kwargs):
        result = original_opener(*args, **kwargs)
        connections.append(result[0])
        return result
    monkeypatch.setattr(opener_module, opener_name, capture_actual_connection)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'is_bf16_supported', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda: 'CPU fixture; no actual GPU claim')
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda: 0)
    class BeforeCudaModelStop(RuntimeError):
        pass
    def stop_before_model(*args, **kwargs):
        raise BeforeCudaModelStop('intentional CPU fixture stop before any CUDA model allocation')
    monkeypatch.setattr(module, 'select_heavy_formula_keys', stop_before_model)
    output = tmp_path / ('shared-probe' if shared else 'legacy-probe')
    args = SimpleNamespace(source_root=Path(__file__).resolve().parents[1], raw_train=p['raw'],
        metadata=p['meta'], fold_dir=p['fold'], store_dir=p['store'].root, examples_dir=examples,
        config=config_path, init_checkpoint=p['old'] / 'formula_weights.pt', output=output,
        identity_cache_path=None, steps=2, gpu_budget_seconds=120., shared_examples=shared)
    with pytest.raises(BeforeCudaModelStop, match='before any CUDA model allocation'):
        module.run_probe(args)
    report = json.loads((output / 'capacity_probe_report.json').read_text())
    assert isinstance(module.__file__, str)
    assert report['script_sha256'] == sha256_file(Path(module.__file__))
    assert report['status'] == 'STAGE4_CF_CAPACITY_SMOKE_FAILED'
    assert report['error_class'] == 'BeforeCudaModelStop'
    assert report['formal_training_completed'] is False and report['release_eligible'] is False
    assert report['configured_batch_size'] == 64 and report['requested_optimizer_steps'] == 2
    assert report['full_eligible_fold_molecules'] == 5
    assert len(connections) == 1
    with pytest.raises(sqlite3.ProgrammingError, match='closed'):
        connections[0].execute('SELECT 1')
    assert not (output / 'formula_weights.pt').exists()


def test_artifact_hasher_remains_strict_path_only(tmp_path):
    path = tmp_path / 'source.py'
    path.write_bytes(b'actual-file-content')
    assert len(sha256_file(path)) == 64
    with pytest.raises(AttributeError, match='open'):
        sha256_file(str(path))
