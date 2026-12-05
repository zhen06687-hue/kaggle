"""CPU-only probe plumbing checks; none claim an actual GPU preflight passed."""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.stage3_graph_cache import source_bindings
from src.models.jestr_mist_retriever import molecular_graph_batch
from src.retrieval.catalog_embeddings import assemble_graph_bytes


_spec = importlib.util.spec_from_file_location('probe_stage3_fold_embeddings',
    Path(__file__).resolve().parents[1] / 'scripts/probe_stage3_fold_embeddings.py')
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)


class TinyDatabase:
    keys = np.asarray([b'A' * 14, b'B' * 14], dtype='S14')
    texts = ['CCO', 'Cn1c(=O)c2c(ncn2C)n(C)c1=O']
    def __len__(self):
        return 2
    def smiles(self, index):
        return self.texts[index]


def test_spawned_cpu_preparation_preserves_parent_cuda_setting_and_exact_features(monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'parent-setting-must-remain')
    database = TinyDatabase()
    actual = assemble_graph_bytes(probe.prepare_probe_features(database, 2,
        mechanical=source_bindings(), workers=2, task_rows=1, max_pending=2))
    assert os.environ['CUDA_VISIBLE_DEVICES'] == 'parent-setting-must-remain'
    expected = molecular_graph_batch(database.texts)
    assert all(torch.equal(actual[name], expected[name]) for name in actual)


def test_all_five_spaces_must_be_finite_normalized_and_fp16():
    valid = np.zeros((3, 256), dtype=np.float16)
    valid[:, 0] = 1
    vectors = {fold: valid.copy() for fold in range(5)}
    checks = probe.validate_probe_vectors(vectors, 3)
    assert len(checks) == 5 and all(item['max_l2_norm_error'] == 0 for item in checks)
    vectors[2][0, 0] = np.nan
    with pytest.raises(ValueError, match='nonfinite'):
        probe.validate_probe_vectors(vectors, 3)
    vectors[2] = np.zeros_like(valid)
    with pytest.raises(ValueError, match='normalized'):
        probe.validate_probe_vectors(vectors, 3)
    with pytest.raises(ValueError, match='each independent fold'):
        probe.validate_probe_vectors({0: valid}, 3)


def test_gpu_preflight_cannot_succeed_on_cpu_or_invalid_resource_limits(tmp_path, monkeypatch):
    arguments = dict(candidate_db=tmp_path / 'db', fold_models=tmp_path / 'models', cv_root=tmp_path / 'cv',
        raw_train=tmp_path / 'raw', metadata=tmp_path / 'meta', observed_cache_manifest=tmp_path / 'observed',
        output=tmp_path / 'report.json')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='Actual CUDA hardware'):
        probe.probe(**arguments)
    with pytest.raises(ValueError, match='resource limits'):
        probe.probe(**arguments, rows=8193)
    assert not (tmp_path / 'report.json').exists()
    with pytest.raises(ValueError, match='pending CPU'):
        probe.prepare_probe_features(TinyDatabase(), 2, mechanical=source_bindings(), workers=2, max_pending=5)
