import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location("stage6b_static_patch_tested", ROOT / "patch_0531.py")
patcher = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = patcher
SPEC.loader.exec_module(patcher)
BASE = ROOT / "baseline"
SOURCE = BASE / "casmi26-lb-0-531-neural-rank-1-swap.ipynb"


def test_actual_frozen_source_and_noop_callbacks_transform_only_scoped_cells():
    before = SOURCE.read_bytes()
    original = json.loads(before)
    metadata = json.loads((BASE / "kernel-metadata.json").read_text())
    callbacks = """def _S6B_PREPARE(candidates, queries): return {}
def _S6B_MIX_CHANNELS(mid, candidates, scores, weights, has_forward): return scores, weights
def _S6B_C2_GUARD(mid, candidates, lead, challenger): return {'veto':False, 'priority_bonus':0.0}
"""
    notebook, new_metadata, receipt = patcher.build_notebook(before, metadata, callbacks)
    assert SOURCE.read_bytes() == before
    assert new_metadata['id'] != metadata['id']
    assert new_metadata['is_private'] and new_metadata['enable_gpu'] and not new_metadata['enable_internet']
    assert set(metadata['dataset_sources']) < set(new_metadata['dataset_sources'])
    for field in ('kernel_sources', 'competition_sources', 'model_sources', 'machine_shape', 'docker_image'):
        assert new_metadata.get(field) == metadata.get(field)
    assert len(notebook['cells']) == 42
    for index, old in enumerate(original['cells']):
        current = notebook['cells'][index if index < 36 else index+1]
        if index not in (36, 39):
            assert patcher._source(current) == patcher._source(old)
    body = patcher.decode_e160(patcher._source(notebook['cells'][37]))
    ast.parse(body)
    ast.parse(patcher._source(notebook['cells'][40]))
    assert body.count('_S6B_PREPARE(') == 1
    assert 'assert _reord[0] == _top25[0]' in body
    assert not receipt['actual_cv_or_gpu_execution_claimed']


def test_different_baseline_or_missing_runtime_callbacks_is_rejected():
    metadata = json.loads((BASE / 'kernel-metadata.json').read_text())
    with pytest.raises(ValueError, match='Version 2'):
        patcher.build_notebook(b'{}', metadata, '')
    with pytest.raises(ValueError, match='callbacks'):
        patcher.build_notebook(SOURCE.read_bytes(), metadata, 'x = 1')


def test_changed_frozen_anchor_is_rejected():
    with pytest.raises(ValueError, match='anchor'):
        patcher.patch_e160('print(1)')
