import ast
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location('stage6b_validation_builder_tested', ROOT/'validation_builder.py')
builder = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = builder
SPEC.loader.exec_module(builder)


def test_composed_actual_baseline_routing_and_capture_build_is_private_and_scoped():
    raw = (ROOT/'baseline/casmi26-lb-0-531-neural-rank-1-swap.ipynb').read_bytes()
    original_metadata = json.loads((ROOT/'baseline/kernel-metadata.json').read_text())
    before = raw
    nb, metadata, receipt = builder.build_validation_notebook(raw, original_metadata,
        preparation_source="print('prepare an explicit development view')\n",
        analysis_source="assert _S6B_REPLAY_CACHE is not None\n")
    assert (ROOT/'baseline/casmi26-lb-0-531-neural-rank-1-swap.ipynb').read_bytes() == before
    assert metadata['id'] == builder.DEVELOPMENT_ID != original_metadata['id']
    assert metadata['is_private'] and metadata['enable_gpu'] and not metadata['enable_internet']
    assert set(original_metadata['dataset_sources']) < set(metadata['dataset_sources'])
    assert metadata['kernel_sources'] == original_metadata['kernel_sources']
    assert metadata['competition_sources'] == original_metadata['competition_sources']
    assert len(nb['cells']) == 45
    assert nb['cells'][0]['source'].startswith('print(')
    runtime = nb['cells'][38]['source']
    assert 'def _S6B_CAPTURE' in runtime
    assert 'return scores, weights' in runtime
    ast.parse(runtime)
    assert receipt['not_for_competition_submission']
    assert not receipt['actual_execution_or_validation_claimed']


def test_builder_rejects_unbound_source_and_absent_view_preparation():
    raw = (ROOT/'baseline/casmi26-lb-0-531-neural-rank-1-swap.ipynb').read_bytes()
    meta = json.loads((ROOT/'baseline/kernel-metadata.json').read_text())
    with pytest.raises(ValueError, match='protected'):
        builder.build_validation_notebook(b'{}', meta, preparation_source='x=1')
    with pytest.raises(ValueError, match='preparation'):
        builder.build_validation_notebook(raw, meta, preparation_source='')
