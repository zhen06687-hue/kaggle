"""Build the separate exploratory 250-NP development Notebook, without running it."""
from __future__ import annotations

import ast
import base64
import copy
import hashlib
import importlib.util
import json
import lzma
from pathlib import Path
import sys
import zlib

HERE = Path(__file__).resolve().parent
DEVELOPMENT_ID = 'zgs6666/casmi26-slot1-0531-development-validation'


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE/filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def baseline_capture_runtime_source():
    """Embed only the replay helper and no-op hooks for the one baseline run."""
    body = (HERE/'counterfactual.py').read_text()
    digest = hashlib.sha256(body.encode()).hexdigest()
    payload = base64.b85encode(lzma.compress(body.encode())).decode()
    return f'''# Stage6B development: record actual baseline features; do not blend yet.
import hashlib as _s6b_hash, importlib.util as _s6b_ilu, sys as _s6b_sys
import base64 as _s6b_b64, lzma as _s6b_lz
from pathlib import Path as _s6b_Path
assert __import__('os').environ.get('S6B_DEV_MODE') == '1'
assert not bool(__import__('os').environ.get('KAGGLE_IS_COMPETITION_RERUN'))
_s6b_helper_body = _s6b_lz.decompress(_s6b_b64.b85decode({payload!r})).decode()
assert _s6b_hash.sha256(_s6b_helper_body.encode()).hexdigest() == {digest!r}
_s6b_code_dir = _s6b_Path('/kaggle/working/stage6b_code')
_s6b_code_dir.mkdir(parents=True, exist_ok=True)
_s6b_helper_path = _s6b_code_dir/'counterfactual.py'
_s6b_helper_path.write_text(_s6b_helper_body)
_s6b_spec = _s6b_ilu.spec_from_file_location('_stage6b_actual_counterfactual', _s6b_helper_path)
_S6B_COUNTERFACTUAL = _s6b_ilu.module_from_spec(_s6b_spec)
_s6b_sys.modules[_s6b_spec.name] = _S6B_COUNTERFACTUAL
_s6b_spec.loader.exec_module(_S6B_COUNTERFACTUAL)
_S6B_REPLAY_CACHE = None
_S6B_RERANK_MULTI = None
def _S6B_PREPARE(candidates, queries):
    assert len(candidates) <= 250
    assert all(1 <= len(items) <= 40 for items in candidates.values())
    return {{}}
def _S6B_MIX_CHANNELS(mid, candidates, scores, weights, has_forward):
    return scores, weights
def _S6B_C2_GUARD(mid, candidates, lead, challenger):
    return {{'veto': False, 'priority_bonus': 0.0}}
def _S6B_CAPTURE(scope):
    global _S6B_REPLAY_CACHE, _S6B_RERANK_MULTI
    _s6b_cache_dir = _s6b_Path('/kaggle/working/stage6b_validation/cache')
    _s6b_cache_dir.mkdir(parents=True, exist_ok=True)
    _S6B_REPLAY_CACHE, _S6B_RERANK_MULTI = _S6B_COUNTERFACTUAL.capture_e160(
        scope, output_path=_s6b_cache_dir/'e160_cache.json')
    assert len(_S6B_REPLAY_CACHE['query_order']) == 250
    print({{'mode':'NP_CLASS_2_STYLE_EXPLORATORY_DEVELOPMENT',
            'actual_e160_queries':len(_S6B_REPLAY_CACHE['query_order']),
            'baseline_scores_cached':True,'new_policy_applied':False}}, flush=True)
'''


def build_validation_notebook(baseline_bytes, original_metadata, *, preparation_source,
                              analysis_source='', dev_dir='/kaggle/working/stage6b_validation/view'):
    """Compose frozen source patches and routing before inserting runtime cells.

    Preparation must construct the explicit evaluation view before its guard.
    Analysis must consume the actual cache after all baseline stages have run.
    Neither step is executed by this builder. The returned Notebook is never a
    competition submission source and has a different ID from both production
    and the protected 0.531 notebook.
    """
    patcher = _load('_stage6b_validation_scoped_patcher', 'patch_0531.py')
    router = _load('_stage6b_validation_explicit_paths', 'validation_paths.py')
    if hashlib.sha256(baseline_bytes).hexdigest() != patcher.BASELINE_SHA256:
        raise ValueError('The exact protected baseline Version 2 is required')
    if original_metadata.get('id') != patcher.ORIGINAL_ID:
        raise ValueError('Protected source metadata mismatch')
    if not preparation_source.strip():
        raise ValueError('Explicit evaluation-view preparation is required')
    ast.parse(preparation_source)
    if analysis_source:
        ast.parse(analysis_source)
    original = json.loads(baseline_bytes)
    e160 = patcher.patch_e160(patcher.decode_e160(patcher._source(original['cells'][36])))
    payload = base64.b64encode(zlib.compress(e160.encode(), level=9)).decode()
    wrapper = ('# Stage6B baseline capture before explicit development routing.\n'
        'import base64 as _e160_b64, zlib as _e160_z\n'
        f'_E160_CELL35_Z = {payload!r}\n'
        "exec(compile(_e160_z.decompress(_e160_b64.b64decode(_E160_CELL35_Z)).decode(), 'stage6b_dev_e160.py', 'exec'), globals())\n")
    c2 = patcher.patch_c2(patcher._source(original['cells'][39]))
    notebook, routing_receipt = router.transform_notebook(baseline_bytes, dev_dir,
        outer_source_overrides={36: wrapper, 39: c2})
    # The router inserts one development-view guard ahead of the original cells.
    runtime = baseline_capture_runtime_source()
    ast.parse(runtime)
    notebook['cells'].insert(37, {'cell_type':'code','execution_count':None,
        'metadata':{},'outputs':[],'source':runtime})
    notebook['cells'].insert(0, {'cell_type':'code','execution_count':None,
        'metadata':{},'outputs':[],'source':preparation_source})
    if analysis_source:
        notebook['cells'].append({'cell_type':'code','execution_count':None,
            'metadata':{},'outputs':[],'source':analysis_source})
    for cell in notebook['cells']:
        if cell['cell_type']=='code':
            cell['execution_count']=None
            cell['outputs']=[]
    metadata = copy.deepcopy(original_metadata)
    metadata.update(id=DEVELOPMENT_ID, title='CASMI26 Slot1 250NP Exploratory Validation',
        code_file='stage6b_validation.ipynb', is_private=True, enable_gpu=True, enable_internet=False)
    metadata.pop('id_no', None)
    datasets = list(metadata.get('dataset_sources') or [])
    if patcher.STAGE5_DATASET not in datasets:
        datasets.append(patcher.STAGE5_DATASET)
    metadata['dataset_sources'] = datasets
    receipt = {'format':'casmi26-stage6b-validation-build-v1',
        'protected_baseline':patcher.ORIGINAL_ID,'development_notebook':DEVELOPMENT_ID,
        'baseline_sha256':patcher.BASELINE_SHA256,'routing':routing_receipt,
        'all_original_mounts_preserved':True,'not_for_competition_submission':True,
        'baseline_first_pass_policy':'no-op capture only',
        'cache_replay_requires_actual_baseline_parity':True,
        'validation_interpretation':'exploratory; upstream training exposure remains disclosed',
        'preparation_source_sha256':hashlib.sha256(preparation_source.encode()).hexdigest(),
        'analysis_source_sha256':hashlib.sha256(analysis_source.encode()).hexdigest(),
        'capture_runtime_source_sha256':hashlib.sha256(runtime.encode()).hexdigest(),
        'actual_execution_or_validation_claimed':False}
    return notebook, metadata, receipt
