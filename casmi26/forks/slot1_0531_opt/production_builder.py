"""Build a separate fixed-prior full-current-input Kaggle Notebook, without running it."""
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

HERE=Path(__file__).resolve().parent
MANIFEST_SHA256='6c48fc79ba12144c9b078ff8b26a4a46ac9cab95138d80ace38045a12e4ffea1'
KERNEL='zgs6666/casmi26-slot1-0531-plus-ours-fusion'
COMPETITION='enveda-CASMI26-molecule-id-mass-spectra'
FILES=('resource_probe.py','fusion_hooks.py','counterfactual.py','ours_adapter.py',
       'spectrum_quality.py','production_runtime.py','production_validation.py')


def _load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module


PREPARE=r'''
import hashlib,json,lzma,base64,sys,time,uuid,os,importlib.util
from pathlib import Path
_S6B_NOTEBOOK_STARTED=time.monotonic()
_S6B_RUN_ID=uuid.uuid4().hex
if sys.version_info[:2]!=(3,13):raise RuntimeError('The measured production environment must actually run Python 3.13')
if any(os.environ.get(name) for name in ('S6B_DEV_MODE','S6B_DEV_DIR','S6B_REFERENCE_DENIALS')):
    raise RuntimeError('Development masks must never enter production inference')
_S6B_CODE_ROOT=Path('/kaggle/working/stage6b_production/code')
_S6B_CODE_ROOT.mkdir(parents=True,exist_ok=True)
_S6B_MODULES={}
def _S6B_LOAD(name):
    if name in _S6B_MODULES:return _S6B_MODULES[name]
    expected,payload=_S6B_SOURCE_PACK[name]
    body=lzma.decompress(base64.b85decode(payload)).decode()
    if hashlib.sha256(body.encode()).hexdigest()!=expected:raise RuntimeError('Embedded source SHA changed')
    path=_S6B_CODE_ROOT/name;path.write_text(body)
    spec=importlib.util.spec_from_file_location('_stage6b_production_'+name.replace('.','_'),path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    _S6B_MODULES[name]=module
    return module
_S6B_RESOURCE_MONITOR=_S6B_LOAD('resource_probe.py').start_resource_monitor(
    started_monotonic=_S6B_NOTEBOOK_STARTED,interval_seconds=2.)
_S6B_DIAGNOSTIC=json.loads(lzma.decompress(base64.b85decode(_S6B_DIAGNOSTIC_PACK)))
if hashlib.sha256(json.dumps(_S6B_DIAGNOSTIC,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()!=_S6B_DIAGNOSTIC_SHA256:
    raise RuntimeError('Actual diagnostic evidence changed')
_S6B_DIAGNOSTIC_QUALIFICATION=json.loads(lzma.decompress(base64.b85decode(_S6B_QUALIFICATION_PACK)))
if hashlib.sha256(json.dumps(_S6B_DIAGNOSTIC_QUALIFICATION,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()!=_S6B_QUALIFICATION_SHA256:
    raise RuntimeError('Independent diagnostic qualification changed')
if _S6B_DIAGNOSTIC_PROVIDER=='kaggle_t4x2':
    if _S6B_DIAGNOSTIC_QUALIFICATION is not None:raise RuntimeError('Unexpected diagnostic qualification provider')
    _S6B_ACTIVATION=_S6B_LOAD('fusion_hooks.py').require_fixed_prior_diagnostic(_S6B_DIAGNOSTIC,
        expected_adapter_sha256=_S6B_SOURCE_PACK['ours_adapter.py'][0],
        expected_manifest_sha256=EXPECTED_STAGE5_MANIFEST_SHA256)
elif _S6B_DIAGNOSTIC_PROVIDER=='autodl_rtx_pro_6000':
    _S6B_ACTIVATION=_S6B_LOAD('fusion_hooks.py').require_fixed_prior_autodl_diagnostic(
        _S6B_DIAGNOSTIC,_S6B_DIAGNOSTIC_QUALIFICATION,
        expected_adapter_sha256=_S6B_SOURCE_PACK['ours_adapter.py'][0],
        expected_manifest_sha256=EXPECTED_STAGE5_MANIFEST_SHA256)
else:raise RuntimeError('Unrecognized diagnostic provider')
'''

POST_BOOTSTRAP=r'''
_S6B_BUNDLE_ROOT=BUNDLE_ROOT
_S6B_DEPENDENCY_ROOT=DEPENDENCY_ROOT
sys.path.insert(0,str(DEPENDENCY_ROOT));sys.path.insert(1,str(BUNDLE_ROOT))
import src
if not Path(src.__file__).resolve().is_relative_to(BUNDLE_ROOT.resolve()):
    raise RuntimeError('An unrelated src namespace cannot replace the verified Stage5 code')
import torch
if str(DEPENDENCY_ROOT.resolve()) in str(Path(torch.__file__).resolve()):
    raise RuntimeError('System CUDA Torch must be preserved')
_S6B_RUNTIME=_S6B_LOAD('production_runtime.py')
_S6B_GPU_PROBE=_S6B_RUNTIME.gpu_probe()
_S6B_OFFICIAL_DIR=next((p for p in (
    Path('/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra'),
    Path('/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra'),
    Path('/kaggle/input/enveda-casmi26-molecule-id-mass-spectra'))
    if all((p/name).is_file() for name in ('train.parquet','test.parquet','sample_submission.csv'))),None)
if _S6B_OFFICIAL_DIR is None:raise RuntimeError('The current official competition mount is required')
_S6B_TEST_VIEW=Path('/kaggle/working/stage6b_production/input')
_S6B_INPUT_REPORT=_S6B_RUNTIME.create_shared_view(_S6B_OFFICIAL_DIR,_S6B_TEST_VIEW,
    quality_module=_S6B_LOAD('spectrum_quality.py'))
os.environ['S6B_ORIGINAL_TEST_PATH']=str(_S6B_OFFICIAL_DIR/'test.parquet')
os.environ['S6B_ORIGINAL_TRAIN_PATH']=str(_S6B_OFFICIAL_DIR/'train.parquet')
os.environ['S6B_SOURCE_TEST_SHA256']=_S6B_INPUT_REPORT['source_test_sha256']
for _s6b_name in ('counterfactual.py','ours_adapter.py','production_validation.py'):_S6B_LOAD(_s6b_name)
print(json.dumps({'event':'stage6b_fixed_prior_full_input_prepared','molecules':400,
    'source_spectra':_S6B_INPUT_REPORT['original_test_spectra'],
    'effective_spectra':_S6B_INPUT_REPORT['effective_test_spectra'],
    'quality_application':'actual_pruning_effective_weight_zero','new_250_np_validation_run':False,
    'actual_diagnostic_passed':True,'diagnostic_provider':_S6B_DIAGNOSTIC_PROVIDER,
    'actual_diagnostic_molecules':_S6B_DIAGNOSTIC['molecules'],
    'formal_kaggle_t4x2_checks_still_required':True,'train_references_unchanged':True}),flush=True)
'''

CAPTURE=r'''
# First pass: the complete matched baseline, with no neural fusion applied yet.
_S6B_REPLAY_CACHE=None
_S6B_RERANK_MULTI=None
def _S6B_PREPARE(candidates,queries):
    if len(candidates)>400:raise RuntimeError('The cached baseline exceeds the current cohort')
    if any(not 1<=len(items)<=40 for items in candidates.values()):raise RuntimeError('Invalid cached candidate pool')
    return {}
def _S6B_MIX_CHANNELS(mid,candidates,scores,weights,has_forward):return scores,weights
def _S6B_C2_GUARD(mid,candidates,lead,challenger):return {'veto':False,'priority_bonus':0.}
def _S6B_CAPTURE(scope):
    global _S6B_REPLAY_CACHE,_S6B_RERANK_MULTI
    cache,native=_S6B_MODULES['counterfactual.py'].capture_e160(scope)
    cache.update(run_id=_S6B_RUN_ID,source_test_sha256=_S6B_INPUT_REPORT['source_test_sha256'],
        effective_test_sha256=_S6B_INPUT_REPORT['effective_test_sha256'])
    if (len(cache['query_order'])!=400 or set(cache['pre_e160_lists'])!=set(cache['query_order']) or
            set(cache['fc_candidates'])!=set(cache['query_order']) or not cache['baseline_full_current_input_branch']):
        raise RuntimeError('The baseline must process the entire current cohort with its original conditional eligibility')
    path=Path('/kaggle/working/stage6b_production/e160_cache.json')
    path.write_text(json.dumps(cache,sort_keys=True,allow_nan=False)+'\n')
    _S6B_REPLAY_CACHE,_S6B_RERANK_MULTI=cache,native
'''

FINAL=r'''
_S6B_EVIDENCE=_S6B_RUNTIME.run_fusion(globals(),modules=_S6B_MODULES,bundle_root=_S6B_BUNDLE_ROOT,
    diagnostic=_S6B_DIAGNOSTIC,adapter_source_sha256=_S6B_SOURCE_PACK['ours_adapter.py'][0],
    diagnostic_provider=_S6B_DIAGNOSTIC_PROVIDER,diagnostic_qualification=_S6B_DIAGNOSTIC_QUALIFICATION,
    input_report=_S6B_INPUT_REPORT,original_test_path=_S6B_OFFICIAL_DIR/'test.parquet',
    effective_test_path=_S6B_TEST_VIEW/'test.parquet')
_S6B_FINAL_RESOURCE_REPORT=None
def _S6B_FINAL_METRICS():
    global _S6B_FINAL_RESOURCE_REPORT
    _S6B_FINAL_RESOURCE_REPORT=_S6B_RESOURCE_MONITOR.stop()
    return _S6B_FINAL_RESOURCE_REPORT
_S6B_EVIDENCE['runtime_metrics']=_S6B_FINAL_METRICS
_S6B_VALIDATION=_S6B_MODULES['production_validation.py'].validate_production_run(
    _S6B_OFFICIAL_DIR/'test.parquet',Path('/kaggle/working/submission.csv'),
    Path('/kaggle/working/baseline_same_run.csv'),_S6B_EVIDENCE,
    bundle_manifest_path=_S6B_BUNDLE_ROOT/'stage5_bundle_manifest.json',
    expected_manifest_sha256=EXPECTED_STAGE5_MANIFEST_SHA256,
    effective_test_path=_S6B_TEST_VIEW/'test.parquet',require_full400=True)
if _S6B_FINAL_RESOURCE_REPORT is None:_S6B_FINAL_RESOURCE_REPORT=_S6B_RESOURCE_MONITOR.stop()
_S6B_EVIDENCE['runtime_metrics']=_S6B_FINAL_RESOURCE_REPORT
_S6B_EVIDENCE['source_commitments']={name:row[0] for name,row in _S6B_SOURCE_PACK.items()}
_S6B_EVIDENCE['validation']=_S6B_VALIDATION
_S6B_EVIDENCE['whole_notebook_elapsed_seconds_at_final_evidence']=time.monotonic()-_S6B_NOTEBOOK_STARTED
if _S6B_EVIDENCE['whole_notebook_elapsed_seconds_at_final_evidence']>31500:
    _S6B_VALIDATION['all_passed']=False
    _S6B_VALIDATION['submission_ready']=False
    _S6B_VALIDATION['submission_status']='FULL400_TIME_LIMIT_EXCEEDED'
    _S6B_VALIDATION['status']='BLOCKED_PRODUCTION_RUN_VALIDATION'
    _S6B_VALIDATION.setdefault('blocked_reasons',[]).append('final_evidence_wall_time_exceeded_31500_seconds')
Path('/kaggle/working/stage6b_production_runtime_report.json').write_text(
    json.dumps(_S6B_EVIDENCE,sort_keys=True,allow_nan=False)+'\n')
Path('/kaggle/working/stage6b_production_validation.json').write_text(
    json.dumps(_S6B_VALIDATION,sort_keys=True,indent=2,allow_nan=False)+'\n')
print(json.dumps({'event':'stage6b_full_current_input_completed','status':_S6B_VALIDATION['status'],
    'actual_current_molecules':_S6B_VALIDATION['actual_current_molecules'],
    'ten_format_assertions':_S6B_VALIDATION['submission_validation'],
    'same_run_differences':_S6B_VALIDATION['same_run_differences'],
    'whole_notebook_seconds':_S6B_EVIDENCE['whole_notebook_elapsed_seconds_at_final_evidence'],
    'technical_execution_passed':_S6B_VALIDATION.get('technical_execution_passed'),
    'submission_ready':_S6B_VALIDATION.get('submission_ready'),
    'new_250_np_validation_run':False,'leaderboard_gain_claimed':False}),flush=True)
if _S6B_VALIDATION.get('technical_execution_passed') is not True:
    raise RuntimeError('Actual full-input format, source, model, or causal-ranking checks did not pass')
'''


def build_notebook(baseline_bytes, original_metadata, diagnostic, *, template_path=None):
    """Original separate entry: require the actual Kaggle T4x2 diagnostic."""
    return _build_notebook(baseline_bytes, original_metadata, diagnostic,
        diagnostic_provider='kaggle_t4x2', diagnostic_qualification=None, template_path=template_path)


def build_notebook_from_autodl(baseline_bytes, original_metadata, diagnostic, qualification, *, template_path=None):
    """Construct source from verified RTX evidence; production still requires T4x2."""
    return _build_notebook(baseline_bytes, original_metadata, diagnostic,
        diagnostic_provider='autodl_rtx_pro_6000', diagnostic_qualification=qualification, template_path=template_path)


def _build_notebook(baseline_bytes, original_metadata, diagnostic, *, diagnostic_provider,
        diagnostic_qualification, template_path=None):
    """Construct source only; neither entry runs models or submits a Notebook."""
    patcher=_load('_s6b_prod_scoped_patcher',HERE/'patch_0531.py')
    paths=_load('_s6b_prod_full_paths',HERE/'production_paths.py')
    hooks=_load('_s6b_prod_activation_hooks',HERE/'fusion_hooks.py')
    if hashlib.sha256(baseline_bytes).hexdigest()!=patcher.BASELINE_SHA256 or original_metadata.get('id')!=patcher.ORIGINAL_ID:
        raise ValueError('Exact protected baseline source and metadata are required')
    sources={name:(HERE/name).read_text() for name in FILES}
    for source in sources.values():ast.parse(source)
    commitments={name:hashlib.sha256(body.encode()).hexdigest() for name,body in sources.items()}
    if diagnostic_provider=='kaggle_t4x2':
        hooks.require_fixed_prior_diagnostic(diagnostic,expected_adapter_sha256=commitments['ours_adapter.py'],
            expected_manifest_sha256=MANIFEST_SHA256)
    elif diagnostic_provider=='autodl_rtx_pro_6000':
        hooks.require_fixed_prior_autodl_diagnostic(diagnostic,diagnostic_qualification,
            expected_adapter_sha256=commitments['ours_adapter.py'],expected_manifest_sha256=MANIFEST_SHA256)
    else:raise ValueError('Unrecognized diagnostic provider')
    original=json.loads(baseline_bytes)
    e160=patcher.patch_e160(patcher.decode_e160(patcher._source(original['cells'][36])))
    encoded=base64.b64encode(zlib.compress(e160.encode(),level=9)).decode()
    wrapper=("import base64 as _e160_b64,zlib as _e160_z\n"+f"_E160_CELL35_Z={encoded!r}\n"+
        "exec(compile(_e160_z.decompress(_e160_b64.b64decode(_E160_CELL35_Z)).decode(),'stage6b_prod_e160.py','exec'),globals())\n")
    c2=patcher.patch_c2(patcher._source(original['cells'][39]))
    notebook,routing=paths.transform_notebook(baseline_bytes,
        test_view_dir='/kaggle/working/stage6b_production/input',outer_source_overrides={36:wrapper,39:c2})
    pack={name:(commitments[name],base64.b85encode(lzma.compress(body.encode())).decode()) for name,body in sources.items()}
    diagnostic_body=json.dumps(diagnostic,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
    qualification_body=json.dumps(diagnostic_qualification,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
    parameters='\n'.join((f'EXPECTED_STAGE5_MANIFEST_SHA256={MANIFEST_SHA256!r}',
        f'_S6B_SOURCE_PACK={pack!r}',f'_S6B_DIAGNOSTIC_PACK={base64.b85encode(lzma.compress(diagnostic_body)).decode()!r}',
        f'_S6B_DIAGNOSTIC_SHA256={hashlib.sha256(diagnostic_body).hexdigest()!r}',
        f'_S6B_DIAGNOSTIC_PROVIDER={diagnostic_provider!r}',
        f'_S6B_QUALIFICATION_PACK={base64.b85encode(lzma.compress(qualification_body)).decode()!r}',
        f'_S6B_QUALIFICATION_SHA256={hashlib.sha256(qualification_body).hexdigest()!r}'))+'\n'
    template=Path(template_path) if template_path else HERE.parents[1]/'notebooks/stage5_dataset2_public3/stage5-bound.ipynb'
    raw_bootstrap=json.loads(template.read_text())['cells'][2]['source']
    bootstrap=''.join(raw_bootstrap) if isinstance(raw_bootstrap,list) else raw_bootstrap
    if not bootstrap.startswith('# Source/wheels first; no large catalogue scan or copy here.'):
        raise ValueError('Use the committed source/wheels-only bootstrap')
    bootstrap=bootstrap.replace("Path('/kaggle/temp/casmi26-stage5')","Path('/kaggle/temp/casmi26-stage6b-production')")
    bootstrap=bootstrap.replace('NOTEBOOK_STARTED=time.monotonic()','NOTEBOOK_STARTED=_S6B_NOTEBOOK_STARTED')
    prep=parameters+PREPARE+'\n'+bootstrap+'\n'+POST_BOOTSTRAP
    for source in (prep,CAPTURE,FINAL):ast.parse(source)
    def cell(source):return {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':source}
    notebook['cells'].insert(37,cell(CAPTURE))
    notebook['cells'].insert(0,cell(prep))
    notebook['cells'].append(cell(FINAL))
    original_intro=patcher._source(notebook['cells'][2])
    notebook['cells'][2]['source']=(
        '# Fixed-prior full-current-input experiment\n'
        'The original 0.531 Notebook is preserved separately. This private fork uses a shared conservative pruning view, '
        'the original complete pipeline, candidate-only five-fold Stage5 NN/CF scores, and cached same-run baseline replay. '
        'The user waived the new NP250 comparison. No new CV or leaderboard improvement is claimed. '
        f'Public 400 and all hidden molecules execute in full; the prior {diagnostic["molecules"]}-query '
        f'{diagnostic_provider} diagnostic does not establish full400 Kaggle performance.\n\n'
        'The original documentation and attribution are retained below. Its score history describes the upstream recipes, '
        'not a measured score for this new experiment.\n\n'+original_intro)
    metadata=copy.deepcopy(original_metadata)
    metadata.update(id=KERNEL,title='CASMI26 Slot1 Fixed-Prior Five-Fold Full GPU Fusion',
        code_file='stage6b-production.ipynb',is_private=True,enable_gpu=True,enable_internet=False)
    metadata.pop('id_no',None)
    datasets=list(metadata.get('dataset_sources')or[])
    if patcher.STAGE5_DATASET not in datasets:datasets.append(patcher.STAGE5_DATASET)
    metadata['dataset_sources']=datasets
    for current in notebook['cells']:
        if current['cell_type']=='code':current['execution_count']=None;current['outputs']=[]
    receipt={'format':'stage6b-fixed-prior-production-source-build-v1','status':'SOURCE_BUILT_NOT_EXECUTED',
        'kernel_ref':KERNEL,'baseline_sha256':patcher.BASELINE_SHA256,'source_commitments':commitments,
        'actual_diagnostic_evidence_sha256':hashlib.sha256(diagnostic_body).hexdigest(),
        'diagnostic_provider':diagnostic_provider,
        'independent_diagnostic_qualification_sha256':hashlib.sha256(qualification_body).hexdigest(),
        'routing':routing,'all_original_mounts_preserved':True,'metadata_input_versions_finalized_by_root':False,
        'new_250_np_validation_run':False,'new_250_np_validation_waived_by_user':True,
        'full_current_input_required':True,'models_executed_by_builder':False,
        'original_notebook_overwritten':False,'competition_submission_performed':False}
    return notebook,metadata,receipt
