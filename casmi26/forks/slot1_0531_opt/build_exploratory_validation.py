"""Build the isolated actual-input NP250 validation Notebook; never execute it.

The generated notebook prepares a masked development view, runs the protected
baseline once with no-op capture hooks, then replays a predeclared three-method
comparison using actual corresponding-fold Stage5 scores.  Its outputs are
exploratory evidence, never an assertion of unbiased training exclusion.
"""
from __future__ import annotations

import argparse
import ast
import base64
import copy
import hashlib
import importlib.util
import json
import lzma
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
MANIFEST_SHA256 = "6c48fc79ba12144c9b078ff8b26a4a46ac9cab95138d80ace38045a12e4ffea1"
CV_CONTRACT_SHA256 = "8928f0672fbb809b488e75900711666cac272a2f4a6882512c167d19f3e669f3"
BASELINE_SHA256 = "ad960bf93b412612ed26d4d9cc3fe0e7945ca9265da386f5aa4a73706221609a"
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
DEV_DIR = "/kaggle/working/stage6b_validation/view"
MAX_NOTEBOOK_BYTES = 1_048_576
MAX_SDK_SOURCE_BYTES = 1_000_000
SOURCES = ("fold_reconstruction.py", "evaluation.py", "ours_adapter.py", "fusion_hooks.py",
           "cv_adapter_bridge.py", "reference_masking.py")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _pack_source(source, label):
    ast.parse(source)
    raw = source.encode()
    payload = base64.b85encode(lzma.compress(raw)).decode()
    return (f"# SHA-bound isolated Stage6B source: {label}\n"
        "import base64 as _s6b_unpack_b64,lzma as _s6b_unpack_lz,hashlib as _s6b_unpack_hash\n"
        f"_s6b_unpack_payload={payload!r}\n"
        "_s6b_unpack_decoder=_s6b_unpack_lz.LZMADecompressor()\n"
        "_s6b_unpack_body=_s6b_unpack_decoder.decompress(_s6b_unpack_b64.b85decode(_s6b_unpack_payload),max_length=5000001)\n"
        "assert len(_s6b_unpack_body)<=5000000 and _s6b_unpack_decoder.eof and not _s6b_unpack_decoder.unused_data\n"
        f"assert _s6b_unpack_hash.sha256(_s6b_unpack_body).hexdigest()=={_sha(raw)!r}\n"
        f"exec(compile(_s6b_unpack_body.decode(),{label!r},'exec'),globals())\n")


def sdk_normalized_source(notebook):
    """Official push-style cell-source join followed by default json.dumps."""
    normalized = copy.deepcopy(notebook)
    for cell in normalized["cells"]:
        source = cell.get("source")
        if isinstance(source, list):
            cell["source"] = "".join(source)
    return json.dumps(normalized).encode("utf8")


PREPARATION_PREFIX = r'''
import hashlib,importlib.util,json,os,sys,time,traceback
from pathlib import Path
_S6B_NOTEBOOK_STARTED=time.monotonic()
_S6B_PHASE='bootstrap'
_S6B_ROOT=Path('/kaggle/working/stage6b_validation')
_S6B_ROOT.mkdir(parents=True,exist_ok=True)
_S6B_PUBLIC_REPORT=Path('/kaggle/working/stage6b_exploratory_validation_report.json')
_S6B_FAILURE_REPORT=Path('/kaggle/working/stage6b_exploratory_validation_failure.json')
def _S6B_SHA(path,_Path=Path,_hashlib=hashlib):
    digest=_hashlib.sha256()
    with _Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''): digest.update(block)
    return digest.hexdigest()
def _S6B_FAILURE(error,stage=None):
    import json,time,traceback
    body={'format':'casmi26-stage6b-exploratory-validation-failure-v1',
        'status':'ACTUAL_EXPLORATORY_VALIDATION_FAILED','stage':stage or _S6B_PHASE,
        'error_class':type(error).__name__,'error_detail':str(error)[:700],
        'whole_notebook_elapsed_seconds':time.monotonic()-_S6B_NOTEBOOK_STARTED,
        'synthetic_success_claimed':False,'policy_approved':False,
        'competition_submission_performed':False}
    _S6B_FAILURE_REPORT.write_text(json.dumps(body,sort_keys=True,indent=2)+'\n')
    diagnostics=_S6B_ROOT/'private_diagnostics';diagnostics.mkdir(exist_ok=True)
    trace=diagnostics/'traceback_private.txt'
    trace.write_text(''.join(traceback.format_exception(type(error),error,error.__traceback__)))
    trace.chmod(0o600)
    print(json.dumps({k:v for k,v in body.items() if k!='error_detail'}),flush=True)
def _S6B_IPY_FAILURE(result):
    error=getattr(result,'error_in_exec',None) or getattr(result,'error_before_exec',None)
    if error is not None: _S6B_FAILURE(error)
try:
    get_ipython().events.register('post_run_cell',_S6B_IPY_FAILURE)
except NameError:
    pass
if bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')):
    raise RuntimeError('This development Notebook must never replace official hidden competition input')
'''


PREPARATION_RUNTIME = r'''
try:
    _S6B_PHASE='prepare_sources_and_original_fold_view'
    _S6B_STAGE5_BUNDLE_ROOT=BUNDLE_ROOT
    _S6B_DEPENDENCY_ROOT=DEPENDENCY_ROOT
    _S6B_CODE_ROOT=_S6B_ROOT/'_private_code'
    _S6B_CODE_ROOT.mkdir(mode=0o700,exist_ok=True)
    for name,source in _S6B_EMBEDDED_SOURCES.items():
        path=_S6B_CODE_ROOT/name
        path.write_text(source);path.chmod(0o600)
        if _S6B_SHA(path)!=_S6B_SOURCE_SHA256[name]: raise RuntimeError('Embedded reviewed source SHA mismatch')
    _S6B_CONTRACT_PATH=_S6B_CODE_ROOT/'original_cv_protocol_summary.json'
    _S6B_CONTRACT_PATH.write_text(_S6B_ORIGINAL_CONTRACT)
    _S6B_CONTRACT_PATH.chmod(0o600)
    if _S6B_SHA(_S6B_CONTRACT_PATH)!=_S6B_EXPECTED_CV_CONTRACT_SHA256:
        raise RuntimeError('Archived original CV contract SHA mismatch')
    sys.path[:0]=[str(_S6B_CODE_ROOT),str(_S6B_DEPENDENCY_ROOT),str(_S6B_STAGE5_BUNDLE_ROOT)]
    def _S6B_LOAD(name,filename):
        path=_S6B_CODE_ROOT/filename
        if _S6B_SHA(path)!=_S6B_SOURCE_SHA256[filename]: raise RuntimeError('Reviewed helper changed before actual import')
        spec=importlib.util.spec_from_file_location(name,path)
        module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
        return module
    _S6B_EVALUATION=_S6B_LOAD('_stage6b_actual_evaluation','evaluation.py')
    _S6B_HOOKS=_S6B_LOAD('_stage6b_actual_fusion_hooks','fusion_hooks.py')
    _S6B_ADAPTER=_S6B_LOAD('_stage6b_actual_ours_adapter','ours_adapter.py')
    _S6B_BRIDGE=_S6B_LOAD('_stage6b_actual_cv_bridge','cv_adapter_bridge.py')
    _S6B_MASKING=_S6B_LOAD('_private_stage6b_reference_mask_bound','reference_masking.py')
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count()!=2:
        raise RuntimeError('Actual CUDA and two allocated T4 devices are required')
    _S6B_GPU_PROBE=[]
    for index in range(2):
        name=torch.cuda.get_device_name(index)
        if 'T4' not in name: raise RuntimeError('Expected actual Tesla T4 allocation')
        with torch.cuda.device(index),torch.inference_mode():
            tensor=torch.arange(64,device=f'cuda:{index}',dtype=torch.float32).reshape(8,8)
            checksum=(tensor@tensor.T).sum().item()
            if not __import__('math').isfinite(checksum) or checksum<=0:
                raise RuntimeError('Actual device matmul failed')
            del tensor
        _S6B_GPU_PROBE.append({'device':f'cuda:{index}','name':name,'actual_matmul_completed':True,'checksum':checksum})
    print(json.dumps({'event':'stage6b_actual_t4x2_probe','gpus':_S6B_GPU_PROBE}),flush=True)
    _S6B_TRAIN_CANDIDATES=[p for p in Path('/kaggle/input').rglob('train.parquet')
        if p.is_file() and not p.is_symlink() and any(part.casefold()==_S6B_COMPETITION.casefold() for part in p.parts)]
    if len(_S6B_TRAIN_CANDIDATES)!=1:
        raise RuntimeError('Exactly one official competition train.parquet mount is required; no silent alternate-source fallback')
    _S6B_ORIGINAL_TRAIN=_S6B_TRAIN_CANDIDATES[0]
    _S6B_VIEW_DIR=Path(_S6B_DEV_DIR)
    _S6B_PREPARATION_AUDIT=_S6B_EVALUATION.prepare_validation_view(
        _S6B_STAGE5_BUNDLE_ROOT,_S6B_ORIGINAL_TRAIN,_S6B_CONTRACT_PATH,_S6B_VIEW_DIR,
        manifest_sha256=_S6B_EXPECTED_STAGE5_MANIFEST_SHA256,
        contract_sha256=_S6B_EXPECTED_CV_CONTRACT_SHA256,target_mean=3.03,seed=20261208)
    _S6B_PREPARATION_AUDIT_SHA256=_S6B_SHA(_S6B_VIEW_DIR/'actualselectionaudit.json')
    _S6B_IDENTITY_ROW=[row for row in manifest['files'] if row['path']=='src/chemistry/official_identity.py']
    if len(_S6B_IDENTITY_ROW)!=1: raise RuntimeError('One pinned official identity implementation is required')
    os.environ['S6B_DEV_MODE']='1'
    os.environ['S6B_DEV_DIR']=str(_S6B_VIEW_DIR)
    os.environ['S6B_REFERENCE_DENIALS']=str(_S6B_VIEW_DIR/'reference_identity_denials.json')
    os.environ['S6B_IDENTITY_SOURCE']=str(_S6B_STAGE5_BUNDLE_ROOT/'src/chemistry/official_identity.py')
    os.environ['S6B_IDENTITY_SOURCE_SHA256']=_S6B_IDENTITY_ROW[0]['sha256']
    os.environ['S6B_REFERENCE_EVENTS']=str(_S6B_VIEW_DIR/'reference_mask_events.jsonl')
    os.environ['S6B_REFERENCE_MASK_MODULE']=str(_S6B_CODE_ROOT/'reference_masking.py')
    os.environ['S6B_REFERENCE_MASK_SOURCE_SHA256']=_S6B_SOURCE_SHA256['reference_masking.py']
    _S6B_PYTHONPATH=[str(_S6B_CODE_ROOT),str(_S6B_DEPENDENCY_ROOT),str(_S6B_STAGE5_BUNDLE_ROOT)]
    if os.environ.get('PYTHONPATH'): _S6B_PYTHONPATH.append(os.environ['PYTHONPATH'])
    os.environ['PYTHONPATH']=os.pathsep.join(_S6B_PYTHONPATH)
    _S6B_PHASE='baseline_original_noop_capture'
    _S6B_PUBLIC_REPORT.write_text(json.dumps({'format':'casmi26-stage6b-exploratory-validation-v1',
        'status':'ACTUAL_INPUT_PREPARATION_COMPLETED_BASELINE_PENDING',
        'preparation_audit_sha256':_S6B_PREPARATION_AUDIT_SHA256,
        'molecules':250,'spectrum_selection':_S6B_PREPARATION_AUDIT['spectrum_selection'],
        'known_and_unknown_baseline_training_exposure':True,'policy_approved':False,
        'strict_nested_or_unbiased_estimate_claimed':False,'competition_submission_performed':False},
        sort_keys=True,indent=2)+'\n')
    print(json.dumps({'event':'stage6b_actual_input_preparation_completed','molecules':250,
        'spectra':_S6B_PREPARATION_AUDIT['spectrum_selection']['actual_spectra'],
        'original_molecular_folds_and_query_rows_verified':True,
        'reference_masking_runtime_completion_claimed':False}),flush=True)
except BaseException as error:
    _S6B_FAILURE(error,'preparation')
    raise
'''


ANALYSIS_RUNTIME = r'''
try:
    _S6B_PHASE='actual_reference_mask_closure_and_baseline_parity'
    import csv,math,resource,gc,json,os,sys,time,importlib.util
    from pathlib import Path
    import torch
    import pyarrow.parquet as _s6b_pq
    if bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or os.getenv('S6B_DEV_MODE')!='1':
        raise RuntimeError('Exploratory analysis requires the explicit development input view')
    if _S6B_SHA(_S6B_VIEW_DIR/'actualselectionaudit.json')!=_S6B_PREPARATION_AUDIT_SHA256:
        raise RuntimeError('Actual input-view audit changed during baseline execution')
    _S6B_REQUIRED_MASK_EVENTS=(
        'base_spec_cache_sid_alignment','external_delta_original_eligible_verified',
        'external_extension_identity_masked','external_extension_cache_sid_alignment',
        'apex_extlib_reference_identity_masked')
    _S6B_MASK_CLOSURE=_S6B_MASKING.verify_event_closure(
        Path(os.environ['S6B_REFERENCE_EVENTS']),required_events=_S6B_REQUIRED_MASK_EVENTS)
    if _S6B_MASK_CLOSURE.get('verified') is not True:
        raise RuntimeError('Actual reference mask closure was not verified: '+
            json.dumps(_S6B_MASK_CLOSURE.get('blocked_reasons',[]),sort_keys=True)[:500])
    if not isinstance(globals().get('_S6B_REPLAY_CACHE'),dict) or not callable(globals().get('_S6B_RERANK_MULTI')):
        raise RuntimeError('The actual full baseline did not export its complete E160 cache')
    _S6B_CACHE=_S6B_REPLAY_CACHE
    _S6B_TRUTH_ROWS=_s6b_pq.read_table(_S6B_VIEW_DIR/'private_truth.parquet').to_pylist()
    _S6B_TRUTH={row['molecule_id']:row for row in _S6B_TRUTH_ROWS}
    if len(_S6B_TRUTH)!=250 or set(_S6B_TRUTH)!=set(_S6B_CACHE['query_order']):
        raise RuntimeError('Baseline cache must cover the complete actual 250-NP cohort')
    if len({row['truth_key'] for row in _S6B_TRUTH_ROWS})!=250:
        raise RuntimeError('The paired molecular population is not identity-distinct')
    for mid,row in _S6B_TRUTH.items():
        row['forward_available']=any(value is not None for name in ('_ice_out','_gl_out')
            for value in _S6B_CACHE['scores'][name].get(mid,{}).values())
    def _S6B_READ_LISTS(path):
        with Path(path).open(newline='') as stream:
            rows=list(csv.DictReader(stream))
        if not rows or set(rows[0])!={'molecule_id','smiles'}:
            raise RuntimeError('Actual baseline/snapshot CSV schema changed')
        result={}
        for row in rows:
            candidates=row['smiles'].split(';')
            if not 1<=len(candidates)<=25 or any(not value or value!=value.strip() for value in candidates):
                raise RuntimeError('Actual baseline/snapshot has invalid serialized candidate tokens')
            result[row['molecule_id']]=candidates
        if len(result)!=len(rows) or set(result)!=set(_S6B_TRUTH):
            raise RuntimeError('Actual baseline/snapshot has incomplete or duplicate query IDs')
        return result
    _S6B_ACTUAL_BASELINE=_S6B_READ_LISTS(Path('/kaggle/working/submission.csv'))
    _S6B_SNAPSHOTS={name:_S6B_READ_LISTS(Path('/kaggle/working')/name) for name in (
        'submission_before_vt.csv','submission_pre_apex_extlib.csv','submission_pre_uniq.csv','submission_pre_overlay.csv')}
    if not callable(globals().get('_c2_chem')):
        raise RuntimeError('Actual baseline C2 chemistry helper was not exported')
    _S6B_FORMULA_FN,_S6B_BASELINE_C2_KEY_FN=_c2_chem()
    _S6B_IDENTITY_MODULE=importlib.util.spec_from_file_location('_stage6b_actual_metric_identity',
        _S6B_STAGE5_BUNDLE_ROOT/'src/chemistry/official_identity.py')
    _S6B_OFFICIAL_IDENTITY=importlib.util.module_from_spec(_S6B_IDENTITY_MODULE)
    sys.modules[_S6B_IDENTITY_MODULE.name]=_S6B_OFFICIAL_IDENTITY
    _S6B_IDENTITY_MODULE.loader.exec_module(_S6B_OFFICIAL_IDENTITY)
    _S6B_OFFICIAL_IDENTITY.assert_rdkit_version()
    _S6B_POLICY=_S6B_HOOKS.FusionPolicy(enabled=True,validation_mode='exploratory',
        negative_weight=.15,positive_weight=.08,c2_veto_margin=1.0,c2_priority_weight=0.0)
    # First parity run has no model scores and therefore no altered channel.
    # It must reproduce the complete actual baseline before expensive scoring.
    _S6B_PARITY=_S6B_COUNTERFACTUAL.replay_experiment(_S6B_CACHE,{},_S6B_SNAPSHOTS,
        rerank_multi=_S6B_RERANK_MULTI,formula_fn=_S6B_FORMULA_FN,key_fn=_S6B_BASELINE_C2_KEY_FN,
        policy=_S6B_POLICY,mix_channels=_S6B_HOOKS.add_orthogonal_channel,
        orthogonal_reranker=_S6B_HOOKS.rerank_with_orthogonal,
        heterogeneous_guard=_S6B_HOOKS.c2_heterogeneous_guard,actual_baseline=_S6B_ACTUAL_BASELINE)
    if _S6B_PARITY['audit'].get('actual_baseline_reproduced') is not True:
        raise RuntimeError('Pure baseline counterfactual replay did not reproduce actual lists')
    _S6B_PHASE='actual_corresponding_fold_stage5_gpu_scores'
    sys.path[:0]=[str(_S6B_CODE_ROOT),str(_S6B_DEPENDENCY_ROOT),str(_S6B_STAGE5_BUNDLE_ROOT)]
    _S6B_SOURCE_COLLISIONS=[name for name,module in sys.modules.items()
        if (name=='src' or name.startswith('src.')) and getattr(module,'__file__',None)
        and not Path(module.__file__).resolve().is_relative_to(_S6B_STAGE5_BUNDLE_ROOT.resolve())]
    if _S6B_SOURCE_COLLISIONS:
        raise RuntimeError('Baseline process imported a different src namespace; isolate actual scorer rather than silently mixing code')
    _S6B_REQUESTS=json.loads((_S6B_VIEW_DIR/'private_adapter_requests.json').read_text())
    for item in _S6B_REQUESTS:
        if item['fold']!=_S6B_TRUTH[item['molecule_id']]['fold']:
            raise RuntimeError('Observed request reporting fold differs from separate private truth fold')
    _S6B_SCORE_STARTED=time.monotonic()
    _S6B_SCORED=_S6B_BRIDGE.score_cache_by_heldout_fold(_S6B_CACHE,_S6B_REQUESTS,
        adapter_class=_S6B_ADAPTER.Stage5TopKAdapter,bundle_root=_S6B_STAGE5_BUNDLE_ROOT,
        expected_manifest_sha256=_S6B_EXPECTED_STAGE5_MANIFEST_SHA256,device='cuda:1',
        expected_query_count=250,spec_weight=.5,formula_weight=.5,formula_fn=_S6B_FORMULA_FN)
    torch.cuda.synchronize(1)
    _S6B_SCORE_SECONDS=time.monotonic()-_S6B_SCORE_STARTED
    _S6B_BRIDGE_AUDIT=_S6B_SCORED['audit']
    if (_S6B_BRIDGE_AUDIT.get('matching_heldout_pairs_only') is not True or
        _S6B_BRIDGE_AUDIT.get('five_fold_ensemble_on_validation') is not False or
        set(_S6B_BRIDGE_AUDIT['fold_query_counts'])!=set(map(str,range(5))) or
        sum(_S6B_BRIDGE_AUDIT['fold_query_counts'].values())!=250):
        raise RuntimeError('Actual Stage5 score run did not use all matching held-out pairs')
    if any(row['actual_adapter_report'].get('cuda_used') is not True
        or row['actual_adapter_report'].get('folds')!=[row['reporting_fold']]
        for row in _S6B_BRIDGE_AUDIT['fold_reports']):
        raise RuntimeError('Actual per-fold CUDA audit is missing')
    _S6B_PRIVATE_ANALYSIS=_S6B_ROOT/'private_analysis';_S6B_PRIVATE_ANALYSIS.mkdir(mode=0o700,exist_ok=True)
    _S6B_RAW_SCORE_PATH=_S6B_PRIVATE_ANALYSIS/'stage5_actual_candidate_scores_private.json'
    _S6B_RAW_SCORE_PATH.write_text(json.dumps(_S6B_SCORED,sort_keys=True,allow_nan=False)+'\n')
    _S6B_RAW_SCORE_PATH.chmod(0o600)
    _S6B_PHASE='cached_three_method_counterfactual_and_paired_metrics'
    _S6B_EXPERIMENT=_S6B_COUNTERFACTUAL.replay_experiment(_S6B_CACHE,_S6B_SCORED['ours_scores'],_S6B_SNAPSHOTS,
        rerank_multi=_S6B_RERANK_MULTI,formula_fn=_S6B_FORMULA_FN,key_fn=_S6B_BASELINE_C2_KEY_FN,
        policy=_S6B_POLICY,mix_channels=_S6B_HOOKS.add_orthogonal_channel,
        orthogonal_reranker=_S6B_HOOKS.rerank_with_orthogonal,
        heterogeneous_guard=_S6B_HOOKS.c2_heterogeneous_guard,actual_baseline=_S6B_ACTUAL_BASELINE)
    _S6B_METRICS={name:_S6B_EVALUATION.paired_metrics(_S6B_EXPERIMENT['baseline'],_S6B_EXPERIMENT[name],
        _S6B_TRUTH,identity=_S6B_OFFICIAL_IDENTITY.canonicalize_smiles_to_ik14,bootstrap=2000,seed=20261208)
        for name in ('baseline','fusion_only','fusion_with_veto')}
    _S6B_EXPERIMENT_PATH=_S6B_PRIVATE_ANALYSIS/'counterfactual_predictions_private.json'
    _S6B_EXPERIMENT_PATH.write_text(json.dumps(_S6B_EXPERIMENT,sort_keys=True,allow_nan=False)+'\n')
    _S6B_EXPERIMENT_PATH.chmod(0o600)
    # Prefer the predeclared veto policy; use fusion-only only if it independently
    # meets the same actual checks. No ranking or change fraction is manufactured.
    _S6B_SELECTED=None
    _S6B_VALIDATION_RECEIPTS={}
    for name in ('fusion_with_veto','fusion_only'):
        metric=_S6B_METRICS[name]
        meaningful=(metric['ranking_change_fraction']>0 and not
            metric['non_destructive_checks']['widespread_ranking_change_warning'])
        non_destructive=(metric['non_destructive_checks']['mean_rr_not_declined'] and
            metric['non_destructive_checks']['rank1_recall_not_declined'])
        receipt={'actual_model_scores':True,'actual_truth_labels':True,
            'identity_disjoint':_S6B_PREPARATION_AUDIT['original_molecular_folds']['original_molecular_folds_verified'],
            'identity_disjoint_scope':'Stage5 corresponding-fold training; upstream baseline has known and unknown exposure',
            'ours_fold_exclusion_verified':_S6B_BRIDGE_AUDIT['matching_heldout_pairs_only'],
            'reference_and_candidate_masks_verified':_S6B_MASK_CLOSURE['verified'],
            'reference_and_candidate_masks_scope':'Class-2-style reference denials; structures retained; not three-class CV',
            'paired_baseline_comparison':_S6B_EXPERIMENT['audit']['actual_baseline_reproduced'],
            'policy_selected_without_test_or_public_lb':True,'public_placeholder':False,'synthetic':False,
            'unique_validation_molecules':250,'interpretation':'exploratory',
            'upstream_checkpoint_training_exposure':{'known_in_sample_models':['X1Full'],
                'unverified_models':['V10','V9','V7','V11','public rankers and pretrained forward checkpoints']},
            'base_checkpoint_exclusion_verified':False,
            'stable_positive_validation_gain':False,'no_destructive_regression':bool(non_destructive),
            'nonzero_reasonable_changes':bool(meaningful),
            'mean_paired_rr_delta':metric['mean_paired_rr_delta'],
            'ranking_change_fraction':metric['ranking_change_fraction'],
            'heldout_hidden_or_LB_gain_claimed':False}
        _S6B_VALIDATION_RECEIPTS[name]=receipt
        if non_destructive and meaningful:
            _S6B_HOOKS.require_actual_validation(receipt,policy=_S6B_POLICY)
            if _S6B_SELECTED is None: _S6B_SELECTED=name
    _S6B_TOTAL_SECONDS=time.monotonic()-_S6B_NOTEBOOK_STARTED
    _S6B_RSS_BYTES=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024
    _S6B_CGROUP_PEAK=None
    for _s6b_cgroup_path in (Path('/sys/fs/cgroup/memory.peak'),Path('/sys/fs/cgroup/memory/memory.max_usage_in_bytes')):
        try:
            _s6b_value=int(_s6b_cgroup_path.read_text().strip())
            if _s6b_value>0:
                _S6B_CGROUP_PEAK={'source':str(_s6b_cgroup_path),'bytes':_s6b_value}
                break
        except (OSError,ValueError):
            continue
    _S6B_CUDA_PEAKS={str(index):{'allocated_bytes':torch.cuda.max_memory_allocated(index),
        'reserved_bytes':torch.cuda.max_memory_reserved(index)} for index in range(torch.cuda.device_count())}
    _S6B_REPORT={'format':'casmi26-stage6b-exploratory-validation-v1',
        'status':'ACTUAL_EXPLORATORY_COUNTERFACTUALS_COMPLETED',
        'policy_approved':_S6B_SELECTED is not None,'selected_predeclared_method':_S6B_SELECTED,
        'actual_baseline_replay_parity':True,'molecules':250,
        'spectrum_selection':_S6B_PREPARATION_AUDIT['spectrum_selection'],
        'original_molecular_folds_and_query_rowsets_recovered':True,
        'reference_policy':'NP_CLASS_2_STYLE_EXPLORATORY','all_three_np_classes_evaluated':False,
        'known_and_unknown_baseline_training_exposure':True,
        'strict_nested_or_unbiased_estimate_claimed':False,
        'predeclared_methods':['baseline','fusion_only','fusion_with_veto'],
        'predeclared_policy':{'forward_blind_weight':.15,'forward_covered_weight':.08,
            'c2_veto_margin':1.0,'c2_priority_weight':0.0,'step6_keep1':True},
        'fusion_weight_gate':'actual ICEBERG/GLACIER coverage; ionization polarity reported separately',
        'new_policy_selected_without_public_lb_tuning':True,'change_fraction_target_forced':False,
        'original_baseline_thresholds_may_have_public_or_panel_tuning':True,
        'metrics':_S6B_METRICS,'exploratory_validation_receipts':_S6B_VALIDATION_RECEIPTS,
        'actual_reference_mask_closure':_S6B_MASK_CLOSURE,
        'stage5_gpu_audit':_S6B_BRIDGE_AUDIT,
        'counterfactual_audit_summary':{key:value for key,value in _S6B_EXPERIMENT['audit'].items()
            if key not in ('baseline_c2','fusion_c2','guarded_c2')},
        'gpus':_S6B_GPU_PROBE,'stage5_scoring_elapsed_seconds':_S6B_SCORE_SECONDS,
        'whole_notebook_elapsed_seconds':_S6B_TOTAL_SECONDS,
        'process_peak_rss_bytes':_S6B_RSS_BYTES,'cuda_peaks_at_analysis':_S6B_CUDA_PEAKS,
        'container_peak_memory':_S6B_CGROUP_PEAK,
        'resource_checks':{'whole_notebook_within_60_minutes':_S6B_TOTAL_SECONDS<=3600,
            'process_peak_rss_below_26_GiB':_S6B_RSS_BYTES<26*1024**3,
            'host_cgroup_peak_below_26_GiB':(_S6B_CGROUP_PEAK['bytes']<26*1024**3 if _S6B_CGROUP_PEAK else None),
            'cuda_reported_allocated_peak_below_14_GiB_each':all(v['allocated_bytes']<14*1024**3 for v in _S6B_CUDA_PEAKS.values()),
            'full400_production_time_measured':False,'earlier_baseline_peak_reset_history_verified':False,
            'total_device_vram_peak_verified':False},
        'artifact_commitments':{'preparation_audit_sha256':_S6B_PREPARATION_AUDIT_SHA256,
            'source_sha256':_S6B_SOURCE_SHA256,'cv_contract_sha256':_S6B_EXPECTED_CV_CONTRACT_SHA256,
            'baseline_csv_sha256':_S6B_SHA('/kaggle/working/submission.csv'),
            'private_raw_scores_sha256':_S6B_SHA(_S6B_RAW_SCORE_PATH),
            'private_counterfactual_predictions_sha256':_S6B_SHA(_S6B_EXPERIMENT_PATH)},
        'raw_scores_and_truth_stay_in_private_work_directory':True,
        'competition_submission_performed':False,'full400_production_runtime_or_LB_gain_claimed':False}
    _S6B_PUBLIC_REPORT.write_text(json.dumps(_S6B_REPORT,sort_keys=True,indent=2,allow_nan=False)+'\n')
    _S6B_PHASE='completed'
    print(json.dumps({'status':_S6B_REPORT['status'],'molecules':250,'policy_approved':_S6B_REPORT['policy_approved'],
        'selected_method':_S6B_SELECTED,'stage5_scoring_seconds':_S6B_SCORE_SECONDS,
        'whole_notebook_seconds':_S6B_TOTAL_SECONDS,
        'baseline_mrr25':_S6B_METRICS['baseline']['baseline']['mrr_at_25'],
        'method_mean_rr_deltas':{name:value['mean_paired_rr_delta'] for name,value in _S6B_METRICS.items()},
        'strict_nested_or_unbiased_estimate_claimed':False}),flush=True)
except BaseException as error:
    _S6B_FAILURE(error)
    raise
'''


def sources(*, template_path=None):
    """Return reviewed generated cell sources and commitments, without executing."""
    project = HERE.parents[1]
    template_path = Path(template_path) if template_path else project / "notebooks/stage5_dataset2_public3/stage5-bound.ipynb"
    template = json.loads(template_path.read_text())
    bootstrap = template["cells"][2]["source"]
    bootstrap = "".join(bootstrap) if isinstance(bootstrap, list) else bootstrap
    if not bootstrap.startswith("# Source/wheels first; no large catalogue scan or copy here."):
        raise ValueError("Use the committed Stage5 source/wheels-only bootstrap")
    if bootstrap.count("Path('/kaggle/temp/casmi26-stage5')") != 1:
        raise ValueError("Unexpected Stage5 bootstrap temporary path")
    bootstrap = bootstrap.replace("Path('/kaggle/temp/casmi26-stage5')", "Path('/kaggle/temp/casmi26-stage6b-validation')")
    embedded = {name: (HERE / name).read_text() for name in SOURCES}
    for source in embedded.values():
        ast.parse(source)
    if "def verify_event_closure(" not in embedded["reference_masking.py"]:
        raise ValueError("Actual runtime reference-mask closure helper is required")
    contract = (HERE / "contracts/original_cv_protocol_summary.json").read_text()
    if _sha(contract.encode()) != CV_CONTRACT_SHA256:
        raise ValueError("Exact original aggregate CV contract changed")
    commitments = {name: _sha(body.encode()) for name, body in embedded.items()}
    parameters = "\n".join((
        f"EXPECTED_STAGE5_MANIFEST_SHA256={MANIFEST_SHA256!r}",
        f"_S6B_EXPECTED_STAGE5_MANIFEST_SHA256={MANIFEST_SHA256!r}",
        f"_S6B_EXPECTED_CV_CONTRACT_SHA256={CV_CONTRACT_SHA256!r}",
        f"_S6B_COMPETITION={COMPETITION!r}",
        f"_S6B_DEV_DIR={DEV_DIR!r}",
        f"_S6B_EMBEDDED_SOURCES={embedded!r}",
        f"_S6B_SOURCE_SHA256={commitments!r}",
        f"_S6B_ORIGINAL_CONTRACT={contract!r}", ""))
    preparation = parameters + PREPARATION_PREFIX + "\ntry:\n" + "\n".join("    " + line for line in bootstrap.splitlines()) + (
        "\nexcept BaseException as error:\n    _S6B_FAILURE(error,'bootstrap')\n    raise\n") + PREPARATION_RUNTIME
    ast.parse(preparation); ast.parse(ANALYSIS_RUNTIME)
    return preparation, ANALYSIS_RUNTIME, {"source_sha256": commitments,
        "cv_contract_sha256": CV_CONTRACT_SHA256, "stage5_manifest_sha256": MANIFEST_SHA256,
        "source_only_bootstrap_sha256": _sha(bootstrap.encode())}


def build(*, output_dir, baseline_path=None, metadata_path=None, template_path=None):
    baseline_path = Path(baseline_path) if baseline_path else HERE / "baseline/casmi26-lb-0-531-neural-rank-1-swap.ipynb"
    metadata_path = Path(metadata_path) if metadata_path else HERE / "baseline/kernel-metadata.json"
    baseline = baseline_path.read_bytes()
    if _sha(baseline) != BASELINE_SHA256:
        raise ValueError("Protected original Version 2 bytes changed")
    original_metadata = json.loads(metadata_path.read_text())
    preparation, analysis, commitments = sources(template_path=template_path)
    composer = _load("_stage6b_exploratory_validation_composer", HERE / "validation_builder.py")
    notebook, metadata, composition = composer.build_validation_notebook(baseline, original_metadata,
        preparation_source=_pack_source(preparation, "stage6b_actual_preparation.py"),
        analysis_source=_pack_source(analysis, "stage6b_actual_counterfactual_analysis.py"), dev_dir=DEV_DIR)
    # Shorten only the inherited non-executable introduction. The exact original
    # remains in baseline/, and no ranking/model/routing source is removed here.
    original_intro = json.loads(baseline)["cells"][0]
    intro_source = original_intro["source"]
    intro_source = "".join(intro_source) if isinstance(intro_source, list) else intro_source
    acknowledgement_marker = "### Upstream Acknowledgements\n"
    if intro_source.count(acknowledgement_marker) != 1:
        raise ValueError("Preserve the protected source's upstream acknowledgement block")
    acknowledgements = intro_source.split(acknowledgement_marker, 1)[1].split("\n---", 1)[0]
    shortened_intro = 0
    for cell in notebook["cells"]:
        text = cell.get("source", "")
        text = "".join(text) if isinstance(text, list) else text
        if cell.get("cell_type") == "markdown" and text == intro_source:
            cell["source"] = ("# Slot1 exploratory NP250 validation\n"
                "Known/unknown upstream training exposure; not unbiased CV. Development only: never submit this Notebook. "
                "The protected original remains unchanged in baseline/.\n\n" + acknowledgement_marker + acknowledgements +
                "\nAnalog code and LightGBM weights retain their upstream source: "
                "[V66AG V1](https://www.kaggle.com/code/josepedrosolano/casmi26-v66ag?scriptVersionId=376615142) "
                "and its public Output.\n")
            shortened_intro += 1
    if shortened_intro != 1:
        raise ValueError("Expected exactly one inherited non-executable introduction")
    for cell in notebook["cells"]:
        if cell.get("cell_type") == "code":
            source = cell["source"]; source = "".join(source) if isinstance(source, list) else source
            ast.parse(source)
    body = (json.dumps(notebook, ensure_ascii=False, indent=1) + "\n").encode()
    if len(body) > MAX_NOTEBOOK_BYTES:
        raise ValueError("Generated Notebook exceeds the reviewed one-MiB source budget")
    sdk_source = sdk_normalized_source(notebook)
    if len(sdk_source) >= MAX_SDK_SOURCE_BYTES:
        raise ValueError("SDK-normalized source must remain below one million UTF8 bytes")
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Preserve previous generated source/receipts; choose a new output directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = metadata["code_file"]
    (output_dir / filename).write_bytes(body)
    (output_dir / "kernel-metadata.json").write_text(json.dumps(metadata, sort_keys=True, indent=2) + "\n")
    receipt = {"format": "casmi26-stage6b-exploratory-validation-source-build-v1",
        "status": "SOURCE_BUILT_NOT_EXECUTED", "composition": composition, **commitments,
        "notebook_sha256": _sha(body), "notebook_bytes": len(body),
        "sdk_normalized_source_utf8_bytes": len(sdk_source),
        "sdk_normalized_source_sha256": _sha(sdk_source),
        "sdk_source_below_960k_preferred_budget": len(sdk_source) < 960_000,
        "original_intro_markdown_shortened_for_source_budget": True,
        "original_upstream_acknowledgements_preserved_in_notebook": True,
        "ranking_or_model_code_removed_for_source_budget": False,
        "metadata_sha256": _sha((output_dir / "kernel-metadata.json").read_bytes()),
        "preparation_unpacked_source_sha256": _sha(preparation.encode()),
        "analysis_unpacked_source_sha256": _sha(analysis.encode()),
        "predeclared_methods": ["baseline", "fusion_only", "fusion_with_veto"],
        "predeclared_weights": {"forward_blind": .15, "forward_covered": .08, "c2_veto_margin": 1.0, "c2_priority_weight": 0.0},
        "reference_mask_runtime_verified_by_build": False,
        "actual_model_or_label_evaluation_executed_by_build": False,
        "actual_kaggle_execution_or_submission_performed": False,
        "not_for_competition_submission": True}
    (output_dir / "source_build_receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    receipt = build(output_dir=args.output_dir)
    print(json.dumps({"status": receipt["status"], "notebook_bytes": receipt["notebook_bytes"],
        "notebook_sha256": receipt["notebook_sha256"], "actual_kaggle_execution_or_submission_performed": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
