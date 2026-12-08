
"""Actual AutoDL single-RTX Top25 inference, no training or competition CSV."""
import argparse,csv,hashlib,json,os,platform,sys,time
from pathlib import Path
NOTEBOOK_STARTED=time.monotonic()
parser=argparse.ArgumentParser(__doc__)
for name in ('bundle-root','test-path','baseline-csv','adapter-path','output-dir'):
    parser.add_argument('--'+name,type=Path,required=True)
parser.add_argument('--dependency-root',type=Path)
parser.add_argument('--runtime-source-sha256',required=True)
parser.add_argument('--expected-request-payload-sha256')
parser.add_argument('--device',default='cuda:0')
parser.add_argument('--molecules','--query-count',dest='molecules',type=int,default=12)
args=parser.parse_args()
def sha(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()
ACTUAL_RUNTIME_SOURCE_SHA256=sha(__file__)
if ACTUAL_RUNTIME_SOURCE_SHA256!=args.runtime_source_sha256:
    raise ValueError('Root-pinned uploaded runtime SHA mismatch')
EXPECTED_STAGE5_MANIFEST_SHA256='6c48fc79ba12144c9b078ff8b26a4a46ac9cab95138d80ace38045a12e4ffea1'
EXPECTED_PUBLIC_TEST_SHA256='2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0'
BASELINE_SUBMISSION_SHA256='af9aec508539438eabd1922e05290a670e7dfa38dcfe09c27b732bbf290a037c'
ADAPTER_SOURCE_SHA256='567121955eaeb0426aa8d4ef289409e9998d869e8c14432cd82ab5dd897968bb'
if sha(args.adapter_path)!=ADAPTER_SOURCE_SHA256: raise ValueError('Frozen adapter source changed')
if sha(args.test_path)!=EXPECTED_PUBLIC_TEST_SHA256: raise ValueError('Official public test bytes changed')
if sha(args.baseline_csv)!=BASELINE_SUBMISSION_SHA256: raise ValueError('Actual baseline v2 output bytes changed')
BUNDLE_ROOT=args.bundle_root.resolve()
manifest_path=BUNDLE_ROOT/'stage5_bundle_manifest.json'
if sha(manifest_path)!=EXPECTED_STAGE5_MANIFEST_SHA256: raise ValueError('Formal model bundle manifest changed')
manifest=json.loads(manifest_path.read_text())
assets={row['path']:row for row in manifest['files']}
def checked_asset(relative):
    part=Path(relative)
    if part.is_absolute() or '..' in part.parts: raise ValueError('Unsafe source asset path')
    path=BUNDLE_ROOT/part;cursor=path
    while cursor!=BUNDLE_ROOT:
        if cursor.is_symlink(): raise ValueError('Symlink source asset')
        cursor=cursor.parent
    if not path.is_file() or not path.resolve().is_relative_to(BUNDLE_ROOT): raise ValueError('Missing source asset')
    return path
verified_source_files=0
for row in manifest['files']:
    if row['role']=='source':
        path=checked_asset(row['path'])
        if path.stat().st_size!=row['size_bytes'] or sha(path)!=row['sha256']:
            raise ValueError('Bound model source bytes changed')
        verified_source_files+=1
provenance_relative=manifest['layout']['model_provenance']
provenance_path=checked_asset(provenance_relative)
if sha(provenance_path)!=assets[provenance_relative]['sha256']: raise ValueError('Model provenance changed')
provenance=json.loads(provenance_path.read_text())
if len(provenance['folds'])!=5 or {row['fold'] for row in provenance['folds']}!=set(range(5)):
    raise ValueError('Exactly five actual model pairs required')
expected_models={str(row['fold']):{kind:row[kind]['checkpoint_sha256'] for kind in ('retriever','formula')}
    for row in provenance['folds']}
for row in provenance['folds']:
    for kind in ('retriever','formula'):
        item=row[kind];record=assets[item['path']]
        if record['role']!='model' or record['sha256']!=item['checkpoint_sha256']:
            raise ValueError('Actual model/provenance/manifest SHA mismatch')
DEPENDENCY_ROOT=args.dependency_root.resolve() if args.dependency_root else BUNDLE_ROOT/'.no_dependency_overlay'
if (DEPENDENCY_ROOT/'torch').exists(): raise RuntimeError('Never replace existing CUDA Torch')
WORKING_ROOT=args.output_dir.resolve();WORKING_ROOT.mkdir(parents=True,exist_ok=True)
if any(WORKING_ROOT.iterdir()): raise ValueError('Use a fresh empty diagnostic output directory')
TEMP_ROOT=WORKING_ROOT/'runtime';TEMP_ROOT.mkdir()
ADAPTER_SOURCE=args.adapter_path.read_text()
with args.baseline_csv.open(newline='') as stream:baseline_rows=list(csv.DictReader(stream))
if len(baseline_rows)!=400 or len({row['molecule_id'] for row in baseline_rows})!=400:
    raise ValueError('Actual baseline must retain 400 unique IDs')
real_rows=[row for row in baseline_rows if len(row['smiles'].split(';'))==25]
if len(real_rows)!=12 or not 8<=args.molecules<=12:
    raise ValueError('Only the twelve genuine Top25 pools exist; never fabricate thirty')
DIAGNOSTIC_CANDIDATES=[{'molecule_id':row['molecule_id'],'candidates':[
    {'candidate_id':f'baseline_rank_{rank:02d}','smiles':text}
    for rank,text in enumerate(row['smiles'].split(';'),1)]} for row in real_rows[:args.molecules]]


import importlib.util,math,resource,traceback
BOOTSTRAP_ELAPSED_SECONDS=time.monotonic()-NOTEBOOK_STARTED
sys.path.insert(0,str(DEPENDENCY_ROOT));sys.path.insert(1,str(BUNDLE_ROOT))
import torch
import numpy as np
import pyarrow.parquet as pq
from src.pipeline.stage2 import OBSERVED_COLUMNS

from src.chemistry.official_identity import assert_rdkit_version
assert_rdkit_version()
if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
    raise RuntimeError('The actual single AutoDL CUDA GPU is required')
device=torch.device(args.device)
if device.type!='cuda' or device.index not in (None,0): raise ValueError('Use the actual single GPU CUDA0')
name=torch.cuda.get_device_name(0)
if 'RTX PRO 6000' not in ' '.join(name.upper().split()): raise RuntimeError('Actual authorized RTX PRO 6000 required')
if str(DEPENDENCY_ROOT.resolve()) in str(Path(torch.__file__).resolve()):
    raise RuntimeError('Existing CUDA Torch was unexpectedly replaced')
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
with torch.cuda.device(0),torch.inference_mode():
    tensor=torch.arange(64,device='cuda:0',dtype=torch.float32).reshape(8,8)
    answer=(tensor@tensor.T).sum().item()
    if not math.isfinite(answer) or answer<=0: raise RuntimeError('Real CUDA matmul failed')
    del tensor
gpu_probe=[{'device':'cuda:0','name':name,'actual_matmul_completed':True,
    'probe_checksum':answer,'capability':list(torch.cuda.get_device_capability(0)),
    'total_memory_bytes':torch.cuda.get_device_properties(0).total_memory}]
torch.cuda.synchronize(0);torch.cuda.reset_peak_memory_stats(0)
print(json.dumps({'event':'actual_autodl_single_gpu_probe','gpus':gpu_probe}),flush=True)

runtime_path=TEMP_ROOT/'stage6b_ours_adapter_diagnostic.py'
runtime_path.write_text(ADAPTER_SOURCE)
if sha(runtime_path)!=ADAPTER_SOURCE_SHA256: raise RuntimeError('Embedded adapter source SHA mismatch')
spec=importlib.util.spec_from_file_location('_stage6b_diagnostic_adapter',runtime_path)
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
test_paths=[args.test_path]
if len(test_paths)!=1 or sha(test_paths[0])!=EXPECTED_PUBLIC_TEST_SHA256:
    raise RuntimeError('Diagnostic requires the exact official public placeholder test')
schema=pq.read_schema(test_paths[0])
columns=[column for column in OBSERVED_COLUMNS if column in schema.names]
required={'molecule_id','precursor_mz','ms2_mzs','ms2_normalized_intensities'}
if required-set(columns): raise RuntimeError('Official observed spectrum schema is incomplete')
selected_ids={row['molecule_id'] for row in DIAGNOSTIC_CANDIDATES}
groups={query:[] for query in selected_ids}
for batch in pq.ParquetFile(test_paths[0]).iter_batches(columns=columns,batch_size=256):
    for row in batch.to_pylist():
        query=str(row['molecule_id'])
        if query in groups: groups[query].append(row)
requests=[{'molecule_id':row['molecule_id'],'spectra':groups[row['molecule_id']],
    'candidates':row['candidates']} for row in DIAGNOSTIC_CANDIDATES]
if len(requests)!=len(DIAGNOSTIC_CANDIDATES) or any(not 1<=len(row['spectra'])<=16 for row in requests):
    raise RuntimeError('All eight public queries require their real observed spectra')
if any(len(row['candidates'])!=25 for row in requests): raise RuntimeError('Exact Top25 candidate input required')


request_payload={'format':'stage6b-actual-public-top25-requests-v1','source_public_test_sha256':EXPECTED_PUBLIC_TEST_SHA256,
    'source_baseline_csv_sha256':BASELINE_SUBMISSION_SHA256,'bundle_manifest_sha256':EXPECTED_STAGE5_MANIFEST_SHA256,
    'adapter_source_sha256':ADAPTER_SOURCE_SHA256,'requests':requests}
request_bytes=(json.dumps(request_payload,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
expected_request_sha=hashlib.sha256(request_bytes).hexdigest()
if args.expected_request_payload_sha256 and args.expected_request_payload_sha256!=expected_request_sha:
    raise ValueError('Externally pinned actual observed request payload differs')
request_path=WORKING_ROOT/'autodl_diagnostic_requests.json';request_path.write_bytes(request_bytes)
if sha(request_path)!=expected_request_sha: raise RuntimeError('Serialized request bytes changed')

adapter=module.Stage5TopKAdapter.from_bundle(BUNDLE_ROOT,
    expected_manifest_sha256=EXPECTED_STAGE5_MANIFEST_SHA256,device='cuda:0',query_batch_size=4)
original_loader=adapter.fold_loader
loaded_models=[]
def measured_loader(fold,device):
    started=time.monotonic()
    nn,cf=original_loader(fold,device)
    for name,model,proof in (('spectrum',nn.spectrum,nn.provenance),
                           ('molecular',nn.molecular,nn.provenance),
                           ('formula',cf.model,cf.provenance)):
        if proof['checkpoint_sha256']!=expected_models[str(fold)]['formula' if name=='formula' else 'retriever']:
            raise RuntimeError('Actually loaded checkpoint differs from immutable model bindings')
        record={'fold':fold,'component':name,'parameter_count':sum(p.numel() for p in model.parameters()),
            'floating_parameter_dtypes':sorted({str(p.dtype) for p in model.parameters() if p.is_floating_point()}),
            'tensor_devices':sorted({str(p.device) for p in [*model.parameters(),*model.buffers()]}),
            'checkpoint_sha256':proof['checkpoint_sha256'],'forward_calls':0,
            'forward_calls_in_inference_mode':0,'forward_calls_without_cuda_autocast':0}
        def check_forward(current,args,record=record):
            record['forward_calls']+=1
            record['forward_calls_in_inference_mode']+=int(torch.is_inference_mode_enabled())
            record['forward_calls_without_cuda_autocast']+=int(not torch.is_autocast_enabled())
            if not torch.is_inference_mode_enabled() or torch.is_autocast_enabled():
                raise RuntimeError('Diagnostic expected actual FP32 inference-mode model execution')
        model.register_forward_pre_hook(check_forward)
        loaded_models.append(record)
    loaded_models[-1]['pair_load_elapsed_seconds']=time.monotonic()-started
    return nn,cf
adapter.fold_loader=measured_loader
scoring_started=time.monotonic()
try:
    scores=adapter.score_requests(requests)
    torch.cuda.synchronize(0)
    scoring_seconds=time.monotonic()-scoring_started
    if len(scores)!=len(requests) or adapter.last_report['folds']!=list(range(5)):
        raise RuntimeError('Eight-query real five-fold scoring did not complete')
    by_id={row['molecule_id']:row for row in scores}
    for source in requests:
        result=by_id[source['molecule_id']]
        if result['candidate_ids']!=[row['candidate_id'] for row in source['candidates']]:
            raise RuntimeError('Candidate row identity/order changed')
        if result['smiles']!=[row['smiles'] for row in source['candidates']]:
            raise RuntimeError('Candidate serialized SMILES changed')
        if not all(result['spec_available']): raise RuntimeError('A Top25 neural candidate was not actually scored')
        for field in ('z_ours_spec','z_ours_formula'):
            if len(result[field])!=25 or not all(math.isfinite(x) for x in result[field]):
                raise RuntimeError('Diagnostic produced incomplete/nonfinite aligned scores')
    if len(loaded_models)!=15 or any(row['forward_calls']<1 for row in loaded_models):
        raise RuntimeError('All ten models must actually run, including both towers per retriever')
    if any(row['floating_parameter_dtypes']!=['torch.float32']
           or row['tensor_devices']!=['cuda:0'] for row in loaded_models):
        raise RuntimeError('Actual model precision/device audit failed')
    output_scores=WORKING_ROOT/'stage5_adapter_autodl_diagnostic_scores.json'
    output_scores.write_text(json.dumps(scores,sort_keys=True,indent=2,allow_nan=False)+'\n')
    report={'format':'stage6b-stage5-topk-gpu-diagnostic-v1','status':'ACTUAL_GPU_DIAGNOSTIC_COMPLETED',
        'baseline_submission_sha256':BASELINE_SUBMISSION_SHA256,
        'public_test_sha256':sha(test_paths[0]),'bundle_manifest_sha256':EXPECTED_STAGE5_MANIFEST_SHA256,
        'adapter_source_sha256':ADAPTER_SOURCE_SHA256,'molecules':len(requests),'candidates_per_molecule':25,
        'actual_neural_candidate_scores':sum(sum(row['spec_available']) for row in scores),
        'actual_formula_candidate_scores':sum(sum(row['formula_available']) for row in scores),
        'missing_formula_by_query':[sum(not flag for flag in row['formula_available']) for row in scores],
        'actual_observed_spectra':sum(len(row['spectra']) for row in requests),
        'query_feature_columns':columns,'truth_columns_read_into_query_features':False,
        'gpus':gpu_probe,'predictor_device':'cuda:0','actual_gpu_forward_audit':loaded_models,
        'torch_version':torch.__version__,'cuda_version':torch.version.cuda,
        'system_torch_path':str(Path(torch.__file__).resolve()),
        'matmul_precision':torch.get_float32_matmul_precision(),'cuda_matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
        'bootstrap_elapsed_seconds':BOOTSTRAP_ELAPSED_SECONDS,'scoring_elapsed_seconds':scoring_seconds,
        'whole_notebook_elapsed_seconds':time.monotonic()-NOTEBOOK_STARTED,
        'peak_cuda_allocated_bytes_device0':torch.cuda.max_memory_allocated(0),
        'peak_cuda_reserved_bytes_device0':torch.cuda.max_memory_reserved(0),
        'process_peak_rss_bytes':int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024,
        'adapter_report':adapter.last_report,'scores_sha256':sha(output_scores),
        'baseline_rankings_modified':False,'submission_csv_created':False,
        'CV_or_leaderboard_gain_claimed':False,'full400_runtime_measured':False}

    physical_memory=int(os.sysconf('SC_PHYS_PAGES'))*int(os.sysconf('SC_PAGE_SIZE'))
    cgroup_limits=[]
    for cgroup_path in (Path('/sys/fs/cgroup/memory.max'),Path('/sys/fs/cgroup/memory/memory.limit_in_bytes')):
        try:
            raw=cgroup_path.read_text().strip()
            if raw!='max' and int(raw)>0: cgroup_limits.append(int(raw))
        except (OSError,ValueError): pass
    source_commitments={'adapter_source_sha256':ADAPTER_SOURCE_SHA256,
        'bundle_manifest_sha256':EXPECTED_STAGE5_MANIFEST_SHA256,'public_test_sha256':EXPECTED_PUBLIC_TEST_SHA256,
        'baseline_submission_sha256':BASELINE_SUBMISSION_SHA256,'runtime_source_sha256':ACTUAL_RUNTIME_SOURCE_SHA256,
        'request_payload_sha256':sha(request_path)}
    report.update(format='stage6b-stage5-topk-autodl-diagnostic-v1',platform='autodl',
        status='ACTUAL_AUTODL_GPU_DIAGNOSTIC_COMPLETED',runtime_source_sha256=ACTUAL_RUNTIME_SOURCE_SHA256,
        actual_cuda_device_count=torch.cuda.device_count(),actual_cuda_available=torch.cuda.is_available(),
        source_commitments=source_commitments,expected_checkpoint_sha256_by_fold=expected_models,
        bundle_manifest_path=str(manifest_path),candidate_requests_path=request_path.name,
        request_payload_sha256=sha(request_path),expected_request_payload_sha256=expected_request_sha,
        expected_request_payload_supplied_externally=bool(args.expected_request_payload_sha256),
        physical_memory_total_bytes=physical_memory,cgroup_memory_max_bytes=min(cgroup_limits) if cgroup_limits else None,
        effective_memory_limit_bytes=min([physical_memory,*cgroup_limits]),
        python_version=platform.python_version(),python_executable=sys.executable,host_platform=platform.platform(),
        verified_source_file_count=verified_source_files,np250_validation_performed=False,
        kaggle_t4_runtime_measured=False,t4x2_verified=False,full400_runtime_measured=False,
        whole_diagnostic_elapsed_seconds=report['whole_notebook_elapsed_seconds'],
        AutoDL_measurement_is_not_Kaggle_T4_measurement=True,
        actual_polarity_counts={mode:sum(str(row.get('ionization_mode','')).strip().lower()==mode
            for group in requests for row in group['spectra']) for mode in ('positive','negative')})

    if (WORKING_ROOT/'submission.csv').exists(): raise RuntimeError('Diagnostic must not create submission.csv')
    (WORKING_ROOT/'stage5_adapter_autodl_diagnostic_report.json').write_text(
        json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':report['status'],'molecules':len(requests),'actual_neural_candidate_scores':report['actual_neural_candidate_scores'],
        'actual_formula_candidate_scores':report['actual_formula_candidate_scores'],
        'scoring_elapsed_seconds':scoring_seconds,'peak_cuda_allocated_bytes_device0':report['peak_cuda_allocated_bytes_device0'],
        'process_peak_rss_bytes':report['process_peak_rss_bytes'],'baseline_rankings_modified':False,
        'submission_csv_created':False,'CV_or_leaderboard_gain_claimed':False}),flush=True)
except BaseException as error:
    (WORKING_ROOT/'stage5_adapter_autodl_diagnostic_failure.json').write_text(json.dumps({
        'status':'ACTUAL_DIAGNOSTIC_FAILED','error_class':type(error).__name__,
        'elapsed_seconds':time.monotonic()-NOTEBOOK_STARTED,'loaded_component_audit':loaded_models,
        'baseline_rankings_modified':False,'submission_csv_created':False},sort_keys=True,indent=2)+'\n')
    raise
