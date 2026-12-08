"""Build new single-RTX diagnostic sources; never execute inference or APIs.

The model-forward audit is reused verbatim from the pinned private diagnostic
builder. Only its hardware/input/output envelope changes. Existing Notebook,
adapter, and actual evidence files are never overwritten.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

ADAPTER_PIN = '567121955eaeb0426aa8d4ef289409e9998d869e8c14432cd82ab5dd897968bb'
BASE_BUILDER_PIN = '0eb24fdef18392a9356d075e5174e98db9f821f5d2dd0c20014bde2bd326727f'


PREFIX = r'''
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
'''


GPU_PROBE = r'''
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
'''


REQUEST_PAYLOAD = r'''
request_payload={'format':'stage6b-actual-public-top25-requests-v1','source_public_test_sha256':EXPECTED_PUBLIC_TEST_SHA256,
    'source_baseline_csv_sha256':BASELINE_SUBMISSION_SHA256,'bundle_manifest_sha256':EXPECTED_STAGE5_MANIFEST_SHA256,
    'adapter_source_sha256':ADAPTER_SOURCE_SHA256,'requests':requests}
request_bytes=(json.dumps(request_payload,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
expected_request_sha=hashlib.sha256(request_bytes).hexdigest()
if args.expected_request_payload_sha256 and args.expected_request_payload_sha256!=expected_request_sha:
    raise ValueError('Externally pinned actual observed request payload differs')
request_path=WORKING_ROOT/'autodl_diagnostic_requests.json';request_path.write_bytes(request_bytes)
if sha(request_path)!=expected_request_sha: raise RuntimeError('Serialized request bytes changed')
'''


REPORT_ENVELOPE = r'''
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
'''


def _replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError('Pinned diagnostic source transformation no longer matches')
    return source.replace(before, after, 1)


def source_text():
    here = Path(__file__).resolve().parent
    adapter = (here / 'ours_adapter.py').read_bytes()
    base_path = here / 'build_adapter_diagnostic.py'
    if hashlib.sha256(adapter).hexdigest() != ADAPTER_PIN or hashlib.sha256(base_path.read_bytes()).hexdigest() != BASE_BUILDER_PIN:
        raise ValueError('Frozen adapter/forward-audit builder changed')
    spec = importlib.util.spec_from_file_location('_stage6b_pinned_diagnostic_builder', base_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    body = module.RUNTIME
    start, end = body.index('if not torch.cuda.is_available():'), body.index('\nruntime_path=TEMP_ROOT/')
    body = body[:start] + GPU_PROBE + body[end:]
    body = _replace_once(body,
        "test_paths=[p for p in Path('/kaggle/input').rglob('test.parquet')\n    if not p.resolve().is_relative_to(BUNDLE_ROOT.resolve())]",
        'test_paths=[args.test_path]')
    body = _replace_once(body, 'adapter=module.Stage5TopKAdapter.from_bundle(BUNDLE_ROOT,',
        REQUEST_PAYLOAD + '\nadapter=module.Stage5TopKAdapter.from_bundle(BUNDLE_ROOT,')
    body = _replace_once(body, "        record={'fold':fold", "        if proof['checkpoint_sha256']!=expected_models[str(fold)]['formula' if name=='formula' else 'retriever']:\n            raise RuntimeError('Actually loaded checkpoint differs from immutable model bindings')\n        record={'fold':fold")
    body = _replace_once(body, "    if (WORKING_ROOT/'submission.csv').exists():", REPORT_ENVELOPE + "\n    if (WORKING_ROOT/'submission.csv').exists():")
    body = body.replace('len(requests)!=8', 'len(requests)!=len(DIAGNOSTIC_CANDIDATES)')
    body = body.replace('len(scores)!=8', 'len(scores)!=len(requests)')
    body = body.replace("'molecules':8", "'molecules':len(requests)")
    body = body.replace('cuda:1', 'cuda:0').replace('device1', 'device0')
    body = body.replace('torch.cuda.synchronize(1)', 'torch.cuda.synchronize(0)')
    body = body.replace('torch.cuda.max_memory_allocated(1)', 'torch.cuda.max_memory_allocated(0)')
    body = body.replace('torch.cuda.max_memory_reserved(1)', 'torch.cuda.max_memory_reserved(0)')
    body = body.replace('stage5_adapter_diagnostic_', 'stage5_adapter_autodl_diagnostic_')
    source = PREFIX + '\n' + body
    ast.parse(source)
    return source, adapter


def build(output_dir):
    source, adapter = source_text()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payloads = {'stage6b_autodl_diagnostic.py': source.encode(), 'ours_adapter.py': adapter}
    for name, data in payloads.items():
        path = output_dir / name
        if path.exists() and path.read_bytes() != data:
            raise ValueError('Refusing to overwrite different prior diagnostic sources')
        path.write_bytes(data)
    receipt = {'format': 'stage6b-autodl-diagnostic-source-build-v1',
        'runtime_source_sha256': hashlib.sha256(source.encode()).hexdigest(), 'adapter_source_sha256': ADAPTER_PIN,
        'pinned_forward_audit_builder_sha256': BASE_BUILDER_PIN, 'default_device': 'cuda:0',
        'default_actual_queries': 12, 'candidates_per_query': 25,
        'GPU_inference_executed_by_builder': False, 'remote_or_API_action_performed': False,
        'existing_Kaggle_diagnostic_modified': False}
    data = (json.dumps(receipt, indent=2) + '\n').encode()
    path = output_dir / 'source_build_receipt.json'
    if path.exists() and path.read_bytes() != data:
        raise ValueError('Refusing to overwrite a different prior source-build receipt')
    path.write_bytes(data)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(build(args.output_dir), sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
