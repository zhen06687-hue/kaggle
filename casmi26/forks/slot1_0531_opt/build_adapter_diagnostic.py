"""Build a private eight-query GPU diagnostic; never execute or submit it."""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path


MANIFEST_SHA256 = '6c48fc79ba12144c9b078ff8b26a4a46ac9cab95138d80ace38045a12e4ffea1'
PUBLIC_TEST_SHA256 = '2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0'
BASELINE_CSV_SHA256 = 'af9aec508539438eabd1922e05290a670e7dfa38dcfe09c27b732bbf290a037c'
KERNEL_REF = 'zgs6666/casmi26-slot1-stage5-topk-diagnostic'


RUNTIME = r'''
import importlib.util,math,resource,traceback
BOOTSTRAP_ELAPSED_SECONDS=time.monotonic()-NOTEBOOK_STARTED
sys.path.insert(0,str(DEPENDENCY_ROOT));sys.path.insert(1,str(BUNDLE_ROOT))
import torch
import numpy as np
import pyarrow.parquet as pq
from src.pipeline.stage2 import OBSERVED_COLUMNS
if not torch.cuda.is_available(): raise RuntimeError('Actual CUDA is unavailable')
if torch.cuda.device_count()!=2: raise RuntimeError('This diagnostic requires two allocated T4 devices')
if str(DEPENDENCY_ROOT.resolve()) in str(Path(torch.__file__).resolve()):
    raise RuntimeError('System CUDA Torch was unexpectedly replaced')
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
gpu_probe=[]
for index in range(2):
    name=torch.cuda.get_device_name(index)
    if 'T4' not in name: raise RuntimeError('Expected actual Tesla T4 allocation')
    with torch.cuda.device(index),torch.inference_mode():
        tensor=torch.arange(64,device=f'cuda:{index}',dtype=torch.float32).reshape(8,8)
        answer=(tensor@tensor.T).sum().item()
        if not math.isfinite(answer) or answer<=0: raise RuntimeError('Actual CUDA matmul probe failed')
        gpu_probe.append({'device':f'cuda:{index}','name':name,'actual_matmul_completed':True,
            'probe_checksum':answer,'capability':list(torch.cuda.get_device_capability(index))})
        del tensor
torch.cuda.synchronize(1)
torch.cuda.reset_peak_memory_stats(1)
print(json.dumps({'event':'actual_t4x2_probe','gpus':gpu_probe}),flush=True)

runtime_path=TEMP_ROOT/'stage6b_ours_adapter_diagnostic.py'
runtime_path.write_text(ADAPTER_SOURCE)
if sha(runtime_path)!=ADAPTER_SOURCE_SHA256: raise RuntimeError('Embedded adapter source SHA mismatch')
spec=importlib.util.spec_from_file_location('_stage6b_diagnostic_adapter',runtime_path)
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
test_paths=[p for p in Path('/kaggle/input').rglob('test.parquet')
    if not p.resolve().is_relative_to(BUNDLE_ROOT.resolve())]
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
if len(requests)!=8 or any(not 1<=len(row['spectra'])<=16 for row in requests):
    raise RuntimeError('All eight public queries require their real observed spectra')
if any(len(row['candidates'])!=25 for row in requests): raise RuntimeError('Exact Top25 candidate input required')

adapter=module.Stage5TopKAdapter.from_bundle(BUNDLE_ROOT,
    expected_manifest_sha256=EXPECTED_STAGE5_MANIFEST_SHA256,device='cuda:1',query_batch_size=4)
original_loader=adapter.fold_loader
loaded_models=[]
def measured_loader(fold,device):
    started=time.monotonic()
    nn,cf=original_loader(fold,device)
    for name,model,proof in (('spectrum',nn.spectrum,nn.provenance),
                           ('molecular',nn.molecular,nn.provenance),
                           ('formula',cf.model,cf.provenance)):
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
    torch.cuda.synchronize(1)
    scoring_seconds=time.monotonic()-scoring_started
    if len(scores)!=8 or adapter.last_report['folds']!=list(range(5)):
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
           or row['tensor_devices']!=['cuda:1'] for row in loaded_models):
        raise RuntimeError('Actual model precision/device audit failed')
    output_scores=WORKING_ROOT/'stage5_adapter_diagnostic_scores.json'
    output_scores.write_text(json.dumps(scores,sort_keys=True,indent=2,allow_nan=False)+'\n')
    report={'format':'stage6b-stage5-topk-gpu-diagnostic-v1','status':'ACTUAL_GPU_DIAGNOSTIC_COMPLETED',
        'baseline_submission_sha256':BASELINE_SUBMISSION_SHA256,
        'public_test_sha256':sha(test_paths[0]),'bundle_manifest_sha256':EXPECTED_STAGE5_MANIFEST_SHA256,
        'adapter_source_sha256':ADAPTER_SOURCE_SHA256,'molecules':8,'candidates_per_molecule':25,
        'actual_neural_candidate_scores':sum(sum(row['spec_available']) for row in scores),
        'actual_formula_candidate_scores':sum(sum(row['formula_available']) for row in scores),
        'missing_formula_by_query':[sum(not flag for flag in row['formula_available']) for row in scores],
        'actual_observed_spectra':sum(len(row['spectra']) for row in requests),
        'query_feature_columns':columns,'truth_columns_read_into_query_features':False,
        'gpus':gpu_probe,'predictor_device':'cuda:1','actual_gpu_forward_audit':loaded_models,
        'torch_version':torch.__version__,'cuda_version':torch.version.cuda,
        'system_torch_path':str(Path(torch.__file__).resolve()),
        'matmul_precision':torch.get_float32_matmul_precision(),'cuda_matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
        'bootstrap_elapsed_seconds':BOOTSTRAP_ELAPSED_SECONDS,'scoring_elapsed_seconds':scoring_seconds,
        'whole_notebook_elapsed_seconds':time.monotonic()-NOTEBOOK_STARTED,
        'peak_cuda_allocated_bytes_device1':torch.cuda.max_memory_allocated(1),
        'peak_cuda_reserved_bytes_device1':torch.cuda.max_memory_reserved(1),
        'process_peak_rss_bytes':int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024,
        'adapter_report':adapter.last_report,'scores_sha256':sha(output_scores),
        'baseline_rankings_modified':False,'submission_csv_created':False,
        'CV_or_leaderboard_gain_claimed':False,'full400_runtime_measured':False}
    if (WORKING_ROOT/'submission.csv').exists(): raise RuntimeError('Diagnostic must not create submission.csv')
    (WORKING_ROOT/'stage5_adapter_diagnostic_report.json').write_text(
        json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':report['status'],'molecules':8,'actual_neural_candidate_scores':report['actual_neural_candidate_scores'],
        'actual_formula_candidate_scores':report['actual_formula_candidate_scores'],
        'scoring_elapsed_seconds':scoring_seconds,'peak_cuda_allocated_bytes_device1':report['peak_cuda_allocated_bytes_device1'],
        'process_peak_rss_bytes':report['process_peak_rss_bytes'],'baseline_rankings_modified':False,
        'submission_csv_created':False,'CV_or_leaderboard_gain_claimed':False}),flush=True)
except BaseException as error:
    (WORKING_ROOT/'stage5_adapter_diagnostic_failure.json').write_text(json.dumps({
        'status':'ACTUAL_DIAGNOSTIC_FAILED','error_class':type(error).__name__,
        'elapsed_seconds':time.monotonic()-NOTEBOOK_STARTED,'loaded_component_audit':loaded_models,
        'baseline_rankings_modified':False,'submission_csv_created':False},sort_keys=True,indent=2)+'\n')
    raise
'''


def select_candidates(path):
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != BASELINE_CSV_SHA256:
        raise ValueError('Use the exact independently downloaded baseline v2 output CSV')
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 400 or len({row['molecule_id'] for row in rows}) != 400:
        raise ValueError('Baseline output must contain 400 unique public molecule IDs')
    real = [row for row in rows if len(row['smiles'].split(';')) == 25]
    if len(real) != 12:
        raise ValueError('Expected actual baseline v2 output with twelve real Top25 rows')
    return [{'molecule_id': row['molecule_id'], 'candidates': [
        {'candidate_id': f'baseline_rank_{rank:02d}', 'smiles': text}
        for rank, text in enumerate(row['smiles'].split(';'), 1)]} for row in real[:8]]


def build(*, baseline_csv, output_dir, template_path=None):
    here = Path(__file__).resolve().parent
    project_root = here.parents[1]
    if template_path is None:
        template_path = project_root / 'notebooks/stage5_dataset2_public3/stage5-bound.ipynb'
    template = json.loads(Path(template_path).read_text())
    bootstrap = ''.join(template['cells'][2]['source'])
    if not bootstrap.startswith('# Source/wheels first; no large catalogue scan or copy here.'):
        raise ValueError('Unexpected committed Stage5 source-only bootstrap')
    if bootstrap.count("Path('/kaggle/temp/casmi26-stage5')") != 1:
        raise ValueError('Source-only bootstrap temporary directory changed')
    bootstrap = bootstrap.replace("Path('/kaggle/temp/casmi26-stage5')", "Path('/kaggle/temp/casmi26-stage6b-diagnostic')")
    adapter_source = (here / 'ours_adapter.py').read_text()
    candidates = select_candidates(baseline_csv)
    parameters = '\n'.join([
        f'EXPECTED_STAGE5_MANIFEST_SHA256={MANIFEST_SHA256!r}',
        f'EXPECTED_PUBLIC_TEST_SHA256={PUBLIC_TEST_SHA256!r}',
        f'BASELINE_SUBMISSION_SHA256={BASELINE_CSV_SHA256!r}',
        f'DIAGNOSTIC_CANDIDATES={candidates!r}',
        f'ADAPTER_SOURCE={adapter_source!r}',
        f'ADAPTER_SOURCE_SHA256={hashlib.sha256(adapter_source.encode()).hexdigest()!r}',
    ])
    cells = [{'cell_type': 'markdown', 'metadata': {}, 'source': [
        '# Stage5 TopK GPU diagnostic\n',
        'Eight public queries × the exact baseline Top25 candidates; all five NN/CF folds.\n',
        'This private diagnostic changes no baseline ranking, creates no competition CSV, and makes no CV/leaderboard-gain claim.\n']}]
    for source in (parameters, bootstrap, RUNTIME):
        ast.parse(source)
        cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None,
                      'outputs': [], 'source': source.splitlines(keepends=True)})
    notebook = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3',
        'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}},
        'nbformat': 4, 'nbformat_minor': 5}
    metadata = {'id': KERNEL_REF, 'title': 'CASMI26 Slot1 Stage5 TopK Diagnostic',
        'code_file': 'stage5-topk-diagnostic.ipynb', 'language': 'python', 'kernel_type': 'notebook',
        'is_private': True, 'enable_gpu': True, 'enable_tpu': False, 'enable_internet': False,
        'machine_shape': 'NvidiaTeslaT4',
        'dataset_sources': ['zgs6666/casmi26-stage5-clean-gpu-assets/2'],
        'competition_sources': ['enveda-CASMI26-molecule-id-mass-spectra'],
        'kernel_sources': [], 'model_sources': []}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    notebook_path = output_dir / metadata['code_file']
    notebook_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + '\n')
    (output_dir / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    summary = {'format': 'stage6b-adapter-diagnostic-build-v1', 'kernel_ref': KERNEL_REF,
        'molecules': 8, 'candidates': 200, 'baseline_submission_sha256': BASELINE_CSV_SHA256,
        'adapter_source_sha256': hashlib.sha256(adapter_source.encode()).hexdigest(),
        'notebook_sha256': hashlib.sha256(notebook_path.read_bytes()).hexdigest(),
        'model_inference_executed_by_builder': False, 'competition_submission_created': False}
    (output_dir / 'build_receipt.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--baseline-csv', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(build(baseline_csv=args.baseline_csv, output_dir=args.output_dir), sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
