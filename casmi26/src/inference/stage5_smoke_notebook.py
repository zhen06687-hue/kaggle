"""Pinned Stage5 Public3 rehearsal; every hidden/replaced input runs in full."""
from __future__ import annotations

import inspect
import json
import re


_WORKER = r'''
def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''): h.update(block)
    return h.hexdigest()

def checked_api(root, manifest_sha):
    manifest_path = root / 'stage5_bundle_manifest.json'
    if sha(manifest_path) != manifest_sha: raise ValueError('Stage5 manifest SHA changed')
    manifest = json.loads(manifest_path.read_text())
    rows = [r for r in manifest['files'] if r['path'] == 'src/inference/stage5_bundle.py' and r['role'] == 'source']
    if len(rows) != 1: raise ValueError('One pinned Stage5 bundle implementation is required')
    path = root / rows[0]['path']
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()) or sha(path) != rows[0]['sha256']:
        raise ValueError('Stage5 bundle implementation SHA changed')
    return runpy.run_path(str(path)), manifest

def main(argv=None):
    parser = argparse.ArgumentParser()
    for name in ('bundle-root', 'dependency-root', 'test-path', 'output-path', 'cache-root'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--bundle-manifest-sha256', required=True)
    parser.add_argument('--timeout-seconds', type=float, required=True)
    parser.add_argument('--full-benchmark', action='store_true')
    args = parser.parse_args(argv)
    if not 0 < args.timeout_seconds < 9*3600: raise ValueError('Invalid actual runtime deadline')
    def expired(signum, frame): raise TimeoutError('Actual Notebook worker deadline expired')
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, args.timeout_seconds)
    started = time.monotonic()
    sys.path[:0] = [str(args.dependency_root.resolve()), str(args.bundle_root.resolve())]
    sys.dont_write_bytecode = True
    input_sha = sha(args.test_path)
    api, manifest = checked_api(args.bundle_root, args.bundle_manifest_sha256)
    smoke = is_public_commit_smoke(input_sha) and not args.full_benchmark
    if not smoke:
        api['run_full_inference'](args.bundle_root, args.test_path, args.output_path,
            dependency_root=args.dependency_root, expected_manifest_sha256=args.bundle_manifest_sha256,
            require_t4x2=True, chemistry_workers=4, chemistry_cache_root=args.cache_root)
        return 0
    # Before creating any fallback artifact prove actual system CUDA + T4x2.
    api['verify_bundle'](args.bundle_root, expected_manifest_sha256=args.bundle_manifest_sha256, small_only=True)
    from src.inference.stage4_bundle import _system_cuda_snapshot, validate_cuda_inventory
    _system_cuda_snapshot(args.dependency_root)
    import torch
    if torch.cuda.is_available() is not True or torch.version.cuda is None:
        raise RuntimeError('Actual CUDA is required; no silent CPU smoke')
    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    validate_cuda_inventory(names, require_t4x2=True)
    print(json.dumps({'event':'stage5_public3_real_cuda', 'cuda_available':True, 'gpu_names':names,
        'system_cuda_torch_preserved':True, 'actual_inference_molecules_planned':3}), flush=True)
    import polars as pl
    frame = pl.read_parquet(args.test_path)
    all_ids = frame['molecule_id'].unique(maintain_order=True).to_list()
    ids = select_inference_ids(all_ids, True)
    sample_root = args.output_path.parent / 'stage5_public3'
    sample_root.mkdir(parents=True, exist_ok=True)
    subset = sample_root / 'test_first3.parquet'
    frame.filter(pl.col('molecule_id').is_in(ids)).write_parquet(subset)
    sample_output = sample_root / 'submission.csv'
    sample = api['run_full_inference'](args.bundle_root, subset, sample_output,
        dependency_root=args.dependency_root, expected_manifest_sha256=args.bundle_manifest_sha256,
        expected_molecules=3, require_t4x2=True, chemistry_workers=4, chemistry_cache_root=args.cache_root)
    if (sample['status'] != FULL_STATUS or sample['actual_inference_molecules'] != 3
            or sample['fallback_molecules'] != 0 or sample['actual_cuda_scoring_verified'] is not True
            or sample['catalogue']['rows'] != manifest['candidate_count']):
        raise RuntimeError('All three real full-model/full-catalogue predictions must succeed')
    from rdkit import Chem, rdBase
    from src.chemistry.official_identity import canonicalize_smiles_to_ik14
    from src.inference.submission import write_submission
    if rdBase.rdkitVersion != '2026.03.3': raise RuntimeError('The official RDKit pin is required')
    fallback = Chem.MolToSmiles(Chem.MolFromSmiles('CCO'), canonical=True, isomericSmiles=False)
    if not canonicalize_smiles_to_ik14(fallback): raise ValueError('Canonical fallback is invalid')
    predictions = pl.read_csv(sample_output, schema_overrides={'molecule_id':pl.String,'smiles':pl.String}).to_dicts()
    if sha(args.test_path) != input_sha or not is_public_commit_smoke(input_sha):
        raise RuntimeError('Public double lock changed before output composition')
    rows = compose_public_smoke_rows(all_ids, predictions, fallback)
    validation = write_submission(rows, all_ids, args.output_path)
    if not validation['all_passed'] or validation['assertions_count'] != 10 or validation['molecules'] != 400:
        raise RuntimeError('All ten actual submission checks are mandatory')
    elapsed = time.monotonic()-started
    sample_report = sample_output.with_name('stage5_offline_inference_report.json')
    report = {**sample, 'status':SMOKE_STATUS, 'test_molecules':400, 'test_spectra':frame.height,
        'actual_inference_molecules':3, 'fallback_molecules':397, 'all_current_test_molecules_inferred':False,
        'public_commit_shortcut_used':True, 'submission_validation':validation,
        'elapsed_seconds':elapsed, 'whole_worker_elapsed_seconds':elapsed,
        'actual_test_sha256':input_sha, 'submission_sha256':sha(args.output_path),
        'sample_report':{'path':'stage5_public3/stage5_offline_inference_report.json','sha256':sha(sample_report)},
        'sample_submission':{'path':'stage5_public3/submission.csv','sha256':sha(sample_output)},
        'sample_test':{'path':'stage5_public3/test_first3.parquet','sha256':sha(subset)},
        'smoke_policy':{'format':'casmi26-stage5-public3-doublelock-v1', 'public_test_sha256':PUBLIC_TEST_SHA256,
            'public_hash_matched':True, 'rerun_environment_empty':True, 'hidden_full_inference_enforced':True,
            'actual_real_predictions':3, 'canonical_fallback_rows':397},
        'timing':performance_report(actual_molecules=3,total_seconds=elapsed,loop_seconds=sample['inference_loop_elapsed_seconds']),
        'actual_full400_runtime_measured':False,'native_hidden_or_full400_success_claimed':False,
        'kaggle_submitted':False}
    args.output_path.with_name('stage5_offline_inference_report.json').write_text(
        json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':SMOKE_STATUS,'actual_inference_molecules':3,'fallback_molecules':397,
        'ten_format_assertions_passed':True,'timing':report['timing']}),flush=True)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
'''


def smoke_worker_source():
    from src.inference.stage5_runtime import (PUBLIC_TEST_SHA256, FULL_STATUS, SMOKE_STATUS,
        is_public_commit_smoke, select_inference_ids, compose_public_smoke_rows, performance_report)
    preamble = ("from __future__ import annotations\nimport argparse,hashlib,json,math,os,runpy,signal,sys,time\nfrom pathlib import Path\n"
        f"PUBLIC_TEST_SHA256={PUBLIC_TEST_SHA256!r}\nPUBLIC_MOLECULES=400\nSMOKE_MOLECULES=3\n"
        f"FULL_STATUS={FULL_STATUS!r}\nSMOKE_STATUS={SMOKE_STATUS!r}\n")
    return preamble + "\n\n".join(inspect.getsource(f) for f in
        (is_public_commit_smoke, select_inference_ids, compose_public_smoke_rows, performance_report)) + "\n" + _WORKER


BOOTSTRAP = r'''# Source/wheels first; no large catalogue scan or copy here.
import hashlib,importlib.metadata,importlib.util,json,os,re,runpy,subprocess,sys,time
from pathlib import Path,PurePosixPath
NOTEBOOK_STARTED=time.monotonic()
WORKING_ROOT=Path('/kaggle/working'); WORKING_ROOT.mkdir(parents=True,exist_ok=True)
TEMP_ROOT=Path('/kaggle/temp/casmi26-stage5'); TEMP_ROOT.mkdir(parents=True,exist_ok=True)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()
def safe(root,name):
    p=PurePosixPath(name)
    if not name or p.is_absolute() or p.as_posix()!=name or '\\' in name or any(x in {'.','..'} for x in p.parts):
        raise ValueError('Unsafe release path')
    q=root.joinpath(*p.parts)
    cur=root
    for part in p.parts:
        cur/=part
        if cur.is_symlink(): raise ValueError('Symlink asset')
    if not q.resolve().is_relative_to(root.resolve()) or not q.is_file(): raise ValueError('Missing asset')
    return q
matches=[p for p in Path('/kaggle/input').rglob('stage5_bundle_manifest.json') if p.is_file() and not p.is_symlink() and sha(p)==EXPECTED_STAGE5_MANIFEST_SHA256]
if len(matches)!=1: raise ValueError('Attach the one exact Stage5 Dataset')
BUNDLE_ROOT=matches[0].parent
manifest=json.loads(matches[0].read_text())
if manifest['format']!='casmi26-stage5-loose-offline-v1' or manifest['python_target']!='3.13' or manifest['torch_provider']!='system_cuda':
    raise ValueError('Wrong Stage5 runtime contract')
if manifest.get('release_stage')!='formal' or manifest.get('formal_release_evidence_verified') is not True:
    raise ValueError('Kaggle publication requires actual final CV, smoke24, full400 and compliance evidence')
for row in manifest['files']:
    if row['role'] not in {'catalog','embedding','spectral_library','bulk','model'}:
        p=safe(BUNDLE_ROOT,row['path'])
        if p.stat().st_size!=row['size_bytes'] or sha(p)!=row['sha256']: raise ValueError('Small/code/model integrity mismatch')
DEPENDENCY_ROOT=TEMP_ROOT/('dependencies-'+EXPECTED_STAGE5_MANIFEST_SHA256[:16])
DEPENDENCY_ROOT.mkdir(parents=True,exist_ok=True)
if (DEPENDENCY_ROOT/'torch').exists(): raise RuntimeError('Never override system CUDA Torch')
selected=[]
for dependency in manifest.get('dependencies',[]):
    distribution=dependency['distribution']; module=dependency.get('module'); pin=dependency['version']
    if distribution.lower().replace('_','-') in {'torch','torchvision','torchaudio'} or distribution.lower().startswith('nvidia'):
        raise ValueError('CPU/CUDA Torch wheels are forbidden')
    try: installed=importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError: installed=None
    norm=lambda value:'.'.join(str(int(p)) if p.isdigit() else p for p in str(value).split('.'))
    missing=installed is None or (module is not None and importlib.util.find_spec(module) is None)
    pinned=dependency.get('require_exact',distribution.lower() in {'rdkit','lightgbm','catboost'})
    if missing or (pinned and norm(installed)!=norm(pin)):
        selected.append(str(safe(BUNDLE_ROOT,dependency['wheel_path'])))
if selected:
    subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--no-index','--no-deps',
        '--upgrade','--target',str(DEPENDENCY_ROOT),*selected],check=True)
if (DEPENDENCY_ROOT/'torch').exists(): raise RuntimeError('Offline install replaced system CUDA Torch')
print(json.dumps({'event':'stage5_bootstrap','large_catalogue_sha_reads':0,'catalogue_bytes_copied':0,
    'missing_dependency_wheels_installed':len(selected),'system_cuda_torch_preserved_by_policy':True}),flush=True)
'''


INFERENCE = r'''# The fresh worker rechecks BOTH public smoke locks before any fallback.
tests=[p for p in Path('/kaggle/input').rglob('test.parquet') if not p.resolve().is_relative_to(BUNDLE_ROOT.resolve())]
if len(tests)!=1: raise ValueError('Competition current test input must be unambiguous')
worker=TEMP_ROOT/'stage5_public3_worker.py'
worker.write_text(PUBLIC3_WORKER_SOURCE)
if sha(worker)!=EXPECTED_PUBLIC3_WORKER_SHA256: raise ValueError('Public3 worker changed')
remaining=9*3600-(time.monotonic()-NOTEBOOK_STARTED)-30
if remaining<=0: raise TimeoutError('Bootstrap exhausted actual competition deadline')
env=dict(os.environ); env.update(PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1')
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','POLARS_MAX_THREADS'):
    env[name]='1'
arguments=[sys.executable,'-I','-B',str(worker),'--bundle-root',str(BUNDLE_ROOT),'--dependency-root',str(DEPENDENCY_ROOT),
    '--bundle-manifest-sha256',EXPECTED_STAGE5_MANIFEST_SHA256,'--test-path',str(tests[0]),
    '--output-path',str(WORKING_ROOT/'submission.csv'),'--cache-root',str(TEMP_ROOT/'runtime-cache'),
    '--timeout-seconds',str(remaining)]
if RUN_FULL400_BENCHMARK: arguments.append('--full-benchmark')
subprocess.run(arguments,env=env,check=True,timeout=remaining)
path=WORKING_ROOT/'stage5_offline_inference_report.json'; report=json.loads(path.read_text())
if report['status'] not in {'STAGE5_PUBLIC3_SMOKE_COMPLETED','STAGE5_FULL_INFERENCE_COMPLETED'}:
    raise RuntimeError('Actual worker did not finish successfully')
if not report['submission_validation']['all_passed'] or report['submission_validation']['assertions_count']!=10:
    raise RuntimeError('Ten actual format assertions required')
if not report['actual_cuda_scoring_verified']: raise RuntimeError('No real CUDA inference proof')
whole=time.monotonic()-NOTEBOOK_STARTED
if whole>=9*3600: raise TimeoutError('Actual Notebook deadline exceeded')
report.update(whole_notebook_elapsed_seconds=whole,whole_notebook_budget_seconds=9*3600,
    actual_full400_within_45_minutes_including_bootstrap=report['actual_inference_molecules']==400 and whole<=2700)
report['timing']['projected_400_whole_notebook_seconds']=report['timing']['projected_400_seconds']+whole-report['elapsed_seconds']
path.write_text(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n')
print(json.dumps({'status':report['status'],'actual_inference_molecules':report['actual_inference_molecules'],
    'fallback_molecules':report['fallback_molecules'],'whole_notebook_seconds':whole,'timing':report['timing'],
    'actual_full400_within_45_minutes_including_bootstrap':report['actual_full400_within_45_minutes_including_bootstrap'],
    'performance_projection_is_not_a_success_gate':True,'kaggle_submitted':False}),flush=True)
'''


def stage5_smoke_notebook(bundle_manifest_sha256, *, full400_benchmark=False):
    import hashlib
    if not isinstance(bundle_manifest_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", bundle_manifest_sha256) is None:
        raise ValueError("Bind an actual sealed Stage5 manifest SHA")
    worker = smoke_worker_source()
    constants = (f"EXPECTED_STAGE5_MANIFEST_SHA256={bundle_manifest_sha256!r}\n"
        f"PUBLIC3_WORKER_SOURCE={worker!r}\nEXPECTED_PUBLIC3_WORKER_SHA256={hashlib.sha256(worker.encode()).hexdigest()!r}\n"
        f"RUN_FULL400_BENCHMARK={bool(full400_benchmark)!r}\n")
    codes = [constants, BOOTSTRAP, INFERENCE]
    return {"cells": [{"cell_type": "markdown", "metadata": {}, "source": [
        "# CASMI26 Stage5 clean GPU inference\n",
        "The exact public placeholder runs 3 real predictions and 397 valid fallbacks. Any nonempty rerun flag or changed test runs every molecule.\n",
        "Large inputs remain readonly mmap assets. Runtime partial-integrity and actual timing are reported honestly.\n"]}] + [
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": code.splitlines(keepends=True)} for code in codes],
        "metadata": {"gpu": True, "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4, "nbformat_minor": 5}


def write_stage5_notebook(path, *, bundle_manifest_sha256, full400_benchmark=False):
    from pathlib import Path
    notebook = stage5_smoke_notebook(bundle_manifest_sha256, full400_benchmark=full400_benchmark)
    Path(path).write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n")
    return notebook
