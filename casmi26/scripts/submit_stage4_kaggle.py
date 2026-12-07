#!/usr/bin/env python3
"""Exact-version Stage4 GPU Notebook/code-submission transactions.

Offline by default. No import authenticates. New Stage4 resources are isolated
from Stage3. A native write is made once, after a durable intent; ambiguous
responses are reconciled read-only. All raw SDK/child output stays private.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import csv
from decimal import Decimal, InvalidOperation
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
from urllib.parse import urljoin, urlsplit
import uuid

_spec = importlib.util.spec_from_file_location('stage4_publisher_dependency', Path(__file__).with_name('publish_stage4_kaggle.py'))
P = importlib.util.module_from_spec(_spec);_spec.loader.exec_module(P)

FORMAT = 'casmi26-stage4-code-submit-v1'
FEATURE_SCHEMA_VERSION = 'casmi26-stage4-continuous-ranker-v2'
PROJECT = Path(__file__).resolve().parents[1]
OWNER = 'zgs6666'
DATASET = OWNER + '/casmi26-stage4-private-gpu-assets'
KERNEL = OWNER + '/casmi26-stage4-np-ranking-gpu'
TITLE = 'CASMI26 Stage4 NP Ranking GPU'
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
REPORT = 'stage4_offline_inference_report.json'
PUBLIC_TEST_SHA = '2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0'
ASSERTIONS = frozenset(('pinned_rdkit_version', 'exact_two_column_schema', 'nonempty_submission',
    'nonempty_string_values', 'unique_molecule_ids', 'exact_query_id_coverage',
    'one_to_twenty_five_nonempty_candidates', 'all_candidates_have_valid_identity',
    'unique_canonical_candidates_per_molecule', 'csv_roundtrip_integrity'))
SOURCE_CHECKS = ('src/inference/stage4_bundle.py', 'src/inference/submission.py',
    'src/chemistry/official_identity.py', 'src/evaluation/metrics.py')
KERNEL_STATUSES = frozenset(('QUEUED','RUNNING','COMPLETE','ERROR','CANCEL_REQUESTED','CANCEL_ACKNOWLEDGED','NEW_SCRIPT'))
TRANSACTION_STATUSES = frozenset(('READY_TO_PUSH','PUSH_STARTED','KERNEL_PUSHED','VERIFIED',
    'SUBMIT_STARTED','CODE_SUBMITTED'))
# Exact host from 100 URLs in an authenticated native output listing. Keep the
# response/host spelling private; this digest is a bounded identity, not a glob.
# Evidence SHA: e87b89ff7c1dbf377bb69ca8afd36ece1731ca35d9b7970d13a423f9bc69064b.
# A valid listing is not a claim that the old Notebook execution was COMPLETE.
OBSERVED_OUTPUT_HOST_SHA256 = frozenset(('7bff458da95bc63c8bf3f46b1a1cf09398b47e292916b56841264cfe7bf1f63b',))


class SubmitError(RuntimeError):
    """Only fixed credential-free categories."""


def require(condition, category):
    if not condition:raise SubmitError(category)


def now():return datetime.now(timezone.utc).isoformat()


def sha(path):
    path = P.regular(path);before = path.stat()
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    after = path.stat()
    require((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns) ==
        (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns), 'input_changed_during_hash')
    return h.hexdigest()


def canonical_kernel(value, url=None):
    value = '' if value is None else value
    require(isinstance(value,str), 'kernel_identity_invalid')
    if value.startswith('/code/'):value = value[len('/code/'):]
    if url:
        p = urlsplit(url)
        require(p.scheme == 'https' and p.hostname in ('www.kaggle.com','kaggle.com')
            and p.username is None and p.password is None and not p.query and not p.fragment, 'kernel_identity_invalid')
        m = re.fullmatch(r'/code/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)',p.path)
        require(m is not None, 'kernel_identity_invalid')
        other = '/'.join(m.groups())
        require(not value or value == other, 'kernel_identity_conflict');value = value or other
    require(re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+',value) is not None
        and all(x not in ('.','..') for x in value.split('/')), 'kernel_identity_invalid')
    return value


def code_sha(notebook):
    value = json.loads(notebook) if isinstance(notebook,str) else notebook
    require(isinstance(value,dict) and isinstance(value.get('cells'),list), 'notebook_required')
    cells = []
    for cell in value['cells']:
        if cell.get('cell_type') != 'code':continue
        source = cell.get('source')
        require(isinstance(source,str) or isinstance(source,list) and all(isinstance(x,str) for x in source), 'notebook_source_invalid')
        cells.append(''.join(source) if isinstance(source,list) else source)
    require(bool(cells), 'notebook_code_missing')
    return hashlib.sha256(json.dumps(cells,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def normalized_status(value, allowed):
    name = getattr(value,'name',value)
    require(isinstance(name,str) and name.upper() in allowed, 'native_status_not_recognized')
    return name.upper()


def public_score(value):
    if value in (None,''):return None
    require(isinstance(value,str) and len(value)<=64
        and re.fullmatch(r'[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?',value), 'native_public_score_invalid')
    try:number=Decimal(value)
    except InvalidOperation:raise SubmitError('native_public_score_invalid') from None
    require(number.is_finite() and 0<=number<=1, 'native_public_score_invalid')
    return value


def output_url(value):
    require(isinstance(value,str), 'signed_output_host_not_permitted')
    parsed=urlsplit(value)
    try:port=parsed.port
    except ValueError:raise SubmitError('signed_output_host_not_permitted') from None
    require(parsed.scheme=='https' and isinstance(parsed.hostname,str) and parsed.username is None
        and parsed.password is None and not parsed.fragment and port in (None,443)
        and (parsed.hostname=='storage.googleapis.com'
            or hashlib.sha256(parsed.hostname.encode()).hexdigest() in OBSERVED_OUTPUT_HOST_SHA256),
        'signed_output_host_not_permitted')
    return value


def inspect_release(manifest_path, notebook_path, inventory, project):
    manifest_path = P.regular(manifest_path,owner_only=True)
    require(manifest_path.stat().st_size < 32*1024*1024, 'manifest_size_limit')
    manifest = json.loads(manifest_path.read_text());digest = sha(manifest_path)
    require(manifest.get('format') == 'casmi26-stage4-loose-offline-v1'
        and type(manifest.get('manifest_version')) is int and manifest['manifest_version'] == 2
        and manifest.get('feature_schema_version') == FEATURE_SCHEMA_VERSION
        and manifest.get('python_target') == '3.13' and manifest.get('model_scope') == '5fold_ensemble'
        and manifest.get('formal_training_and_cv_verified') is True
        and manifest.get('torch_provider') == 'system_cuda' and manifest.get('cuda_required') is True
        and manifest.get('public_commit_shortcut_allowed') is False and manifest.get('fallback_predictions_allowed') is False
        and type(manifest.get('candidate_rows')) is int and manifest['candidate_rows'] > 0
        and isinstance(manifest.get('feature_schema_sha256'),str) and P.SHA.fullmatch(manifest['feature_schema_sha256'])
        and isinstance(manifest.get('source_membership_policy_sha256'),str)
        and P.SHA.fullmatch(manifest['source_membership_policy_sha256']),
        'formal_full_stage4_manifest_required')
    files = manifest.get('files')
    require(isinstance(files,list) and bool(files), 'release_file_inventory_required')
    table = {}
    for row in files:
        path = P.asset_path(row['path'])
        require(path not in table and type(row.get('size_bytes')) is int and row['size_bytes'] >= 0
            and isinstance(row.get('sha256'),str) and P.SHA.fullmatch(row['sha256']), 'release_file_inventory_invalid')
        table[path] = (row['size_bytes'],row['sha256'])
    require('stage4_bundle_manifest.json' not in table, 'manifest_cannot_list_its_own_hash')
    expected = {**table,'stage4_bundle_manifest.json':(manifest_path.stat().st_size,digest)}
    require(inventory['dataset_ref'] == DATASET and inventory['bundle_manifest_sha256'] == digest
        and {r['path']:(r['size_bytes'],r['sha256']) for r in inventory['assets']} == expected,
        'publisher_inventory_release_mismatch')
    for name in SOURCE_CHECKS:
        require(name in table and sha(Path(project)/name) == table[name][1], 'controller_release_source_mismatch')
    require(P.regular(notebook_path).stat().st_size < 8*1024*1024, 'notebook_size_limit')
    notebook = json.loads(Path(notebook_path).read_text())
    expected_notebook = runpy.run_path(str(Path(project)/SOURCE_CHECKS[0]))['stage4_notebook'](digest)
    require(notebook.get('metadata',{}).get('gpu') is True and code_sha(notebook) == code_sha(expected_notebook),
        'exact_bound_full_inference_notebook_required')
    # The SDK joins source lists before serializing; outputs never enter a push.
    notebook = json.loads(json.dumps(notebook))
    for cell in notebook['cells']:
        if cell.get('cell_type') == 'code':
            cell['source'] = ''.join(cell['source']) if isinstance(cell['source'],list) else cell['source']
            cell['outputs'] = [];cell['execution_count'] = None
    return manifest,notebook,{'manifest_sha256':digest,'code_sha256':code_sha(notebook),
        'notebook_file_sha256':sha(notebook_path),'release_inventory_sha256':P.binding(inventory)}


VALIDATOR_PROGRAM = r'''import hashlib,json,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import polars as pl
from rdkit import rdBase
from src.inference.submission import validate_submission
test=Path(sys.argv[2]); csv=Path(sys.argv[3])
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
initial_test,initial_csv=sha(test),sha(csv)
assert sys.version_info[:2]==(3,13) and rdBase.rdkitVersion=='2026.03.3'
ids=pl.read_parquet(test,columns=['molecule_id'])['molecule_id'].unique().to_list()
assert len(ids)==400
result=validate_submission(csv,ids,csv_path=csv)
assert (initial_test,initial_csv)==(sha(test),sha(csv))
result.update(python_version=sys.version.split()[0],rdkit_version=rdBase.rdkitVersion,independent_controller_validation=True,
    actual_test_sha256=initial_test,submission_sha256=initial_csv)
print(json.dumps(result,sort_keys=True))
'''


def independent_csv_validation(csv_path, test_path, *, python, project, private_dir):
    python=Path(python)
    require(python.is_absolute() and '..' not in python.parts, 'absolute_validator_interpreter_required')
    # A venv's Python is deliberately a symlink; validate its real executable
    # but execute the venv spelling so its pinned site-packages stay active.
    P.regular(python.resolve(strict=True))
    environment = {k:v for k,v in os.environ.items() if not k.startswith(('KAGGLE_','AUTODL_'))}
    result = subprocess.run([str(python), '-I','-B','-c',VALIDATOR_PROGRAM,str(project),str(test_path),str(csv_path)],
        env=environment,capture_output=True,text=True,timeout=600)
    P.write_json(Path(private_dir)/'independent_validator_private.json',
        {'at_utc':now(),'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr})
    require(result.returncode == 0, 'independent_python313_rdkit_csv_validation_failed')
    value = json.loads(result.stdout)
    require(value.get('independent_controller_validation') is True and value.get('rdkit_version') == '2026.03.3'
        and str(value.get('python_version','')).startswith('3.13.'), 'independent_validator_runtime_invalid')
    return value


def validate_output(report, csv_path, manifest, binding, independent):
    require(report.get('status') == 'STAGE4_FULL_INFERENCE_COMPLETED' and report.get('model_scope') == '5fold_ensemble'
        and type(report.get('test_molecules')) is int and report['test_molecules'] == 400
        and type(report.get('actual_inference_molecules')) is int and report['actual_inference_molecules'] == 400
        and report.get('all_current_test_molecules_inferred') is True and report.get('fallback_molecules') == 0
        and type(report.get('fallback_molecules')) is int and report.get('public_commit_shortcut_used') is False
        and report.get('actual_cuda_scoring_verified') is True and report.get('production_cv_blacklist_loaded') is False
        and report.get('kaggle_submitted') is False, 'actual_full400_cuda_report_required')
    csv_digest=sha(csv_path)
    require(report.get('actual_test_sha256')==binding['test_sha256'] and report.get('submission_sha256')==csv_digest,
        'worker_current_test_or_csv_sha256_mismatch')
    require(independent.get('independent_controller_validation') is True
        and independent.get('rdkit_version')=='2026.03.3' and str(independent.get('python_version','')).startswith('3.13.')
        and independent.get('actual_test_sha256')==binding['test_sha256'] and independent.get('submission_sha256')==csv_digest,
        'independent_current_test_or_csv_runtime_binding_mismatch')
    env = report.get('execution_environment',{})
    require(all(env.get(k) is True for k in ('fresh_python_process','cuda_available','system_cuda_torch_preserved','native_cuda_probe_passed'))
        and env.get('python_target_executed') == '3.13' and env.get('torch_provider') == 'system_cuda'
        and env.get('cpu_only_torch') is False and env.get('inference_device') == 'cuda', 'real_python313_system_cuda_required')
    names = env.get('gpu_names');probed = env.get('native_cuda_devices_probed')
    require(type(env.get('cuda_device_count')) is int and env['cuda_device_count'] >= 2
        and isinstance(names,list) and len(names) == env['cuda_device_count']
        and all(isinstance(n,str) and re.search(r'(?:^|\W)T4(?:$|\W)',n) for n in names[:2])
        and isinstance(probed,list) and all(type(x) is int for x in probed) and {0,1} <= set(probed), 'actual_two_t4_probes_required')
    modules = env.get('module_origins_verified',{})
    require(isinstance(modules,dict) and {'torch','rdkit','lightgbm','numpy','polars','pyarrow','numba','llvmlite','PIL','scipy'} <= set(modules)
        and all(v is True for v in modules.values()), 'runtime_module_origins_not_verified')
    network = report.get('network_guard',{})
    require(network.get('python_ip_network_blocked') is True
        and network.get('platform_internet_off_independently_required') is True, 'python_network_guard_required')
    proof = report.get('bundle_verification',{})
    require(proof.get('verified') is True and proof.get('format') == manifest['format']
        and proof.get('manifest_sha256') == binding['manifest_sha256'] and proof.get('model_scope') == '5fold_ensemble'
        and proof.get('candidate_rows') == manifest['candidate_rows'] and proof.get('asset_files') == len(manifest['files'])
        and proof.get('verification_asset_bytes_copied') == 0 and proof.get('same_process_verifier_required') is True,
        'executed_release_manifest_mismatch')
    feature_contract = report.get('feature_contract',{})
    require(isinstance(feature_contract,dict)
        and feature_contract.get('schema_version') == FEATURE_SCHEMA_VERSION
        and feature_contract.get('schema_sha256') == manifest['feature_schema_sha256']
        and feature_contract.get('source_membership_policy_sha256') == manifest['source_membership_policy_sha256'],
        'feature_schema_mismatch')
    check = report.get('submission_validation',{})
    for value in (check,independent):
        require(value.get('assertions_count') == 10 and value.get('all_passed') is True and value.get('molecules') == 400
            and set(value.get('assertions',{})) == ASSERTIONS and all(v is True for v in value['assertions'].values()),
            'ten_actual_independent_assertions_required')
    with P.regular(csv_path,owner_only=True).open(newline='') as stream:
        reader=csv.DictReader(stream);require(reader.fieldnames == ['molecule_id','smiles'], 'csv_schema_invalid');rows=list(reader)
    require(len(rows)==400 and len({r['molecule_id'] for r in rows})==400
        and all(set(r)=={'molecule_id','smiles'} and all(isinstance(v,str) and v and v.strip()==v for v in r.values()) for r in rows),
        'csv_unique_400_rows_required')
    counts = [len(r['smiles'].split(';')) for r in rows]
    require(all(1<=n<=25 for n in counts) and check.get('candidates') == sum(counts)
        and independent.get('candidates') == sum(counts), 'csv_report_candidate_count_mismatch')
    elapsed=report.get('elapsed_seconds')
    require(type(elapsed) in (int,float) and math.isfinite(elapsed) and 0<=elapsed<32400, 'actual_official_runtime_exceeded')
    whole=report.get('whole_notebook_elapsed_seconds')
    require(type(whole) in (int,float) and math.isfinite(whole) and elapsed<=whole<32400
        and report.get('whole_notebook_budget_seconds')==32400, 'actual_whole_notebook_runtime_invalid')
    return {'actual_inference_molecules':400,'fallback_molecules':0,'assertions_count':10,
        'independent_csv_assertions_count':10,'worker_elapsed_seconds':elapsed,
        'whole_notebook_elapsed_seconds':whole,'whole_notebook_timing_recorded':whole is not None,
        'worker_25_minute_target_met':elapsed<1500,'whole_notebook_25_minute_target_met':None if whole is None else whole<1500,
        'native_network_isolation_retested_by_controller':False,'platform_gpu_internet_off_verified':True,
        'two_t4_devices_probed':True,'two_t4_probes_do_not_claim_two_predictor_devices':True}


class OfficialBackend(P.OfficialBackend):
    """Actual native SDK RPCs through the frozen no-redirect transport."""
    def _owner(self):require(self.api.get_config_value('username') == OWNER, 'authenticated_owner_not_proven')

    def quota(self):
        self._owner()
        with self._native_client() as client:
            value=client.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
        return {'available_seconds':value.total_time_allowed.total_seconds()-value.time_used.total_seconds()-value.time_reserved.total_seconds()}

    def _kernel(self,ref,version=None):
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
        self._owner();owner,slug=canonical_kernel(ref).split('/')
        req=ApiGetKernelRequest();req.user_name=owner;req.kernel_slug=slug
        if version is not None:req.version_label='v'+str(P.positive_id(version))
        try:
            with self._native_client() as client:value=client.kernels.kernels_api_client.get_kernel(req)
        except Exception as error:
            code=getattr(getattr(error,'response',None),'status_code',None)
            if code==404:return None
            if code==403 and version is None:
                seen=set()
                for page in range(1,101):
                    rows=self.api.kernels_list(mine=True,user=owner,page=page,page_size=100)
                    require(isinstance(rows,list), 'owned_kernel_listing_incomplete')
                    if not rows:
                        require(bool(seen), 'owned_kernel_identity_unproven');return None
                    for row in rows:
                        candidate=canonical_kernel(row.ref)
                        require(candidate.startswith(owner+'/') and candidate not in seen, 'owned_kernel_listing_invalid')
                        seen.add(candidate)
                        if candidate==ref:raise error
                raise SubmitError('owned_kernel_listing_limit')
            raise
        m=value.metadata
        raw=m.to_dict(ignore_defaults=False)
        return {'ref':canonical_kernel(m.ref),'version':P.positive_id(m.current_version_number),'kernel_id':P.positive_id(m.id),
            'is_private':raw.get('isPrivate'),'enable_gpu':raw.get('enableGpu'),'enable_internet':raw.get('enableInternet'),
            'datasets':list(m.dataset_data_sources or []),'competitions':list(m.competition_data_sources or []),
            'kernels':list(m.kernel_data_sources or []),'models':list(m.model_data_sources or []),'code_sha256':code_sha(value.blob.source)}

    def latest_kernel(self,ref):return self._kernel(ref)
    def kernel_info(self,ref,version):return self._kernel(ref,version)

    def push(self,notebook,*,kernel_ref,dataset_ref,dataset_version,timeout):
        from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
        self._owner();require(kernel_ref==KERNEL and dataset_ref==DATASET, 'new_stage4_resources_required')
        req=ApiSaveKernelRequest();req.slug=kernel_ref;req.new_title=TITLE
        req.text=json.dumps(notebook);req.language='python';req.kernel_type='notebook'
        req.is_private=True;req.enable_gpu=True;req.enable_tpu=False;req.enable_internet=False
        req.dataset_data_sources=[dataset_ref+'/'+str(P.positive_id(dataset_version))]
        req.competition_data_sources=[COMPETITION];req.kernel_data_sources=[];req.model_data_sources=[]
        req.machine_shape='NvidiaTeslaT4';req.session_timeout_seconds=timeout
        with self._native_client() as client:response=client.kernels.kernels_api_client.save_kernel(req)
        P.write_json(self.work_dir/'actual_push_response_private.json',response.to_dict(ignore_defaults=False))
        require(not response.error and not response.invalid_dataset_sources and not response.invalid_competition_sources
            and not response.invalid_kernel_sources and not response.invalid_model_sources and not response.invalid_tags,
            'native_kernel_push_rejected')
        return {'ref':canonical_kernel(response.ref,response.url),'version':P.positive_id(response.version_number),
            'kernel_id':P.positive_id(response.kernel_id)}

    def kernel_status(self,ref,version):
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest
        owner,slug=canonical_kernel(ref).split('/');req=ApiGetKernelSessionStatusRequest()
        req.user_name=owner;req.kernel_slug=slug;req.version_label='v'+str(P.positive_id(version))
        with self._native_client() as client:value=client.kernels.kernels_api_client.get_kernel_session_status(req)
        return {'status':normalized_status(value.status,KERNEL_STATUSES),'has_failure_message':bool(value.failure_message)}

    def download_outputs(self,ref,version,destination):
        from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
        owner,slug=canonical_kernel(ref).split('/');version=P.positive_id(version)
        destination=P.private_dir(destination);require(not any(destination.iterdir()), 'fresh_output_staging_required')
        wanted={'submission.csv',REPORT};selected={};token=None;seen=set();pages=[]
        for _ in range(101):
            req=ApiListKernelSessionOutputRequest();req.user_name=owner;req.kernel_slug=slug
            req.version_label='v'+str(version);req.page_size=100;req.page_token=token
            with self._native_client() as client:page=client.kernels.kernels_api_client.list_kernel_session_output(req)
            pages.append(page.to_dict(ignore_defaults=False))
            for row in page.files or []:
                if row.file_name not in wanted:continue
                require(row.file_name not in selected, 'duplicate_expected_kernel_output')
                selected[row.file_name]=row.url
            token=page.next_page_token
            if not token:break
            require(token not in seen, 'kernel_output_listing_stalled');seen.add(token)
        else:raise SubmitError('kernel_output_listing_limit')
        # SDK's convenience kernels_output also writes a .log despite regex.
        # Preserve logs and signed URLs privately, outside the two-leaf staging.
        P.write_json(self.work_dir/'actual_output_listing_private.json',{'at_utc':now(),'pages':pages})
        require(set(selected)==wanted, 'both_exact_version_output_files_required')
        for name,url in selected.items():self._download_output(url,destination/name)
        return {'downloaded_files':2,'files':sorted(wanted)}

    @staticmethod
    def _download_output(url,destination):
        import requests
        output_url(url)
        limit=32*1024*1024;destination=Path(destination)
        require(not destination.exists() and not destination.is_symlink(), 'output_destination_must_be_new')
        with requests.Session() as session:
            session.auth=P._NoForwardedAuth();session.headers.pop('Authorization',None)
            for hop in range(3):
                with session.get(url,stream=True,timeout=(15,120),allow_redirects=False,
                        headers={'Accept-Encoding':'identity'}) as response:
                    if response.status_code in (301,302,303,307,308):
                        location=response.headers.get('Location')
                        require(hop<2 and isinstance(location,str) and location, 'signed_output_redirect_not_permitted')
                        # No automatic redirects. Each anonymous GET hop must
                        # independently stay on one exact evidenced HTTPS host.
                        url=output_url(urljoin(url,location));continue
                    require(response.status_code==200, 'signed_output_download_not_ok')
                    length=response.headers.get('Content-Length');expected=None
                    if length is not None:
                        require(isinstance(length,str) and re.fullmatch(r'[0-9]+',length), 'output_content_length_invalid')
                        expected=int(length);require(expected<=limit, 'output_download_size_limit')
                        # iter_content decodes an unsolicited compressed response;
                        # wire Content-Length cannot certify decoded length.
                        if response.headers.get('Content-Encoding','identity').lower() not in ('','identity'):expected=None
                    total=0
                    with destination.open('xb') as stream:
                        os.chmod(destination,0o600)
                        for block in response.iter_content(chunk_size=1024*1024):
                            if not block:continue
                            total+=len(block);require(total<=limit, 'output_download_size_limit');stream.write(block)
                        stream.flush();os.fsync(stream.fileno())
                    require(expected is None or total==expected, 'output_download_length_mismatch')
                    break
        P.fsync_directory(destination.parent)

    def limits(self):
        from kagglesdk.competitions.types.competition_api_service import ApiGetSubmissionLimitsRequest
        req=ApiGetSubmissionLimitsRequest();req.competition_name=COMPETITION
        with self._native_client() as client:value=client.competitions.competition_api_client.get_submission_limits(req)
        return {'allowed_now':value.num_allowed_now}

    def submit(self,ref,version,message):
        from kagglesdk.competitions.types.competition_api_service import ApiCreateCodeSubmissionRequest
        self._owner();require(ref==KERNEL, 'new_stage4_notebook_required');owner,slug=ref.split('/')
        req=ApiCreateCodeSubmissionRequest();req.competition_name=COMPETITION;req.kernel_owner=owner
        req.kernel_slug=slug;req.kernel_version=P.positive_id(version);req.file_name='submission.csv';req.submission_description=message
        with self._native_client() as client:response=client.competitions.competition_api_client.create_code_submission(req)
        P.write_json(self.work_dir/'actual_submission_response_private.json',response.to_dict(ignore_defaults=False))
        return {'ref':P.positive_id(response.ref)}

    def find_submission(self,message):
        from kagglesdk.competitions.types.competition_api_service import ApiListSubmissionsRequest
        self._owner();matches=[];token=None;seen=set()
        for _ in range(101):
            req=ApiListSubmissionsRequest();req.competition_name=COMPETITION;req.page_size=100;req.page_token=token
            with self._native_client() as client:page=client.competitions.competition_api_client.list_submissions(req)
            for row in page.submissions or []:
                if row.description==message and row.file_name=='submission.csv':matches.append(P.positive_id(row.ref))
            token=page.next_page_token
            if not token:break
            require(token not in seen, 'submission_listing_stalled');seen.add(token)
        else:raise SubmitError('submission_listing_limit')
        require(len(matches)<=1, 'ambiguous_duplicate_submission_markers')
        return matches[0] if matches else None

    def submission_info(self,submission_ref):
        from kagglesdk.competitions.types.competition_api_service import ApiGetSubmissionRequest
        req=ApiGetSubmissionRequest();req.ref=P.positive_id(submission_ref)
        with self._native_client() as client:value=client.competitions.competition_api_client.get_submission(req)
        P.write_json(self.work_dir/'actual_submission_status_private.json',value.to_dict(ignore_defaults=False))
        status=normalized_status(value.status,{'PENDING','COMPLETE','ERROR'});error=bool(value.error_description)
        score=public_score(value.public_score) if status=='COMPLETE' and not error else None
        return {'submission_ref':P.positive_id(value.ref),'status':status,'public_score':score,
            'description':value.description,'file_name':value.file_name,'has_error_description':error}


class Controller:
    def __init__(self,work_dir,*,publisher,manifest_path,notebook_path,backend=None,project=PROJECT,
                 test_path=Path('/workspace/private-autodl/official-public-test/test.parquet'),expected_test_sha256=PUBLIC_TEST_SHA,
                 validator_python=Path('/workspace/stage3-offline-runtime/venv/bin/python'),validator=None,session_timeout_seconds=7200,
                 expected_base_version=None):
        self.work_dir=Path(work_dir);require(self.work_dir.is_absolute(), 'absolute_private_work_required')
        self.publisher=publisher;self.backend=backend;self.project=Path(project)
        self.manifest_path,self.notebook_path=Path(manifest_path),Path(notebook_path)
        self.manifest,self.notebook,self.binding=inspect_release(self.manifest_path,self.notebook_path,publisher.manifest,self.project)
        require(isinstance(expected_test_sha256,str) and P.SHA.fullmatch(expected_test_sha256)
            and sha(test_path)==expected_test_sha256, 'current_public_test_sha256_mismatch')
        require(type(session_timeout_seconds) is int and 60<=session_timeout_seconds<=32400, 'session_timeout_invalid')
        self.test_path=Path(test_path);self.validator_python=Path(validator_python);self.validator=validator
        self.timeout=session_timeout_seconds;self.binding.update(test_sha256=expected_test_sha256,kernel_ref=KERNEL,
            dataset_ref=DATASET,competition=COMPETITION,session_timeout_seconds=self.timeout,
            expected_base_version=None if expected_base_version is None else P.positive_id(expected_base_version))
        self.binding_sha=P.binding(self.binding);self.journal=self.work_dir/'controller.json'

    def plan(self):
        return {'status':'OFFLINE_PLAN','kernel_ref':KERNEL,'dataset_ref':DATASET,'competition':COMPETITION,
            'manifest_sha256':self.binding['manifest_sha256'],'code_sha256':self.binding['code_sha256'],
            'network_executed':False,'actual_inference_molecules_required':400,'fallback_predictions_allowed':False}

    @contextmanager
    def _operation(self):
        require(self.backend is not None, 'explicit_authenticated_backend_required')
        P.private_dir(self.work_dir);lock_path=self.work_dir/'operation.lock'
        require(not lock_path.is_symlink(), 'symlink_operation_lock')
        prior=os.umask(0o077)
        try:
            with lock_path.open('a') as lock:
                os.chmod(lock_path,0o600)
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:raise SubmitError('controller_operation_already_running') from None
                try:
                    with open(os.devnull,'w') as sink,redirect_stdout(sink),redirect_stderr(sink):yield
                except Exception as error:
                    P.write_json(self.work_dir/'last_error_private.json',{'at_utc':now(),'error_class':type(error).__name__,'detail':str(error)})
                    if isinstance(error,SubmitError):raise
                    if isinstance(error,P.PublishError):raise SubmitError('publisher_gate_failed_details_private') from None
                    raise SubmitError('stage4_operation_failed_details_private') from None
        finally:os.umask(prior)

    def _load(self):
        if not self.journal.exists():return {'format':FORMAT,'binding_sha256':self.binding_sha,'created_at_utc':now()}
        state=P.read_json(self.journal)
        require(state.get('format')==FORMAT and state.get('binding_sha256')==self.binding_sha, 'controller_binding_mismatch')
        return state

    def _save(self,state):P.write_json(self.journal,state)

    def _dataset(self,expected_version=None):
        proof=self.publisher.reconcile()
        require(proof.get('status')=='DATASET_READY_INVENTORY_VERIFIED' and proof.get('dataset_ref')==DATASET
            and proof.get('public') is False and proof.get('private') is True
            and proof.get('server_file_sizes_verified') is True and proof.get('local_manifest_asset_sha256_verified') is True,
            'private_ready_exact_dataset_proof_required')
        version=P.positive_id(proof.get('dataset_version'))
        if expected_version is not None:require(version==expected_version, 'dataset_version_changed')
        return version

    def _kernel_matches(self,info,version,dataset_version,kernel_id=None):
        require(info is not None and canonical_kernel(info.get('ref'))==KERNEL and P.positive_id(info.get('version'))==version
            and P.positive_id(info.get('kernel_id'))>0 and (kernel_id is None or info['kernel_id']==kernel_id)
            and info.get('is_private') is True and info.get('enable_gpu') is True and info.get('enable_internet') is False
            and info.get('datasets')==[DATASET+'/'+str(dataset_version)] and info.get('competitions')==[COMPETITION]
            and info.get('kernels')==[] and info.get('models')==[] and info.get('code_sha256')==self.binding['code_sha256'],
            'exact_private_gpu_offline_kernel_version_mismatch')

    def _reconcile_push(self,state):
        push=state.get('push');require(push is not None, 'push_intent_required')
        version=push.get('kernel_version')
        info=self.backend.kernel_info(KERNEL,version) if version is not None else self.backend.latest_kernel(KERNEL)
        if info is None:
            require(version is None, 'known_kernel_version_missing_at_live_read')
            return
        actual=P.positive_id(info.get('version'))
        if actual==push.get('expected_base_version') and push.get('kernel_version') is None:
            require(P.positive_id(info.get('kernel_id'))==push.get('kernel_id'), 'append_base_kernel_identity_changed')
            return  # native save result still ambiguous; do not repeat it
        require(actual==push['expected_version'], 'stage4_kernel_expected_version_mismatch')
        self._kernel_matches(info,actual,push['dataset_version'],push.get('kernel_id'))
        push.update(status='KERNEL_PUSHED',kernel_version=actual,kernel_id=P.positive_id(info['kernel_id']),reconciled_at_utc=now());self._save(state)

    def push(self):
        with self._operation():
            state=self._load()
            if state.get('push'):
                self._reconcile_push(state);return self.public_state(state)
            version=self._dataset();current=self.backend.latest_kernel(KERNEL)
            base=self.binding['expected_base_version'];kernel_id=None
            if base is None:require(current is None, 'new_stage4_kernel_must_be_absent')
            else:
                require(current is not None and canonical_kernel(current.get('ref'))==KERNEL
                    and P.positive_id(current.get('version'))==base and current.get('is_private') is True
                    and current.get('enable_gpu') is True and current.get('enable_internet') is False,
                    'explicit_private_stage4_append_base_changed')
                kernel_id=P.positive_id(current.get('kernel_id'))
            quota=self.backend.quota().get('available_seconds')
            require(type(quota) in (int,float) and math.isfinite(quota) and quota>=self.timeout, 'insufficient_actual_gpu_quota')
            P.write_json(self.work_dir/'bound_notebook_private.json',self.notebook)
            expected_version=1 if base is None else base+1
            state['push']={'status':'PUSH_STARTED','dataset_version':version,'requested_at_utc':now(),
                'expected_version':expected_version,'expected_base_version':base}
            if kernel_id is not None:state['push']['kernel_id']=kernel_id
            self._save(state)
            result=self.backend.push(self.notebook,kernel_ref=KERNEL,dataset_ref=DATASET,dataset_version=version,timeout=self.timeout)
            require(canonical_kernel(result.get('ref'))==KERNEL and P.positive_id(result.get('version'))==expected_version
                and (kernel_id is None or P.positive_id(result.get('kernel_id'))==kernel_id), 'push_response_identity_mismatch')
            state['push'].update(status='KERNEL_PUSHED',kernel_version=expected_version,
                kernel_id=P.positive_id(result.get('kernel_id')),accepted_at_utc=now());self._save(state)
            self._reconcile_push(state);return self.public_state(state)

    def _complete(self,state):
        push=state.get('push',{});version=P.positive_id(push.get('kernel_version'))
        self._dataset(push['dataset_version'])
        self._kernel_matches(self.backend.kernel_info(KERNEL,version),version,push['dataset_version'],P.positive_id(push.get('kernel_id')))
        status=self.backend.kernel_status(KERNEL,version)
        require(status.get('status')=='COMPLETE' and status.get('has_failure_message') is False, 'exact_kernel_not_complete')
        return version

    def _files_unchanged(self,state):
        receipt=state.get('verification');require(receipt is not None, 'true_full400_verification_required')
        version=P.positive_id(receipt.get('kernel_version'))
        require(all(receipt.get(key)==state['push'].get(key) for key in ('kernel_version','kernel_id','dataset_version')),
            'verified_receipt_version_identity_changed')
        destination=self.work_dir/('output-v'+str(version))
        require(sha(destination/'submission.csv')==receipt['csv_sha256'] and sha(destination/REPORT)==receipt['report_sha256']
            and receipt['binding_sha256']==self.binding_sha,
            'verified_outputs_changed')
        return receipt

    def verify(self):
        with self._operation():
            state=self._load();version=self._complete(state)
            if state.get('verification'):
                self._files_unchanged(state);return self.public_state(state)
            staging=P.private_dir(self.work_dir/'download-attempts'/uuid.uuid4().hex)
            downloaded=self.backend.download_outputs(KERNEL,version,staging)
            require(isinstance(downloaded,dict) and downloaded.get('downloaded_files')==2
                and downloaded.get('files')==sorted(('submission.csv',REPORT)), 'both_current_downloads_required')
            require({p.name for p in staging.iterdir()}=={'submission.csv',REPORT}
                and all(not p.is_symlink() and p.is_file() for p in staging.iterdir()), 'only_exact_stage4_output_files_allowed')
            for p in staging.iterdir():
                require(p.stat().st_uid==os.geteuid(), 'unowned_downloaded_output');p.chmod(0o600)
            initial_csv,initial_report=sha(staging/'submission.csv'),sha(staging/REPORT)
            report=P.read_json(staging/REPORT)
            for name in SOURCE_CHECKS:require(sha(self.project/name)==next(r['sha256'] for r in self.manifest['files'] if r['path']==name), 'validation_source_changed')
            require(sha(self.test_path)==self.binding['test_sha256'], 'validation_test_input_changed')
            if self.validator is not None:independent=self.validator(staging/'submission.csv',self.test_path)
            else:independent=independent_csv_validation(staging/'submission.csv',self.test_path,
                python=self.validator_python,project=self.project,private_dir=self.work_dir)
            validation=validate_output(report,staging/'submission.csv',self.manifest,self.binding,independent)
            self._complete(state)
            require(sha(staging/'submission.csv')==initial_csv and sha(staging/REPORT)==initial_report
                and sha(self.test_path)==self.binding['test_sha256'], 'validated_output_snapshot_changed')
            destination=P.private_dir(self.work_dir/('output-v'+str(version)))
            require(not any(p.name not in {'submission.csv',REPORT} or p.is_symlink() or not p.is_file()
                for p in destination.iterdir()), 'canonical_output_directory_has_unknown_files')
            for name in ('submission.csv',REPORT):os.replace(staging/name,destination/name)
            P.fsync_directory(destination)
            require(sha(destination/'submission.csv')==initial_csv and sha(destination/REPORT)==initial_report,
                'committed_output_snapshot_changed')
            state['verification']={'status':'VERIFIED','kernel_version':version,'kernel_id':state['push']['kernel_id'],
                'dataset_version':state['push']['dataset_version'],'binding_sha256':self.binding_sha,
                'verified_at_utc':now(),'csv_sha256':initial_csv,'report_sha256':initial_report,
                'csv_bytes':(destination/'submission.csv').stat().st_size,**validation}
            self._save(state);return self.public_state(state)

    def _reconcile_submission(self,state):
        submission=state.get('submission');require(submission is not None, 'submission_intent_required')
        if submission.get('submission_ref') is None:
            value=self.backend.find_submission(submission['message'])
            if value is None:return
            candidate=P.positive_id(value)
        else:candidate=P.positive_id(submission['submission_ref'])
        info=self.backend.submission_info(candidate)
        require(P.positive_id(info.get('submission_ref'))==candidate and info.get('description')==submission['message']
            and info.get('file_name')=='submission.csv', 'submission_read_identity_mismatch')
        if submission.get('submission_ref') is None:
            submission.update(status='CODE_SUBMITTED',submission_ref=candidate,
                reconciled_by_unique_message_marker=True,reconciled_at_utc=now());self._save(state)
        status=normalized_status(info.get('status'),{'PENDING','COMPLETE','ERROR'})
        score=public_score(info.get('public_score')) if status=='COMPLETE' and info.get('has_error_description') is False else None
        ledger={'stage':'Stage4','competition':COMPETITION,'kernel_ref':KERNEL,'kernel_version':state['push']['kernel_version'],
            'dataset_ref':DATASET,'dataset_version':state['push']['dataset_version'],'kernel_id':state['push']['kernel_id'],
            'submission_ref':submission['submission_ref'],
            'status':status,'public_score':score,'has_error_description':bool(info.get('has_error_description')),
            'score_source':'Kaggle GetSubmission API','checked_at_utc':now(),
            'manifest_sha256':self.binding['manifest_sha256'],'code_sha256':self.binding['code_sha256']}
        state['leaderboard']=ledger;self._save(state);P.write_json(self.work_dir/'leaderboard_readonly.json',ledger)

    def submit(self):
        with self._operation():
            state=self._load()
            if state.get('submission'):
                self._reconcile_submission(state);return self.public_state(state)
            self._complete(state)
            allowed=self.backend.limits().get('allowed_now')
            require(type(allowed) is int and allowed>0, 'actual_daily_submission_limit')
            self._files_unchanged(state)
            receipt_sha=P.binding(state['verification'])
            message='Stage4 full400 verified '+receipt_sha[:12]+' '+uuid.uuid4().hex
            state['submission']={'status':'SUBMIT_STARTED','requested_at_utc':now(),'message':message,'verified_receipt_sha256':receipt_sha}
            self._save(state)
            value=self.backend.submit(KERNEL,state['push']['kernel_version'],message)
            state['submission'].update(status='CODE_SUBMITTED',submission_ref=P.positive_id(value.get('ref')),accepted_at_utc=now())
            self._save(state);self._reconcile_submission(state);return self.public_state(state)

    def status(self):
        with self._operation():
            state=self._load()
            if state.get('push'):
                self._reconcile_push(state)
                if state['push'].get('kernel_version'):
                    value=self.backend.kernel_status(KERNEL,state['push']['kernel_version'])
                    state['kernel_status']=normalized_status(value.get('status'),KERNEL_STATUSES);self._save(state)
            if state.get('submission'):self._reconcile_submission(state)
            return self.public_state(state)

    def ledger(self):
        with self._operation():
            state=self._load();self._reconcile_submission(state);return self.public_state(state)

    def public_state(self,state):
        push=state.get('push') or {};verification=state.get('verification') or {};submission=state.get('submission') or {}
        status=submission.get('status') or verification.get('status') or push.get('status') or 'READY_TO_PUSH'
        require(status in TRANSACTION_STATUSES, 'private_transaction_status_invalid')
        result={'status':status,'kernel_ref':KERNEL,'dataset_ref':DATASET,'competition':COMPETITION,
            'manifest_sha256':self.binding['manifest_sha256'],'code_sha256':self.binding['code_sha256'],
            'private':True,'enable_gpu':True,'enable_internet':False,'fallback_predictions_allowed':False}
        for key in ('kernel_version','kernel_id','dataset_version'):
            if push.get(key) is not None:result[key]=P.positive_id(push[key])
        if state.get('kernel_status'):result['kernel_status']=normalized_status(state['kernel_status'],KERNEL_STATUSES)
        if verification:
            for key in ('actual_inference_molecules','fallback_molecules','assertions_count','independent_csv_assertions_count'):
                expected={'actual_inference_molecules':400,'fallback_molecules':0,'assertions_count':10,'independent_csv_assertions_count':10}[key]
                require(type(verification.get(key)) is int and verification[key]==expected, 'private_verification_projection_invalid');result[key]=expected
            for key in ('worker_elapsed_seconds','whole_notebook_elapsed_seconds'):
                value=verification.get(key);require(value is None or type(value) in (int,float) and math.isfinite(value) and 0<=value<32400, 'private_timing_projection_invalid');result[key]=value
            result['worker_25_minute_target_met']=result['worker_elapsed_seconds']<1500
            result['whole_notebook_25_minute_target_met']=None if result['whole_notebook_elapsed_seconds'] is None else result['whole_notebook_elapsed_seconds']<1500
            result['independent_csv_validation_passed']=True
        if submission.get('submission_ref') is not None:result['submission_ref']=P.positive_id(submission['submission_ref'])
        if state.get('leaderboard'):
            ledger=state['leaderboard'];require(ledger.get('submission_ref')==result.get('submission_ref'), 'private_ledger_projection_invalid')
            result['submission_status']=normalized_status(ledger.get('status'),{'PENDING','COMPLETE','ERROR'})
            result['public_score']=public_score(ledger.get('public_score')) if result['submission_status']=='COMPLETE' and ledger.get('has_error_description') is False else None
        return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('plan','push','status','verify','submit','ledger'))
    parser.add_argument('--execute',action='store_true');parser.add_argument('--work-dir',type=Path,default=Path('/workspace/private-autodl/kaggle-finish-stage4-submit'))
    parser.add_argument('--publisher-work-dir',type=Path,default=P.DEFAULT_WORK)
    for name in ('inventory','manifest','notebook'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--test-path',type=Path,default=Path('/workspace/private-autodl/official-public-test/test.parquet'))
    parser.add_argument('--expected-test-sha256',default=PUBLIC_TEST_SHA)
    parser.add_argument('--validator-python',type=Path,default=Path('/workspace/stage3-offline-runtime/venv/bin/python'))
    parser.add_argument('--session-timeout-seconds',type=int,default=7200)
    parser.add_argument('--expected-base-version',type=int,help='Explicit Stage4 append in a NEW private work-dir; no automatic retry/update')
    args=parser.parse_args(argv)
    try:
        inventory=P.read_json(args.inventory);publisher=P.Publisher(args.publisher_work_dir,inventory)
        control=Controller(args.work_dir,publisher=publisher,manifest_path=args.manifest,notebook_path=args.notebook,
            test_path=args.test_path,expected_test_sha256=args.expected_test_sha256,validator_python=args.validator_python,
            session_timeout_seconds=args.session_timeout_seconds,expected_base_version=args.expected_base_version)
        if not args.execute or args.command=='plan':result=control.plan()
        else:
            backend=P.silent_call(OfficialBackend,args.work_dir);control.backend=backend
            publisher.backend=backend
            result=getattr(control,args.command)()
        print(json.dumps(result,sort_keys=True));return 0
    except Exception as error:
        value={'status':'STAGE4_CONTROL_FAILED','error_class':type(error).__name__}
        if isinstance(error,SubmitError):value['error_category']=str(error)
        print(json.dumps(value,sort_keys=True),file=sys.stderr);return 1


if __name__=='__main__':raise SystemExit(main())
