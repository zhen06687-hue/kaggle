#!/usr/bin/env python3
"""New Stage5-only Notebook/Public3/code-submit controller; offline by default.

Import and CLI plan/prepare never authenticate. Root must explicitly inject an
already authenticated API. Save and CodeCompetitionSubmit each have one durable
intent and at most one write invocation; ambiguous outcomes only reconcile via
reads. No Dataset uploads, AutoDL, browser, Git or power operations live here.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from datetime import datetime, timezone
from decimal import Decimal
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit, urljoin
import uuid

sys.dont_write_bytecode = True
FORMAT = 'casmi26-stage5-code-controller-v3'
OWNER = 'zgs6666'
DATASET = OWNER + '/casmi26-stage5-clean-gpu-assets'
DATASET_VERSION = 2
DATASET_BASE_VERSION = 1
DATASET_SOURCE = DATASET + '/' + str(DATASET_VERSION)
READY_FORMAT = 'casmi26-stage5-private-dataset-ready-receipt-v2'
INVENTORY_FORMAT = 'casmi26-stage5-stream-publisher-v2'
KERNEL = OWNER + '/casmi26-stage5-clean-gpu-ensemble'
TITLE = 'CASMI26 Stage5 Clean GPU Ensemble'
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
COUNT = 4236694
PUBLIC_SHA = '2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0'
PUBLISHER_SHA = 'cd2df7dc41ae185377dc6c8fc707d307f01fcfeb8ccbbc9febf8545f1bfea9d5'
# The Notebook generator is control-plane code. When not packaged in the
# measured formal bundle it must have a separate exact frozen-source binding.
WRITER_PATH = 'src/inference/stage5_smoke_notebook.py'
WRITER_INVENTORY_KEY = 'casmi26/' + WRITER_PATH
WRITER_SHA = 'cae7ffad997751673a7e6478cd9d597d33d164dfde9e5142af366d4db652cf7c'
WRITER_BYTES = 16332
WRITER_INVENTORY_SHA = '99ec141b7f5a88eeca12fb70a5d29e8fc33237fe39e5c29cbcc40f1e1d163935'
WRITER_INVENTORY_MEMBERS = 347
REPORT = 'stage5_offline_inference_report.json'
WANTED = frozenset(('submission.csv', REPORT, 'stage5_public3/submission.csv',
    'stage5_public3/' + REPORT, 'stage5_public3/test_first3.parquet'))
HEX = re.compile(r'[0-9a-f]{64}')
PROTECTED_KERNEL_ID = 150187576
PROTECTED_SUBMISSION = 59483535
KERNEL_STATES = {'QUEUED','RUNNING','COMPLETE','ERROR','CANCEL_REQUESTED','CANCEL_ACKNOWLEDGED','NEW_SCRIPT'}


class ControlError(RuntimeError):
    """Credential-free fixed categories only."""


def need(ok, category):
    if not ok: raise ControlError(category)


def utc(): return datetime.now(timezone.utc).isoformat()


def regular(path):
    path = Path(path)
    need(path.is_file() and not path.is_symlink(), 'regular_local_evidence_required')
    return path


def sha(path):
    path = regular(path); before = path.stat()
    with path.open('rb') as handle: digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    after = path.stat()
    need((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns) ==
         (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns), 'evidence_changed_while_hashing')
    return digest


def read(path):
    path = regular(path)
    need(path.stat().st_size < 32*1024**2, 'small_evidence_size_limit')
    return json.loads(path.read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def private_dir(path):
    path = Path(path)
    need(path.is_absolute() and '..' not in path.parts, 'absolute_private_path_required')
    for parent in [path, *path.parents]: need(not parent.is_symlink(), 'private_symlink_directory_refused')
    path.mkdir(parents=True,exist_ok=True,mode=0o700); os.chmod(path,0o700)
    return path


def write(path, value, *, replace=False):
    path = Path(path); private_dir(path.parent)
    body = (json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if path.exists() and not replace:
        need(regular(path).read_bytes() == body, 'existing_different_intent_preserved'); return
    fd, temp = tempfile.mkstemp(dir=path.parent,prefix='.'+path.name+'.')
    try:
        with os.fdopen(fd,'wb') as handle:
            os.fchmod(handle.fileno(),0o600); handle.write(body); handle.flush(); os.fsync(handle.fileno())
        need(not path.is_symlink(), 'state_symlink_refused')
        if replace: os.replace(temp,path)
        else:
            try: os.link(temp,path)
            except FileExistsError: need(regular(path).read_bytes()==body,'concurrent_intent_preserved')
        fd = os.open(path.parent,os.O_DIRECTORY)
        try: os.fsync(fd)
        finally: os.close(fd)
    finally:
        Path(temp).unlink(missing_ok=True)


def pos(value):
    if isinstance(value,str) and re.fullmatch('[1-9][0-9]*',value): value=int(value)
    need(type(value) is int and value > 0, 'actual_positive_native_id_required'); return value


def rel(value):
    need(isinstance(value,str) and value and '\\' not in value, 'unsafe_relative_asset')
    p=PurePosixPath(value)
    need(not p.is_absolute() and p.as_posix()==value and all(x not in ('.','..') for x in p.parts), 'unsafe_relative_asset')
    return value


def kernel_ref(value, url=None):
    value = value or ''
    need(isinstance(value,str),'invalid_kernel_identity')
    if value.startswith('/code/'): value=value[6:]
    if url:
        p=urlsplit(url)
        need(p.scheme=='https' and p.hostname in ('kaggle.com','www.kaggle.com')
             and p.username is None and p.password is None and not p.query and not p.fragment,'invalid_kernel_url')
        m=re.fullmatch(r'/code/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)',p.path)
        need(m is not None and (not value or value==m.group(1)),'conflicting_kernel_identity')
        value=value or m.group(1)
    need(re.fullmatch(r'zgs6666/casmi26-stage5-[a-z0-9-]+',value) is not None,'new_owned_stage5_kernel_required')
    return value


def code_sha(value):
    notebook=json.loads(value) if isinstance(value,str) else value
    need(isinstance(notebook,dict) and isinstance(notebook.get('cells'),list),'actual_notebook_required')
    code=[]
    for cell in notebook['cells']:
        if cell.get('cell_type')!='code': continue
        source=cell.get('source')
        need(isinstance(source,str) or isinstance(source,list) and all(isinstance(s,str) for s in source),'invalid_notebook_source')
        code.append(''.join(source) if isinstance(source,list) else source)
    need(bool(code),'notebook_code_missing')
    return hashlib.sha256(json.dumps(code,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def normalized(value, allowed):
    name=getattr(value,'name',value)
    need(isinstance(name,str) and name.upper() in allowed,'unrecognized_native_status'); return name.upper()


def load_module(path, name, pin=None):
    path=regular(path)
    need(pin is None or sha(path)==pin,'control_dependency_source_sha_mismatch')
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m; spec.loader.exec_module(m); return m


def notebook_writer_binding(manifest, project, *, writer_inventory_path=None,
                            writer_inventory_sha256=None):
    """Bind a packaged writer or an explicitly unbundled frozen generator.

    An unbundled writer is never inserted into the formal asset map. Its source
    is the exact original sealed R8 inventory, not an inferred code whitelist.
    The generator's output/worker remains bound to the actual formal manifest.
    """
    project=Path(project).resolve()
    path=project/WRITER_PATH
    need(not any(p.is_symlink() for p in (path,*path.parents)), 'writer_physical_source_required')
    file=regular(path)
    rows=[r for r in manifest['files'] if r.get('path')==WRITER_PATH]
    if rows:
        need(len(rows)==1 and rows[0].get('role')=='source', 'packaged_writer_must_be_unique_actual_source_asset')
        row=rows[0]
        need(file.stat().st_size==row['size_bytes'] and sha(file)==row['sha256'],
             'packaged_notebook_writer_actual_source_mismatch')
        return {'scope':'measured_formal_bundle_source_asset','packaged_in_formal_bundle':True,
            'source_file':WRITER_PATH,'sha256':row['sha256'],'size_bytes':row['size_bytes']}
    need(writer_inventory_path is not None and writer_inventory_sha256==WRITER_INVENTORY_SHA,
         'explicit_original_R8_inventory_required_for_control_only_writer')
    inventory=Path(writer_inventory_path).absolute()
    need(not any(p.is_symlink() for p in (inventory,*inventory.parents)), 'writer_inventory_physical_file_required')
    need(sha(inventory)==WRITER_INVENTORY_SHA, 'writer_original_inventory_raw_SHA_mismatch')
    original=read(inventory)
    need(isinstance(original,dict) and len(original)==WRITER_INVENTORY_MEMBERS,
         'writer_original_347_member_inventory_required')
    for name,row in original.items():
        need(isinstance(name,str) and name.startswith('casmi26/') and rel(name)==name
             and isinstance(row,dict) and HEX.fullmatch(str(row.get('sha256','')))
             and type(row.get('bytes')) is int and row['bytes']>=0,
             'writer_inventory_safe_original_member_required')
    need(original.get(WRITER_INVENTORY_KEY)=={'sha256':WRITER_SHA,'bytes':WRITER_BYTES},
         'exact_frozen_R8_writer_entry_required')
    need(file.stat().st_size==WRITER_BYTES and sha(file)==WRITER_SHA,
         'actual_control_only_writer_differs_from_frozen_R8_inventory')
    need(sha(inventory)==WRITER_INVENTORY_SHA, 'writer_inventory_changed_during_binding')
    return {'scope':'control_only_notebook_generator','packaged_in_formal_bundle':False,
        'source_file':WRITER_PATH,'sha256':WRITER_SHA,'size_bytes':WRITER_BYTES,
        'source_inventory_member_key':WRITER_INVENTORY_KEY,
        'original_frozen_source_inventory':{'path':str(inventory),'sha256':WRITER_INVENTORY_SHA,
            'size_bytes':inventory.stat().st_size,'members':WRITER_INVENTORY_MEMBERS},
        'formal_asset_map_modified_or_writer_asset_fabricated':False}


def source_manifest_check(manifest, project, *, writer_inventory_path=None,
                          writer_inventory_sha256=None):
    project=Path(project).resolve(); source=[]
    for row in manifest['files']:
        if row['role']!='source': continue
        relative=rel(row['path']); path=project/relative
        need(path.resolve().is_relative_to(project) and regular(path).stat().st_size==row['size_bytes']
             and sha(path)==row['sha256'],'actual_sealed_scientific_source_required')
        source.append(relative)
    need('src/inference/stage5_runtime.py' in source and 'src/inference/stage5_bundle.py' in source,
         'pinned_stage5_runtime_bundle_source_required')
    notebook_writer_binding(manifest,project,writer_inventory_path=writer_inventory_path,
        writer_inventory_sha256=writer_inventory_sha256)
    return {row['path']:row['sha256'] for row in manifest['files'] if row['role']=='source'}


def inspect_inputs(*, ready_path, ready_sha256, inventory_path, inventory_sha256,
        formal_manifest_path, formal_manifest_sha256, project_root, public_test_path,
        writer_inventory_path=None, writer_inventory_sha256=None):
    for path,pin in ((ready_path,ready_sha256),(inventory_path,inventory_sha256),(formal_manifest_path,formal_manifest_sha256)):
        need(isinstance(pin,str) and HEX.fullmatch(pin) and sha(path)==pin,'actual_input_receipt_sha_required')
    ready,inventory,manifest=read(ready_path),read(inventory_path),read(formal_manifest_path)
    need(manifest.get('format')=='casmi26-stage5-loose-offline-v1' and manifest.get('release_stage')=='formal'
         and manifest.get('formal_release_evidence_verified') is True and manifest.get('model_scope')=='5fold_ensemble'
         and manifest.get('python_target')=='3.13' and manifest.get('rdkit_version')=='2026.03.3'
         and manifest.get('torch_provider')=='system_cuda' and manifest.get('candidate_count')==COUNT
         and manifest.get('full_sha256_per_asset_performed_at_build') is True
         and manifest.get('runtime_full_large_asset_sha256_required') is False,'actual_formal_4236694_stage5_bundle_required')
    need(inventory.get('format')==INVENTORY_FORMAT and inventory.get('dataset_ref')==DATASET
         and inventory.get('public') is False
         and inventory.get('license_name')=='other' and inventory.get('bundle_manifest_sha256')==formal_manifest_sha256,
         'isolated_private_stage5_inventory_required')
    expected={}
    files=manifest.get('files')
    need(isinstance(files,list) and 1<=len(files)<10000,'explicit_formal_manifest_files_required')
    for row in files:
        name=rel(row.get('path'))
        need(name not in expected and name!='stage5_bundle_manifest.json' and isinstance(row.get('role'),str)
             and type(row.get('size_bytes')) is int and row['size_bytes']>=0 and HEX.fullmatch(row.get('sha256','')),
             'unique_formal_asset_metadata_required')
        expected[name]={'path':name,'size_bytes':row['size_bytes'],'sha256':row['sha256']}
    expected['stage5_bundle_manifest.json']={'path':'stage5_bundle_manifest.json',
        'size_bytes':Path(formal_manifest_path).stat().st_size,'sha256':formal_manifest_sha256}
    assets=inventory.get('assets')
    need(isinstance(assets,list) and len(assets)==len(expected)
         and {rel(r['path']):r for r in assets}==expected,'exact_dataset_manifest_leaf_paths_sizes_hashes_required')
    need(ready.get('format')==READY_FORMAT
         and ready.get('status')=='DATASET_READY_INVENTORY_VERIFIED' and ready.get('dataset_ref')==DATASET
         and ready.get('dataset_version')==DATASET_VERSION and ready.get('private') is True
         and type(ready.get('expected_base_version')) is int and ready['expected_base_version']==DATASET_BASE_VERSION
         and ready.get('old_token_reuse_acceptance_proven_by_actual_version2_READY') is True
         and ready.get('delete_old_versions') is False
         and ready.get('original_v1_failure_and_journal_preserved') is True
         and ready.get('files')==len(assets) and ready.get('total_bytes')==sum(r['size_bytes'] for r in assets)
         and ready.get('bundle_manifest_sha256')==formal_manifest_sha256
         and ready.get('inventory_raw_sha256')==inventory_sha256 and ready.get('inventory_binding_sha256')==digest(inventory)
         and ready.get('server_file_sizes_verified') is True and ready.get('server_sha256_verified') is False
         and ready.get('local_manifest_asset_sha256_verified') is True
         and ready.get('source_local_full_sha256_verified_for_all_leaves') is True
         and ready.get('independent_gcs_size_md5_verified_for_all_leaves') is True
         and ready.get('fresh_dataset_metadata_reconciliation_performed') is True,'actual_ready_v2_paths_sizes_gcs_and_formal_sha_required')
    need(sha(public_test_path)==PUBLIC_SHA,'exact_official_public_placeholder_required')
    sources=source_manifest_check(manifest,project_root,writer_inventory_path=writer_inventory_path,
        writer_inventory_sha256=writer_inventory_sha256)
    return ready,inventory,manifest,sources


def _generate(project, target, manifest_sha):
    program="""import runpy,sys\nfrom pathlib import Path\nsys.path.insert(0,sys.argv[1]);sys.dont_write_bytecode=True\napi=runpy.run_path(str(Path(sys.argv[1])/'src/inference/stage5_smoke_notebook.py'))\napi['write_stage5_notebook'](Path(sys.argv[2]),bundle_manifest_sha256=sys.argv[3],full400_benchmark=False)\n"""
    p=subprocess.run([sys.executable,'-I','-B','-c',program,str(Path(project).resolve()),str(target),manifest_sha],
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=180)
    need(p.returncode==0,'pinned_notebook_generator_failed')
    os.chmod(target,0o600)
    return read(target)


def prepare(*, work, ready_path, ready_sha256, inventory_path, inventory_sha256,
        formal_manifest_path, formal_manifest_sha256, project_root, public_test_path, validator_python,
        validator_source=None, session_timeout_seconds=32400, writer_inventory_path=None, writer_inventory_sha256=None):
    work=Path(work).absolute()
    need(any('stage5' in p for p in work.parts) and not any('stage4' in p for p in work.parts),'new_isolated_stage5_work_required')
    need(type(session_timeout_seconds) is int and 0<session_timeout_seconds<=32400,'actual_nine_hour_deadline_required')
    ready,inventory,manifest,sources=inspect_inputs(ready_path=ready_path,ready_sha256=ready_sha256,
        inventory_path=inventory_path,inventory_sha256=inventory_sha256,formal_manifest_path=formal_manifest_path,
        formal_manifest_sha256=formal_manifest_sha256,project_root=project_root,public_test_path=public_test_path,
        writer_inventory_path=writer_inventory_path,writer_inventory_sha256=writer_inventory_sha256)
    need(not work.resolve().is_relative_to(Path(project_root).resolve()),'controller_cannot_modify_frozen_project')
    private_dir(work)
    validator_source=Path(validator_source or Path(__file__).with_name('stage5_kaggle_public3_validate.py')).resolve()
    regular(validator_source); need(Path(validator_python).is_file(),'explicit_python313_validator_required')
    prebinding={'format':FORMAT,'controller_source_sha256':sha(__file__),'dataset_ref':DATASET,'dataset_version':DATASET_VERSION,
        'requested_kernel_ref':KERNEL,'competition':COMPETITION,'candidate_count':COUNT,
        'ready_path':str(Path(ready_path).resolve()),'ready_sha256':ready_sha256,
        'inventory_path':str(Path(inventory_path).resolve()),'inventory_sha256':inventory_sha256,
        'formal_manifest_path':str(Path(formal_manifest_path).resolve()),'formal_manifest_sha256':formal_manifest_sha256,
        'project_root':str(Path(project_root).resolve()),'public_test_path':str(Path(public_test_path).resolve()),
        'public_test_sha256':PUBLIC_SHA,'validator_python':str(Path(validator_python).absolute()),
        'validator_source':str(validator_source),'validator_source_sha256':sha(validator_source),
        'session_timeout_seconds':session_timeout_seconds,'source_files':sources,
        'writer_inventory_path':str(Path(writer_inventory_path).absolute()) if writer_inventory_path is not None else None,
        'writer_inventory_sha256':writer_inventory_sha256,
        'notebook_writer_binding':notebook_writer_binding(manifest,project_root,
            writer_inventory_path=writer_inventory_path,writer_inventory_sha256=writer_inventory_sha256)}
    existing=work/'prepared.json'
    if existing.exists():
        state=read(existing)
        need(state['inputs']==prebinding,'existing_prepared_inputs_changed_choose_new_work')
        need(sha(work/'stage5-bound.ipynb')==state['notebook_sha256'] and
             sha(work/'kernel-metadata.json')==state['metadata_sha256'],'prepared_notebook_or_metadata_changed')
        return state
    need(not any((work/name).exists() for name in ('controller.json','save-intent','submit-intent')),
         'fresh_dataset_v2_controller_work_without_prior_intents_required')
    notebook=_generate(project_root,work/'stage5-bound.ipynb',formal_manifest_sha256)
    need(notebook.get('metadata',{}).get('gpu') is True,'generated_notebook_gpu_flag_required')
    metadata={'id':KERNEL,'title':TITLE,'code_file':'stage5-bound.ipynb','language':'python','kernel_type':'notebook',
        'is_private':True,'enable_gpu':True,'enable_tpu':False,'enable_internet':False,
        'dataset_sources':[DATASET_SOURCE],'competition_sources':[COMPETITION],'kernel_sources':[],'model_sources':[]}
    write(work/'kernel-metadata.json',metadata)
    result={'status':'STAGE5_NOTEBOOK_PREPARED_AFTER_ACTUAL_DATASET_READY','inputs':prebinding,
        'notebook_sha256':sha(work/'stage5-bound.ipynb'),'code_sha256':code_sha(notebook),
        'metadata_sha256':sha(work/'kernel-metadata.json'),'network_or_api_action_performed':False,
        'hidden_all_molecules_full_pipeline_required':True,'public_actual':3,'public_fallback':397,
        'projection_is_not_a_submit_success_gate':True}
    write(existing,result); return result


class Controller:
    def __init__(self,work,*,backend=None):
        need(any('stage5' in p for p in Path(work).parts) and not any('stage4' in p for p in Path(work).parts),
             'new_isolated_stage5_work_required')
        self.work=private_dir(Path(work).absolute()); self.prepared=read(self.work/'prepared.json')
        need(self.prepared.get('status')=='STAGE5_NOTEBOOK_PREPARED_AFTER_ACTUAL_DATASET_READY','actual_prepared_inputs_required')
        self.inputs=self.prepared['inputs']; self.backend=backend
        self.binding_sha=digest(self.prepared); self.journal=self.work/'controller.json'
        self._unchanged()

    def _unchanged(self):
        need(self.inputs.get('format')==FORMAT and self.inputs.get('dataset_ref')==DATASET
             and self.inputs.get('dataset_version')==DATASET_VERSION,
             'prepared_Dataset_v2_controller_binding_required')
        need(sha(__file__)==self.inputs['controller_source_sha256'],'controller_source_changed_choose_new_work')
        need(sha(self.inputs['validator_source'])==self.inputs['validator_source_sha256'],'validator_source_changed')
        need(sha(self.work/'stage5-bound.ipynb')==self.prepared['notebook_sha256'] and
             code_sha(read(self.work/'stage5-bound.ipynb'))==self.prepared['code_sha256'] and
             sha(self.work/'kernel-metadata.json')==self.prepared['metadata_sha256'],'notebook_or_gpu_metadata_changed')
        _,_,manifest,_=inspect_inputs(**{k:self.inputs[k] for k in ('ready_path','ready_sha256','inventory_path','inventory_sha256',
            'formal_manifest_path','formal_manifest_sha256','project_root','public_test_path',
            'writer_inventory_path','writer_inventory_sha256')})
        need(notebook_writer_binding(manifest,self.inputs['project_root'],
            writer_inventory_path=self.inputs['writer_inventory_path'],
            writer_inventory_sha256=self.inputs['writer_inventory_sha256'])==self.inputs['notebook_writer_binding'],
            'prepared_control_only_or_packaged_writer_binding_changed')

    @contextmanager
    def _lock(self):
        lock=self.work/'operation.lock'; need(not lock.is_symlink(),'controller_lock_symlink_refused')
        fd=os.open(lock,os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600)
        try:
            try: fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError: raise ControlError('controller_operation_already_running') from None
            yield
        finally: os.close(fd)

    def _state(self):
        if not self.journal.exists(): return {'format':FORMAT,'binding_sha256':self.binding_sha}
        state=read(self.journal)
        need(state.get('format')==FORMAT and state.get('binding_sha256')==self.binding_sha,'new_stage5_journal_binding_required')
        return state

    def _save(self,state): write(self.journal,state,replace=True)

    def _api(self): need(self.backend is not None,'explicit_root_authenticated_backend_required')

    def _readiness(self):
        self._api(); info=self.backend.dataset_info(DATASET)
        inventory=read(self.inputs['inventory_path'])
        need(info is not None and info.get('ref')==DATASET and info.get('version')==DATASET_VERSION and
             info.get('is_private') is True and info.get('status')=='READY','fresh_private_dataset_v2_ready_required')
        rows=info.get('files'); need(isinstance(rows,list),'fresh_dataset_full_tree_required')
        actual={}
        for row in rows:
            name=rel(row['name']); size=row['bytes']
            if isinstance(size,str) and re.fullmatch('[0-9]+',size): size=int(size)
            need(name not in actual and type(size) is int and size>=0,'fresh_dataset_duplicate_or_invalid_leaf')
            actual[name]=size
        expected={r['path']:r['size_bytes'] for r in inventory['assets']}
        need(actual==expected,'fresh_dataset_exact_all_paths_and_sizes_required')
        receipt={'status':'STAGE5_CONTROLLER_FRESH_DATASET_READY_VERIFIED','checked_at_utc':utc(),
            'dataset_ref':DATASET,'dataset_version':DATASET_VERSION,'private':True,'files':len(actual),
            'total_bytes':sum(actual.values()),'path_size_inventory_sha256':digest(actual),
            'formal_manifest_sha256':self.inputs['formal_manifest_sha256'],
            'original_safe_ready_receipt_sha256':self.inputs['ready_sha256'],
            'original_inventory_sha256':self.inputs['inventory_sha256'],'server_sha256_verified':False,
            'server_dataset_get_version_suffix_exposed':False}
        write(self.work/'reads'/('ready-'+uuid.uuid4().hex+'.json'),receipt)
        return receipt

    def _request(self):
        return {'slug':KERNEL,'new_title':TITLE,'language':'python','kernel_type':'notebook',
            'is_private':True,'enable_gpu':True,'enable_tpu':False,'enable_internet':False,
            'dataset_data_sources':[DATASET_SOURCE],'competition_data_sources':[COMPETITION],
            'kernel_data_sources':[],'model_data_sources':[],'machine_shape':'NvidiaTeslaT4',
            'session_timeout_seconds':self.inputs['session_timeout_seconds'],'kernel_execution_type':'SAVE_AND_RUN_ALL'}

    def _accepted(self,state):
        path=self.work/'save-intent'/'actual_response_private.json'
        if not path.exists(): return None
        raw=read(path)
        need(not raw.get('error') and all(raw.get(k)==[] for k in ('invalidDatasetSources','invalidCompetitionSources',
            'invalidKernelSources','invalidModelSources','invalidTags')),'native_save_rejected_no_retry')
        accepted={'ref':kernel_ref(raw.get('ref'),raw.get('url')),'version':pos(raw.get('versionNumber')),
            'kernel_id':pos(raw.get('kernelId'))}
        need(accepted['version']==1 and accepted['kernel_id']!=PROTECTED_KERNEL_ID,'new_stage5_kernel_version1_required')
        state['push'].update(status='SAVE_ACCEPTED_NEEDS_READBACK',accepted=accepted,
            actual_response_sha256=sha(path)); self._save(state)
        return accepted

    def _save_wire(self,state):
        path=self.work/'save-intent'/'actual_native_request_private.json'
        wire=read(path); request=wire.get('request',{})
        mapping={'slug':'slug','new_title':'newTitle','language':'language','kernel_type':'kernelType',
            'is_private':'isPrivate','enable_gpu':'enableGpu','enable_tpu':'enableTpu','enable_internet':'enableInternet',
            'dataset_data_sources':'datasetDataSources','competition_data_sources':'competitionDataSources',
            'kernel_data_sources':'kernelDataSources','model_data_sources':'modelDataSources',
            'machine_shape':'machineShape','session_timeout_seconds':'sessionTimeoutSeconds',
            'kernel_execution_type':'kernelExecutionType'}
        need(all(request.get(native)==self._request()[key] for key,native in mapping.items())
             and wire.get('kernel_execution_type_numeric')==1 and wire.get('native_call_retried') is False
             and wire.get('code_sha256')==self.prepared['code_sha256']
             and code_sha(request.get('text'))==self.prepared['code_sha256'],
             'actual_native_save_request_source_and_version_pin_required')
        previous=state['push'].get('actual_native_request_sha256')
        actual=sha(path)
        need(previous is None or previous==actual,'actual_native_save_wire_changed')
        state['push']['actual_native_request_sha256']=actual
        return wire

    def _kernel_matches(self,info, *, expected_id=None):
        need(info is not None,'accepted_kernel_not_visible_readonly_reconcile')
        ref=kernel_ref(info.get('ref')); identity=pos(info.get('kernel_id'))
        need(identity!=PROTECTED_KERNEL_ID and (expected_id is None or identity==expected_id)
             and pos(info.get('version'))==1 and info.get('is_private') is True and info.get('enable_gpu') is True
             and info.get('enable_internet') is False and info.get('competitions')==[COMPETITION]
             and info.get('kernels')==[] and info.get('models')==[]
             and info.get('code_sha256')==self.prepared['code_sha256'],'exact_new_private_cuda_offline_source_version_required')
        datasets=info.get('datasets')
        need(datasets in ([DATASET_SOURCE],[DATASET]),'actual_dataset_attachment_mismatch')
        # A GET base reference is a provider projection, not evidence of a pin.
        # Wire Save request and live Dataset v2 exact inventory are separately retained.
        request=read(self.work/'save-intent'/'request.json')
        need(request==self._request() and request['dataset_data_sources']==[DATASET_SOURCE],
             'durable_actual_requested_dataset_version_required')
        return {'ref':ref,'kernel_id':identity,'kernel_version':1,'dataset_version':DATASET_VERSION,
            'get_dataset_sources_retained':datasets,'get_exposes_dataset_version_pin':datasets==[DATASET_SOURCE],
            'get_version_pin_claimed':False if datasets==[DATASET] else True,
            'version_pin_basis':'durable native Save request + fresh exact READY v2 + runtime manifest proof required'}

    def _reconcile_save(self,state):
        self._save_wire(state)
        accepted=state['push'].get('accepted') or self._accepted(state)
        if state['push'].get('actual_response_sha256'):
            need(sha(self.work/'save-intent'/'actual_response_private.json')==state['push']['actual_response_sha256'],
                 'actual_native_save_response_changed')
        if accepted:
            info=self.backend.kernel_info(accepted['ref'],accepted['version'])
            if info is None:
                info=self.backend.find_kernel(self.prepared['code_sha256'],expected_id=accepted['kernel_id'])
        else:
            info=self.backend.find_kernel(self.prepared['code_sha256'])
        if info is None:
            state['push']['status']='SAVE_AMBIGUOUS_READONLY_RECONCILE'; self._save(state); return
        facts=self._kernel_matches(info,expected_id=accepted['kernel_id'] if accepted else None)
        self._readiness()
        state['push'].update(status='KERNEL_SAVED',**facts,readback_at_utc=utc())
        self._save(state)

    def _poll(self,state):
        push=state.get('push')
        need(push is not None,'save_intent_required_before_status')
        if push.get('status')!='KERNEL_SAVED': self._reconcile_save(state)
        if state['push'].get('status')!='KERNEL_SAVED': return
        push=state['push']
        info=self.backend.kernel_info(push['ref'],push['kernel_version'])
        self._kernel_matches(info,expected_id=push['kernel_id'])
        status=self.backend.kernel_status(push['ref'],push['kernel_version'])
        need(status.get('status') in KERNEL_STATES,'actual_kernel_state_required')
        state['kernel_status']={**status,'checked_at_utc':utc()}; self._save(state)

    def operate(self,action):
        need(action in ('status','readiness','save-once','poll','verify-complete','submit-once','reconcile-submission'),'known_stage5_action_required')
        with self._lock():
            self._unchanged(); state=self._state()
            if action=='status': return self.public(state)
            self._api()
            # SDK/HTTP errors may contain signed links; retain them privately.
            output=self.work/'private-output'; private_dir(output)
            with (output/('operation-'+uuid.uuid4().hex+'.log')).open('w',encoding='utf8') as sink, redirect_stdout(sink),redirect_stderr(sink):
                try:
                    if action=='readiness':
                        state['last_readiness']=self._readiness(); self._save(state)
                    elif action=='save-once':
                        if state.get('push'): self._reconcile_save(state)
                        else:
                            self._readiness()
                            need(self.backend.latest_kernel(KERNEL) is None,'new_stage5_kernel_must_be_absent_no_append')
                            need(self.backend.find_kernel(self.prepared['code_sha256']) is None,
                                 'same_new_source_already_owned_reconcile_without_save')
                            intent=private_dir(self.work/'save-intent')
                            write(intent/'request.json',self._request())
                            write(intent/'notebook-binding.json',{'notebook_sha256':self.prepared['notebook_sha256'],
                                'code_sha256':self.prepared['code_sha256'],'binding_sha256':self.binding_sha})
                            state['push']={'status':'SAVE_STARTED','at_utc':utc(),'write_invocations':1,
                                'expected_new_version':1,'requested_ref':KERNEL,'request_sha256':sha(intent/'request.json')}
                            self._save(state)  # fsync before the only native mutation
                            self.backend.save_once(read(self.work/'stage5-bound.ipynb'),self._request(),intent)
                            self._accepted(state)  # persist accepted before any lossy GET comparison
                            self._reconcile_save(state)
                    elif action=='poll': self._poll(state)
                    elif action=='verify-complete': self._verify(state)
                    elif action=='submit-once': self._submit(state)
                    else: self._reconcile_submission(state)
                except Exception as error:
                    write(output/('error-'+uuid.uuid4().hex+'.json'),{'at_utc':utc(),'action':action,
                        'type':type(error).__name__,'private_detail':str(error)})
                    if isinstance(error,ControlError): raise
                    raise ControlError('operation_failed_details_private_readonly_reconcile_before_any_retry') from None
            return self.public(state)

    def _verified_unchanged(self,state):
        verification=state.get('verification'); need(verification is not None,'actual_complete_output_verification_required')
        path=self.work/'verified-output'
        need(sha(path/'validation_receipt.json')==verification['validation_receipt_sha256'],'verified_receipt_changed')
        for name,pin in verification['artifact_sha256'].items(): need(sha(path/name)==pin,'verified_output_changed')
        self._poll(state)
        need(state.get('kernel_status',{}).get('status')=='COMPLETE' and not state['kernel_status'].get('has_failure_message'),
             'exact_kernel_version_must_still_be_complete')
        self._readiness()
        return verification

    def _verify(self,state):
        if state.get('verification'): self._verified_unchanged(state); return
        self._poll(state)
        need(state.get('kernel_status',{}).get('status')=='COMPLETE' and not state['kernel_status'].get('has_failure_message'),
             'real_complete_required_before_output_download')
        self._readiness(); push=state['push']; target=self.work/'verified-output'
        output_binding={'controller_binding_sha256':self.binding_sha,'kernel_id':push['kernel_id'],
            'kernel_version':push['kernel_version'],'kernel_ref':push['ref'],
            'formal_manifest_sha256':self.inputs['formal_manifest_sha256']}
        if target.exists():
            # Recovery after rename succeeded but journal fsync did not. No
            # second Save/Submit, no trust in an unbound directory or old CSV.
            stage=target
            need(read(stage/'verification-binding.json')==output_binding,'existing_output_transaction_binding_mismatch')
        else:
            stage=private_dir(self.work/('download-'+uuid.uuid4().hex))
            downloaded=self.backend.download_outputs(push['ref'],push['kernel_version'],stage)
            need(set(downloaded.get('required_files',[]))==WANTED,'five_exact_version_stage5_outputs_required')
            write(stage/'verification-binding.json',output_binding)
        validator=load_module(self.inputs['validator_source'],'_stage5_public3_validator',self.inputs['validator_source_sha256'])
        receipt=validator.validate_public3_outputs(stage,formal_manifest_path=self.inputs['formal_manifest_path'],
            formal_manifest_sha256=self.inputs['formal_manifest_sha256'],public_test_path=self.inputs['public_test_path'],
            project_root=self.inputs['project_root'],validator_python=self.inputs['validator_python'])
        need(receipt.get('validated') is True and receipt.get('actual_inference_molecules')==3
             and receipt.get('fallback_molecules')==397,'real_three_predictions_plus397_format_gate_required')
        write(stage/'validation_receipt.json',receipt)
        bound_names=set(WANTED)|{'verification-binding.json'}
        for log in receipt.get('downloaded_logs',[]):
            name=rel(log['path']); need(name.endswith('.log') and sha(stage/name)==log['sha256'],'actual_validated_log_hash_required')
            bound_names.add(name)
        before={name:sha(stage/name) for name in sorted(bound_names)}
        self._poll(state)
        need(state['kernel_status']['status']=='COMPLETE' and not state['kernel_status'].get('has_failure_message'),
             'kernel_complete_changed_during_verification')
        for name,pin in before.items(): need(sha(stage/name)==pin,'downloaded_outputs_changed_during_validation')
        if stage!=target:
            need(not target.exists(),'concurrent_verified_output_requires_readonly_reconcile')
            os.rename(stage,target)
            directory_fd=os.open(self.work,os.O_DIRECTORY)
            try: os.fsync(directory_fd)
            finally: os.close(directory_fd)
        state['verification']={'status':'PUBLIC3_OUTPUT_VERIFIED','actual_inference_molecules':3,'fallback_molecules':397,
            'all_public_rows':400,'assertions_count':10,'artifact_sha256':before,
            'validation_receipt_sha256':sha(target/'validation_receipt.json'),'actual_hidden400_execution_claimed':False,
            'kernel_id':push['kernel_id'],'kernel_version':push['kernel_version'],'verified_at_utc':utc(),
            'whole_notebook_elapsed_seconds':receipt.get('whole_notebook_elapsed_seconds'),
            'projected_400_seconds':receipt.get('projected_400_seconds')}
        self._save(state)

    def _reconcile_submission(self,state):
        sub=state.get('submission'); need(sub is not None,'code_submit_intent_required')
        request=read(self.work/'submit-intent'/'request.json')
        need(sha(self.work/'submit-intent'/'request.json')==sub['request_sha256']
             and request.get('kernel_version')==sub['kernel_version']
             and request.get('submission_description')==sub['message']
             and request.get('kernel_owner')==OWNER and request.get('competition_name')==COMPETITION
             and request.get('kernel_slug')==state['push']['ref'].split('/')[1]
             and request.get('file_name')=='submission.csv','durable_exact_code_submission_request_required')
        wire_path=self.work/'submit-intent'/'actual_native_request_private.json'
        if not wire_path.exists():
            sub['status']='SUBMIT_AMBIGUOUS_READONLY_RECONCILE'; self._save(state)
            return
        if wire_path.exists():
            native=read(wire_path)
            mapping={'competition_name':'competitionName','kernel_owner':'kernelOwner','kernel_slug':'kernelSlug',
                'kernel_version':'kernelVersion','file_name':'fileName','submission_description':'submissionDescription'}
            need(all(native.get(key)==request[field] for field,key in mapping.items()),'actual_code_submission_wire_mismatch')
            pin=sha(wire_path)
            need(sub.get('actual_native_request_sha256') in (None,pin),'actual_code_submission_wire_changed')
            sub['actual_native_request_sha256']=pin
        response=self.work/'submit-intent'/'actual_response_private.json'
        if sub.get('actual_response_sha256'):
            need(sha(response)==sub['actual_response_sha256'],'actual_code_submission_response_changed')
        if not sub.get('submission_ref') and response.exists():
            raw=read(response); sub['submission_ref']=pos(raw.get('ref')); sub['status']='CODE_SUBMITTED'
            sub['actual_response_sha256']=sha(response); self._save(state)
        if not sub.get('submission_ref'):
            found=self.backend.find_submission(sub['message'])
            if found:
                sub['submission_ref']=pos(found); sub['status']='CODE_SUBMITTED'; self._save(state)
            else:
                sub['status']='SUBMIT_AMBIGUOUS_READONLY_RECONCILE'; self._save(state); return
        need(sub['submission_ref']!=PROTECTED_SUBMISSION,'old_stage4_submission_must_not_be_reused')
        info=self.backend.submission_info(sub['submission_ref'])
        need(pos(info.get('submission_ref'))==sub['submission_ref'] and info.get('description')==sub['message']
             and info.get('file_name')=='submission.csv' and info.get('status') in ('PENDING','COMPLETE','ERROR'),
             'exact_new_code_submission_response_required')
        if info.get('status')=='COMPLETE' and not info.get('has_error_description'):
            value=info.get('public_score')
            if value not in (None,''):
                need(isinstance(value,str) and len(value)<64,'public_score_string_required')
                score=Decimal(value); need(score.is_finite() and 0<=score<=1,'finite_official_public_score_required')
        else: need(info.get('public_score') is None,'score_not_claimed_before_real_complete')
        state['leaderboard']={**info,'checked_at_utc':utc(),'score_source':'Kaggle GetSubmission actual API',
            'kernel_version_binding_source':'durable ApiCreateCodeSubmissionRequest; GetSubmission exposes no kernel fields'}
        self._save(state)

    def _submit(self,state):
        if state.get('submission'): self._reconcile_submission(state); return
        self._verified_unchanged(state)
        limits=self.backend.limits(); need(type(limits.get('allowed_now')) is int and limits['allowed_now']>0,'actual_daily_code_submit_slot_required')
        marker='Stage5 Public3/full-hidden '+self.binding_sha[:12]+' '+uuid.uuid4().hex
        push=state['push']; request={'competition_name':COMPETITION,'kernel_owner':OWNER,
            'kernel_slug':kernel_ref(push['ref']).split('/')[1],'kernel_version':push['kernel_version'],
            'file_name':'submission.csv','submission_description':marker}
        intent=private_dir(self.work/'submit-intent'); write(intent/'request.json',request)
        state['submission']={'status':'SUBMIT_STARTED','at_utc':utc(),'message':marker,'write_invocations':1,
            'request_sha256':sha(intent/'request.json'),'kernel_id':push['kernel_id'],'kernel_version':push['kernel_version'],
            'verified_receipt_sha256':state['verification']['validation_receipt_sha256'],
            'submission_type':'CodeCompetitionSubmit','ordinary_csv_upload_performed':False}
        self._save(state)
        self.backend.code_submit_once(request,intent)
        self._reconcile_submission(state)

    def public(self,state):
        push=state.get('push') or {}; verification=state.get('verification') or {}; sub=state.get('submission') or {}
        result={'status':sub.get('status') or verification.get('status') or push.get('status') or 'READY_TO_SAVE',
            'dataset_ref':DATASET,'dataset_version':DATASET_VERSION,
            'dataset_base_version':DATASET_BASE_VERSION,'requested_kernel_ref':KERNEL,'competition':COMPETITION,
            'formal_manifest_sha256':self.inputs['formal_manifest_sha256'],'code_sha256':self.prepared['code_sha256'],
            'candidate_count':COUNT,'private':True,'enable_gpu':True,'enable_internet':False,
            'hidden_full_pipeline_required':True,'hidden400_execution_claimed':False,'ordinary_csv_upload_performed':False}
        writer=self.inputs['notebook_writer_binding']
        result['notebook_writer']={k:writer[k] for k in ('scope','packaged_in_formal_bundle','source_file','sha256','size_bytes')}
        result['controller_source_sha256']=self.inputs['controller_source_sha256']
        if not writer['packaged_in_formal_bundle']:
            result['notebook_writer']['original_frozen_source_inventory_sha256']=writer['original_frozen_source_inventory']['sha256']
        for key in ('ref','kernel_id','kernel_version'):
            if key in push: result['kernel_ref' if key=='ref' else key]=push[key]
        if state.get('kernel_status'): result['kernel_status']=state['kernel_status']['status']
        if verification:
            result.update({k:verification[k] for k in ('actual_inference_molecules','fallback_molecules','assertions_count',
                'whole_notebook_elapsed_seconds','projected_400_seconds')})
        if sub.get('submission_ref'): result['submission_ref']=sub['submission_ref']
        if state.get('leaderboard'):
            result.update(submission_status=state['leaderboard']['status'],public_score=state['leaderboard'].get('public_score'))
        return result

    def advance_one(self):
        """One bounded step for Root's paced control loop; no internal sleeps.

        The explicit injected API is still mandatory. Native writes remain
        protected by their original once-only durable intents. ERROR/cancelled
        runs and completed/error competition results are observed, not replaced.
        """
        state=self.operate('status'); status=state['status']
        if status=='READY_TO_SAVE': return self.operate('save-once')
        if status in ('SAVE_STARTED','SAVE_ACCEPTED_NEEDS_READBACK','SAVE_AMBIGUOUS_READONLY_RECONCILE'):
            return self.operate('poll')
        if status=='KERNEL_SAVED':
            current=self.operate('poll')
            if current.get('kernel_status')=='COMPLETE': return self.operate('verify-complete')
            return current
        if status=='PUBLIC3_OUTPUT_VERIFIED': return self.operate('submit-once')
        if status in ('SUBMIT_STARTED','SUBMIT_AMBIGUOUS_READONLY_RECONCILE','CODE_SUBMITTED'):
            return self.operate('reconcile-submission')
        raise ControlError('unknown_durable_stage5_state_no_mutation')


class NativeBackend:
    """Root-injected official native SDK. Never authenticates itself."""
    def __init__(self,work,*,api,publisher_source,output_host_sha256=()):
        need(api is not None,'explicit_root_authenticated_api_required')
        need(api.get_config_value('username')==OWNER,'authenticated_stage5_owner_required')
        self.work=private_dir(Path(work).absolute()); self.api=api
        self.p=load_module(publisher_source,'_stage5_general_native_read_transport',PUBLISHER_SHA)
        self.transport=self.p.OfficialBackend(self.work,api=api)
        need(all(isinstance(v,str) and HEX.fullmatch(v) for v in output_host_sha256),'actual_output_host_sha_pins_required')
        self.host_sha=frozenset(output_host_sha256)

    def dataset_info(self,ref):
        need(ref==DATASET,'only_new_stage5_dataset_read_permitted'); return self.transport.dataset_info(ref)

    def _owner(self): need(self.api.get_config_value('username')==OWNER,'authenticated_stage5_owner_required')

    def kernel_info(self,ref,version=None):
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
        self._owner(); owner,slug=kernel_ref(ref).split('/'); req=ApiGetKernelRequest()
        req.user_name=owner; req.kernel_slug=slug
        if version is not None: req.version_label='v'+str(pos(version))
        try:
            with self.transport._native_client() as client: value=client.kernels.kernels_api_client.get_kernel(req)
        except Exception as error:
            if getattr(getattr(error,'response',None),'status_code',None)==404: return None
            # Generic 403 never proves absence. Caller may read explicit mine list.
            raise
        m=value.metadata; raw=m.to_dict(ignore_defaults=False)
        return {'ref':kernel_ref(m.ref),'version':pos(m.current_version_number),'kernel_id':pos(m.id),
            'is_private':raw.get('isPrivate'),'enable_gpu':raw.get('enableGpu'),'enable_internet':raw.get('enableInternet'),
            'datasets':list(m.dataset_data_sources or []),'competitions':list(m.competition_data_sources or []),
            'kernels':list(m.kernel_data_sources or []),'models':list(m.model_data_sources or []),
            'code_sha256':code_sha(value.blob.source)}

    def _owned_stage5(self):
        refs=[]; seen=set()
        for page in range(1,102):
            rows=self.api.kernels_list(mine=True,user=OWNER,page=page,page_size=100)
            need(isinstance(rows,list),'actual_owned_kernel_listing_required')
            if not rows: return refs
            for row in rows:
                ref=getattr(row,'ref',None)
                need(isinstance(ref,str) and re.fullmatch(r'zgs6666/[A-Za-z0-9_.-]+',ref) and ref not in seen,'owned_kernel_listing_invalid')
                seen.add(ref)
                if ref.startswith(OWNER+'/casmi26-stage5-'): refs.append(kernel_ref(ref))
        raise ControlError('owned_kernel_listing_limit')

    def latest_kernel(self,ref):
        try: return self.kernel_info(ref)
        except Exception as error:
            if getattr(getattr(error,'response',None),'status_code',None)==403:
                need(ref not in self._owned_stage5(),'requested_kernel_owned_but_inaccessible'); return None
            raise

    def find_kernel(self,code_sha256,expected_id=None):
        matches=[]
        for ref in self._owned_stage5():
            info=self.kernel_info(ref)
            if info and info['code_sha256']==code_sha256 and (expected_id is None or info['kernel_id']==expected_id): matches.append(info)
        need(len(matches)<=1,'ambiguous_multiple_new_stage5_kernels_readonly_operator_reconcile')
        return matches[0] if matches else None

    def save_once(self,notebook,request,intent):
        from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
        from kagglesdk.kernels.types.kernels_enums import KernelExecutionType
        self._owner(); need(request['slug']==KERNEL,'new_stage5_save_scope_required')
        req=ApiSaveKernelRequest()
        for key,value in request.items():
            if key!='kernel_execution_type': setattr(req,key,value)
        req.text=json.dumps(notebook,ensure_ascii=False)
        req.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL
        wire=req.to_dict(ignore_defaults=False)
        write(Path(intent)/'actual_native_request_private.json',{'request':wire,'code_sha256':code_sha(notebook),
            'kernel_execution_type_numeric':req.kernel_execution_type.value,'native_call_retried':False})
        with self.transport._native_client() as client: response=client.kernels.kernels_api_client.save_kernel(req)
        write(Path(intent)/'actual_response_private.json',response.to_dict(ignore_defaults=False))
        # Controller persists/parses this BEFORE any source or metadata GET.

    def kernel_status(self,ref,version):
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest
        self._owner(); req=ApiGetKernelSessionStatusRequest(); req.user_name,req.kernel_slug=kernel_ref(ref).split('/')
        req.version_label='v'+str(pos(version))
        with self.transport._native_client() as client: value=client.kernels.kernels_api_client.get_kernel_session_status(req)
        return {'status':normalized(value.status,KERNEL_STATES),'has_failure_message':bool(value.failure_message)}

    def output_listing(self,ref,version):
        from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
        self._owner(); owner,slug=kernel_ref(ref).split('/'); token=None; seen=set(); pages=[]; files={}; inline_logs=[]
        for _ in range(101):
            req=ApiListKernelSessionOutputRequest(); req.user_name=owner; req.kernel_slug=slug
            req.version_label='v'+str(pos(version)); req.page_size=100; req.page_token=token
            with self.transport._native_client() as client: page=client.kernels.kernels_api_client.list_kernel_session_output(req)
            pages.append(page.to_dict(ignore_defaults=False))
            log=getattr(page,'log',None)
            if log:
                need(isinstance(log,str) and len(log.encode())<=8*1024**2,'bounded_actual_inline_kernel_log_required')
                inline_logs.append(log)
            for row in page.files or []:
                name=rel(row.file_name); need(name not in files,'duplicate_exact_version_output_path')
                files[name]=row.url
            token=page.next_page_token
            if not token: break
            need(token not in seen,'output_listing_stalled'); seen.add(token)
        else: raise ControlError('output_listing_limit')
        need(len(set(inline_logs))<=1,'complete_kernel_log_changed_across_listing_pages')
        self._last_inline_log=(kernel_ref(ref),pos(version),inline_logs[0] if inline_logs else None)
        write(self.work/'reads'/('output-listing-'+uuid.uuid4().hex+'_private.json'),{'pages':pages})
        return files

    def output_hosts(self,ref,version):
        # READ ONLY for Root approval of literal hosts; never emits signed URLs.
        files=self.output_listing(ref,version); output={}
        for name,url in files.items():
            if name not in WANTED and not name.endswith('.log'): continue
            p=urlsplit(url)
            need(p.scheme=='https' and p.hostname and p.username is None and p.password is None,'invalid_signed_output_url')
            output[name]=hashlib.sha256(p.hostname.encode()).hexdigest()
        return output

    def _url(self,url):
        p=urlsplit(url)
        try: port=p.port
        except ValueError: raise ControlError('invalid_signed_output_url') from None
        need(p.scheme=='https' and p.hostname and p.username is None and p.password is None and not p.fragment
             and port in (None,443) and (p.hostname=='storage.googleapis.com' or
             hashlib.sha256(p.hostname.encode()).hexdigest() in self.host_sha),'signed_output_host_requires_actual_readonly_listing_pin')
        return url

    def _download(self,url,target):
        import requests
        self._url(url); target=Path(target); private_dir(target.parent)
        need(not target.exists() and not target.is_symlink(),'fresh_small_output_destination_required')
        limit=32*1024**2
        with requests.Session() as session:
            session.auth=self.p._NoForwardedAuth(); session.headers.pop('Authorization',None)
            for hop in range(3):
                with session.get(url,stream=True,timeout=(15,120),allow_redirects=False,headers={'Accept-Encoding':'identity'}) as response:
                    if response.status_code in (301,302,303,307,308):
                        need(hop<2,'small_output_redirect_limit'); url=self._url(urljoin(url,response.headers.get('Location',''))); continue
                    need(response.status_code==200,'small_output_get_not_200')
                    length=response.headers.get('Content-Length')
                    need(length is None or re.fullmatch('[0-9]+',length) and int(length)<=limit,'small_output_content_length_limit')
                    total=0
                    with target.open('xb') as stream:
                        os.chmod(target,0o600)
                        for block in response.iter_content(1024**2):
                            if block:
                                total+=len(block); need(total<=limit,'small_output_download_limit'); stream.write(block)
                        stream.flush(); os.fsync(stream.fileno())
                    if length is not None and response.headers.get('Content-Encoding','identity').lower() in ('','identity'):
                        need(total==int(length),'small_output_length_mismatch')
                    return
        raise ControlError('small_output_not_downloaded')

    def download_outputs(self,ref,version,destination):
        files=self.output_listing(ref,version); need(WANTED<=files.keys(),'five_exact_stage5_outputs_required')
        destination=private_dir(destination); need(not any(destination.iterdir()),'fresh_output_directory_required')
        logs=sorted(name for name in files if name.endswith('.log') and len(PurePosixPath(name).parts)==1)
        need(len(logs)<=2,'ambiguous_multiple_kernel_logs')
        for name in sorted(WANTED|set(logs)): self._download(files[name],destination/name)
        # Native SDK returns its persisted execution log in response.log,
        # separately from response.files. It is often a JSON list whose data
        # strings contain stdout; never silently omit this real evidence.
        log_binding=getattr(self,'_last_inline_log',None)
        need(log_binding is not None and log_binding[:2]==(kernel_ref(ref),pos(version)), 'exact_version_inline_log_binding_required')
        inline=log_binding[2]
        if inline:
            name='stage5-kernel-native.log'
            need(name not in files,'native_log_path_collision')
            target=destination/name
            with target.open('xb') as handle:
                os.chmod(target,0o600); handle.write(inline.encode()); handle.flush(); os.fsync(handle.fileno())
            logs.append(name)
        need(bool(logs),'actual_complete_native_execution_log_required')
        return {'required_files':sorted(WANTED),'log_files':logs,'exact_version':pos(version)}

    def limits(self):
        from kagglesdk.competitions.types.competition_api_service import ApiGetSubmissionLimitsRequest
        self._owner(); req=ApiGetSubmissionLimitsRequest(); req.competition_name=COMPETITION
        with self.transport._native_client() as client: value=client.competitions.competition_api_client.get_submission_limits(req)
        return {'allowed_now':value.num_allowed_now}

    def code_submit_once(self,request,intent):
        from kagglesdk.competitions.types.competition_api_service import ApiCreateCodeSubmissionRequest
        self._owner(); need(request['competition_name']==COMPETITION and request['kernel_owner']==OWNER
            and request['kernel_slug'].startswith('casmi26-stage5-') and request['kernel_version']==1
            and request['file_name']=='submission.csv','version_bound_new_stage5_code_submission_required')
        req=ApiCreateCodeSubmissionRequest()
        for key,value in request.items(): setattr(req,key,value)
        write(Path(intent)/'actual_native_request_private.json',req.to_dict(ignore_defaults=False))
        with self.transport._native_client() as client: response=client.competitions.competition_api_client.create_code_submission(req)
        write(Path(intent)/'actual_response_private.json',response.to_dict(ignore_defaults=False))

    def find_submission(self,message):
        from kagglesdk.competitions.types.competition_api_service import ApiListSubmissionsRequest
        self._owner(); token=None; seen=set(); matches=[]
        for _ in range(101):
            req=ApiListSubmissionsRequest(); req.competition_name=COMPETITION; req.page_size=100; req.page_token=token
            with self.transport._native_client() as client: page=client.competitions.competition_api_client.list_submissions(req)
            for row in page.submissions or []:
                if row.description==message and row.file_name=='submission.csv': matches.append(pos(row.ref))
            token=page.next_page_token
            if not token: break
            need(token not in seen,'submission_listing_stalled'); seen.add(token)
        else: raise ControlError('submission_listing_limit')
        need(len(matches)<=1,'duplicate_code_submission_marker_operator_reconcile')
        return matches[0] if matches else None

    def submission_info(self,ref):
        from kagglesdk.competitions.types.competition_api_service import ApiGetSubmissionRequest
        self._owner(); need(pos(ref)!=PROTECTED_SUBMISSION,'old_stage4_submission_read_scope_refused')
        req=ApiGetSubmissionRequest(); req.ref=pos(ref)
        with self.transport._native_client() as client: value=client.competitions.competition_api_client.get_submission(req)
        write(self.work/'reads'/('submission-'+str(ref)+'-'+uuid.uuid4().hex+'_private.json'),value.to_dict(ignore_defaults=False))
        status=normalized(value.status,{'PENDING','COMPLETE','ERROR'}); error=bool(value.error_description)
        return {'submission_ref':pos(value.ref),'status':status,'description':value.description,'file_name':value.file_name,
            'has_error_description':error,'public_score':value.public_score if status=='COMPLETE' and not error else None}


def explicit_api_controller(work,*,api,publisher_source,output_host_sha256=()):
    need(api is not None,'explicit_root_authenticated_api_required')
    backend=NativeBackend(Path(work)/'native',api=api,publisher_source=publisher_source,output_host_sha256=output_host_sha256)
    return Controller(work,backend=backend)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('plan','prepare','status'))
    parser.add_argument('--work',type=Path)
    for name in ('ready-path','inventory-path','formal-manifest-path','project-root','public-test-path','validator-python','validator-source','writer-inventory-path'):
        parser.add_argument('--'+name,type=Path)
    for name in ('ready-sha256','inventory-sha256','formal-manifest-sha256','writer-inventory-sha256'): parser.add_argument('--'+name)
    args=vars(parser.parse_args(argv)); action=args.pop('action')
    if action=='plan':
        print(json.dumps({'status':'OFFLINE_STAGE5_KAGGLE_CODE_SUBMISSION_PLAN','dataset_ref':DATASET,
            'requested_kernel_ref':KERNEL,'resources_exist_claimed':False,'new_dataset_version_expected':DATASET_VERSION,
            'dataset_base_version_expected':DATASET_BASE_VERSION,'initial_new_kernel_version_expected':1,
            'required_candidate_count':COUNT,'enable_gpu':True,'enable_internet':False,'private':True,
            'actual_formal_manifest_and_ready_receipt_required_before_notebook_preparation':True,
            'code_submit_exact_version_only':True,'default_authentication_or_api_performed':False,
            'auto_save_retry_permitted':False,'auto_code_submit_retry_permitted':False,
            'no_autodl_browser_git_or_shutdown_operations':True})); return 0
    need(args.get('work') is not None,'new_stage5_work_required')
    if action=='status': result=Controller(args['work']).operate('status')
    else:
        need(all(v is not None for k,v in args.items() if k not in {'validator_source','writer_inventory_path','writer_inventory_sha256'}),'all_actual_prepare_paths_and_hashes_required')
        result=prepare(**args)
        result={key:result[key] for key in ('status','notebook_sha256','code_sha256','network_or_api_action_performed')}
    print(json.dumps(result,sort_keys=True)); return 0


if __name__=='__main__':
    try: raise SystemExit(main())
    except ControlError as error:
        print(json.dumps({'status':'BLOCKED','reason':str(error),'success_claimed':False})); raise SystemExit(78)
