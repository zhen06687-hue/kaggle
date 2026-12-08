#!/usr/bin/env python3
"""Durable Root-invoked direct Stage5 Dataset launcher/runner.

No import-time auth/API. launch/resume create one explicit detached attempt;
status is read-only. run does actual formal/per-leaf preparation before reading
the one fixed private token file, then uses the unchanged scoped publisher.
No Notebook, competition, Git, GPU allocation or power operations are present.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import time
import traceback

sys.dont_write_bytecode = True
ROOT = Path('/root/autodl-tmp/casmi26')
S = ROOT/'stage5'
WORK = S/'runtime/stage5-dataset-version2-publish-r1'
OLD_WORK = S/'runtime/stage5-dataset-publish-r1'
SOURCE = S/'source/repo-r8/casmi26'
SDK = S/'runtime/private-publish/sdk-site'
AUTH = S/'runtime/private-publish/operator_auth.json'
HELPER_SHA = 'b7a0ef5d6ab16c51cabed354000d54feecb96d18bcb52acd131a91098780b5cb'
REF = 'zgs6666/casmi26-stage5-clean-gpu-assets'
FORMAT = 'casmi26-stage5-direct-dataset-version2-operator-v1'
SHA = re.compile(r'[0-9a-f]{64}')
PUBLICATION = {'PUBLICATION_STARTED','PUBLICATION_ACCEPTED','PUBLICATION_AMBIGUOUS','DATASET_READY_INVENTORY_VERIFIED'}
SAFE = {'status','dataset_ref','asset_count','assets','confirmed_assets','released_assets','confirmed_bytes','total_bytes',
    'local_transit_files','ready_to_publish','dataset_version','private','server_file_sizes_verified',
    'server_sha256_verified','local_manifest_asset_sha256_verified','files','observed_native_version','waiting_for_actual_version2'}


def need(value, category):
    if not value: raise ValueError(category)


def sha(path):
    with Path(path).open('rb') as handle: return hashlib.file_digest(handle,'sha256').hexdigest()


def read(path):
    path=Path(path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size<=4*1024**2,'bounded_regular_operator_json_required')
    return json.loads(path.read_text())


def fsync_dir(path):
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def atomic(path, value, *, immutable=False):
    path=Path(path);need(not path.is_symlink(),'operator_json_symlink_forbidden')
    path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    fd,name=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'w') as handle:
            os.fchmod(handle.fileno(),0o600);json.dump(value,handle,indent=2,sort_keys=True,allow_nan=False)
            handle.write('\n');handle.flush();os.fsync(handle.fileno())
        if immutable:
            try:os.link(name,path)
            except FileExistsError:need(read(path)==value,'different_existing_operator_intent_preserved')
        else:os.replace(name,path)
        fsync_dir(path.parent)
    finally:Path(name).unlink(missing_ok=True)


def binding(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def now():return datetime.now(timezone.utc).isoformat()


@contextmanager
def lock(path):
    path=Path(path);need(not path.is_symlink(),'operator_lock_symlink_forbidden')
    fd=os.open(path,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield
    finally:os.close(fd)


def private_log(path):
    fd=os.open(path,os.O_WRONLY|os.O_APPEND|os.O_CREAT|os.O_NOFOLLOW,0o600)
    need(os.fstat(fd).st_uid==os.geteuid() and not os.fstat(fd).st_mode&0o077,'private_owner_log_required')
    return os.fdopen(fd,'a',buffering=1)


def safe_progress(value):
    return {key:value[key] for key in SAFE if key in value}


def proc_identity(pid):
    try:
        folder=Path('/proc')/str(pid)
        fields=(folder/'stat').read_text().rsplit(') ',1)[1].split()
        args=(folder/'cmdline').read_bytes().split(b'\0')
        return fields[19],args
    except (OSError,ValueError,IndexError):return None


def live_processes(intent_path,intent):
    found=[]
    for folder in Path('/proc').iterdir():
        if not folder.name.isdigit():continue
        item=proc_identity(folder.name)
        if item and os.fsencode(intent['operator_path']) in item[1] and b'run' in item[1] \
                and b'--intent' in item[1] and os.fsencode(str(intent_path)) in item[1]:
            found.append({'pid':int(folder.name),'proc_start_ticks':item[0]})
    need(len(found)<=1,'multiple_runner_processes_require_operator_review')
    return found


def validate_intent(path,expected_sha=None):
    path=Path(path).resolve();value=read(path)
    need(expected_sha is None or sha(path)==expected_sha,'exact_operator_intent_sha256_required')
    need(value.get('format')==FORMAT and value.get('work')==str(WORK) and path==WORK/'intent.json'
        and value.get('source_root')==str(SOURCE) and value.get('sdk_site')==str(SDK)
        and value.get('auth_file')==str(AUTH) and value.get('dataset_ref')==REF
        and value.get('helper_sha256')==HELPER_SHA and value.get('old_work')==str(OLD_WORK)
        and value.get('expected_base_version')==1 and value.get('expected_new_version')==2,'new_stage5_scope_and_fixed_private_locations_required')
    need(SHA.fullmatch(value.get('bundle_manifest_sha256','')) and SHA.fullmatch(value.get('operator_sha256',''))
        and Path(value['bundle_root']).resolve().is_relative_to(S.resolve()),'actual_stage5_formal_bundle_pin_required')
    need(Path(value['operator_path']).resolve()==Path(__file__).resolve() and sha(__file__)==value['operator_sha256']
        and Path(value['helper_path']).is_file() and sha(value['helper_path'])==HELPER_SHA,'frozen_operator_or_helper_changed')
    need(type(value.get('reconcile_interval_seconds')) in (int,float) and 5<=value['reconcile_interval_seconds']<=60
        and type(value.get('max_ready_wait_seconds')) in (int,float) and 60<=value['max_ready_wait_seconds']<=7*86400,
        'bounded_paced_readonly_reconciliation_required')
    need(all(isinstance(value.get(k),str) and SHA.fullmatch(value[k]) for k in
        ('old_inventory_sha256','old_journal_sha256','old_prepared_sha256')), 'original_v1_pins_required')
    return value


def make_intent(*,bundle_root,bundle_manifest_sha256,helper,operator_sha256,
        reconcile_interval_seconds=30,max_ready_wait_seconds=86400,
        old_inventory_sha256=None,old_journal_sha256=None,old_prepared_sha256=None):
    need(SHA.fullmatch(bundle_manifest_sha256 or '') and SHA.fullmatch(operator_sha256 or '')
        and sha(__file__)==operator_sha256 and sha(helper)==HELPER_SHA,'explicit_frozen_operator_helper_and_formal_sha_required')
    need(all(isinstance(x,str) and SHA.fullmatch(x) for x in (old_inventory_sha256,old_journal_sha256,old_prepared_sha256)),
        'explicit_original_v1_input_SHA_pins_required')
    bundle=Path(bundle_root).resolve()
    need(bundle.is_relative_to(S.resolve()) and bundle!=WORK and not bundle.is_relative_to(WORK)
        and not WORK.is_relative_to(bundle) and sha(bundle/'stage5_bundle_manifest.json')==bundle_manifest_sha256,
        'actual_disjoint_formal_bundle_manifest_required')
    return {'format':FORMAT,'work':str(WORK),'bundle_root':str(bundle),'bundle_manifest_sha256':bundle_manifest_sha256,
        'source_root':str(SOURCE),'sdk_site':str(SDK),'auth_file':str(AUTH),'dataset_ref':REF,
        'helper_path':str(Path(helper).resolve()),'helper_sha256':HELPER_SHA,'operator_path':str(Path(__file__).resolve()),
        'operator_sha256':operator_sha256,'reconcile_interval_seconds':reconcile_interval_seconds,
        'max_ready_wait_seconds':max_ready_wait_seconds,'private_auth_value_in_intent':False,
        'scope':'Reuse actual original Blob references + changed opaque leaf upload + one private Version2/base1 only',
        'old_work':str(OLD_WORK),'expected_base_version':1,'expected_new_version':2,
        'delete_old_versions':False,'old_inventory_sha256':old_inventory_sha256,
        'old_journal_sha256':old_journal_sha256,'old_prepared_sha256':old_prepared_sha256}


def status(work=None):
    work=WORK if work is None else work
    need(Path(work)==WORK,'fixed_new_stage5_work_required')
    intent_path=WORK/'intent.json'
    if not intent_path.exists():return {'status':'NO_STAGE5_DATASET_OPERATOR_INTENT','authentication_or_api_performed':False}
    intent=validate_intent(intent_path)
    value=read(WORK/'progress.safe.json') if (WORK/'progress.safe.json').exists() else {}
    return {'status':value.get('operator_status','INTENT_CREATED_NO_RUNNER_STATUS'),
        'intent_sha256':sha(intent_path),'active_processes':live_processes(intent_path,intent),
        'attempt':value.get('attempt'),'publisher':safe_progress(value.get('publisher',{})),
        'ready_receipt_sha256':value.get('ready_receipt_sha256')}


def launch(*,resume=False,intent_sha256=None,**new_args):
    os.umask(0o077);WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    need(not WORK.is_symlink(),'new_work_symlink_forbidden')
    with lock(WORK/'launcher.lock'):
        intent_path=WORK/'intent.json'
        if resume:
            need(SHA.fullmatch(intent_sha256 or ''),'explicit_original_intent_sha256_required_for_resume')
            intent=validate_intent(intent_path,intent_sha256)
        else:
            intent=make_intent(**new_args);atomic(intent_path,intent,immutable=True)
            validate_intent(intent_path)
        live=live_processes(intent_path,intent)
        if live:return {**status(),'launch_performed':False}
        attempts=WORK/'attempts';attempts.mkdir(mode=0o700,exist_ok=True)
        previous=sorted(attempts.glob('*.launch.json'))
        need(resume or not previous,'existing_attempt_preserved_use_explicit_resume')
        # Verify that an unobserved direct runner does not still own its lock.
        with lock(WORK/'runner.lock'):pass
        attempt=len(previous)+1;need(attempt<=10000,'operator_attempt_bound_exceeded')
        record=attempts/f'{attempt:05d}.launch.json'
        command=[sys.executable,'-s',str(Path(__file__).resolve()),'run','--intent',str(intent_path),'--attempt',str(attempt)]
        atomic(record,{'attempt':attempt,'intent_sha256':sha(intent_path),'requested_at_utc':now(),
            'command':command,'resume_explicit':resume},immutable=True)
        safe_env={key:os.environ[key] for key in ('PATH','LANG','LC_ALL','LD_LIBRARY_PATH','CUDA_HOME','CUDA_PATH','SSL_CERT_FILE','SSL_CERT_DIR') if key in os.environ}
        safe_env.update(PYTHONPATH=str(SDK)+os.pathsep+str(SOURCE),PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',
            KAGGLE_CONFIG_DIR=str(WORK/'empty-auth-config'),NETRC=str(WORK/'empty-auth-config'/'absent-netrc'))
        with private_log(WORK/'runner.private.log') as log:
            process=subprocess.Popen(command,cwd=SOURCE,env=safe_env,stdin=subprocess.DEVNULL,
                stdout=log,stderr=log,start_new_session=True,close_fds=True)
        atomic(attempts/f'{attempt:05d}.spawn.json',{'attempt':attempt,'pid':process.pid,
            'intent_sha256':sha(intent_path),'spawned_at_utc':now()},immutable=True)
        return {'status':'EXPLICIT_STAGE5_DATASET_RUNNER_LAUNCHED','attempt':attempt,'pid':process.pid,
            'intent_sha256':sha(intent_path),'launch_performed':True,'authentication_or_api_performed_by_launcher':False}


def explicit_rejection_recorded(pub):
    path=pub.work_dir/'actual_publish_response_private.json'
    if not path.exists():return False
    response=read(path).get('response',{})
    return bool(response.get('error') or response.get('invalidTags')
        or str(response.get('status','')).lower() in {'error','failed'})


def drive_publisher(pub,copy_leaf,*,emit,poll_seconds,max_wait_seconds,sleep=time.sleep,clock=time.monotonic):
    """Only Version2 is written, once; all subsequent recovery is read-only."""
    current=pub.status();emit(safe_progress(current))
    need(current.get('status') in PUBLICATION|{'OFFLINE_PLAN','UPLOADING_ASSETS'},'unknown_publisher_phase_requires_review')
    if current['status'] not in PUBLICATION:
        while not current.get('ready_to_publish'):
            current=pub.upload_next(copy_leaf);emit(safe_progress(current))
        try:
            current=pub.publish(mode='version',expected_base_version=1,
                version_notes='Stage5 opaque compressed-file delivery; actual new deployment400 and source/compliance evidence. Original v1 auto-extraction mismatch remains preserved.')
        except Exception:
            current=pub.status()
            if current.get('status')!='PUBLICATION_AMBIGUOUS':raise
        emit(safe_progress(current))
    need(not explicit_rejection_recorded(pub),'native_version_explicitly_rejected_preserved_no_retry')
    started=clock()
    while True:
        # A fresh version may still expose immutable old base1 while processing.
        # Do not pretend base1 is version2 or weaken any size comparison: wait
        # read-only until the native current-version projection actually changes.
        observed=pub.backend.dataset_info(pub.manifest['dataset_ref'])
        need(observed is not None and observed.get('is_private') is True,'existing_private_dataset_required')
        need(observed.get('status') not in {'ERROR','FAILED'},'native_version2_processing_failed_no_retry')
        version=observed.get('version')
        need(type(version) is int and version in (1,2),'unexpected_dataset_version_requires_operator')
        if version==2:
            current=pub.reconcile();emit(safe_progress(current))
            if current.get('status')=='DATASET_READY_INVENTORY_VERIFIED':return current
            need(current.get('status') in PUBLICATION,'publication_journal_phase_changed')
        else:
            emit({**safe_progress(pub.status()),'observed_native_version':1,
                'waiting_for_actual_version2':True})
        if clock()-started>=max_wait_seconds:raise TimeoutError('dataset_version2_ready_wait_budget_elapsed_readonly_resume_later')
        sleep(poll_seconds)


def load_helper(path):
    need(sha(path)==HELPER_SHA,'frozen_scope_helper_sha256_mismatch')
    spec=importlib.util.spec_from_file_location('_stage5_dataset_scope_frozen',path)
    value=importlib.util.module_from_spec(spec);sys.modules[spec.name]=value;spec.loader.exec_module(value)
    return value


def read_token(path):
    need(Path(path)==AUTH and Path(path).is_file() and not Path(path).is_symlink(),'fixed_private_auth_file_required')
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    try:
        info=os.fstat(fd)
        need(stat.S_ISREG(info.st_mode) and info.st_uid==os.geteuid() and info.st_nlink==1 and (info.st_mode&0o777)==0o600
            and info.st_size<=16384,'owner0600_bounded_single_link_auth_required')
        with os.fdopen(fd,'r',closefd=False) as stream:value=json.load(stream)
    finally:os.close(fd)
    need(isinstance(value,dict) and set(value)=={'KAGGLE_API_TOKEN'} and isinstance(value['KAGGLE_API_TOKEN'],str)
        and value['KAGGLE_API_TOKEN'] and value['KAGGLE_API_TOKEN'].strip()==value['KAGGLE_API_TOKEN']
        and not any(ch in value['KAGGLE_API_TOKEN'] for ch in ('\x00','\r','\n')),'single_token_private_schema_required')
    return value['KAGGLE_API_TOKEN']


def authenticate(token,work):
    """Called only after formal/per-file preparation; all output stays private."""
    config=work/'empty-auth-config';config.mkdir(mode=0o700,exist_ok=True)
    need(not config.is_symlink() and not list(config.iterdir()),'isolated_empty_auth_config_required')
    # Never fall back to old host credential files if this token fails.
    def guard(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0])).resolve()
            if path.name in {'kaggle.json','credentials.json','.netrc'} and not path.is_relative_to(work):
                raise PermissionError('external_host_credential_fallback_forbidden')
    sys.addaudithook(guard)
    os.environ['KAGGLE_CONFIG_DIR']=str(config);os.environ['NETRC']=str(config/'absent-netrc')
    os.environ['KAGGLE_API_TOKEN']=token
    for name in ('KAGGLE_USERNAME','KAGGLE_KEY','KAGGLE_API_V1_TOKEN','KAGGLE_KERNEL_RUN_TYPE','KAGGLE_DATA_PROXY_URL'):
        os.environ.pop(name,None)
    need(not any(name=='kaggle' or name.startswith('kaggle.') for name in sys.modules),'fresh_process_before_official_kaggle_auth_required')
    logging.getLogger('kaggle').setLevel(logging.ERROR);logging.getLogger('kagglesdk').setLevel(logging.ERROR)
    logging.getLogger('urllib3').setLevel(logging.ERROR)
    try:
        # Official kaggle.__init__ may attempt auth itself. Explicit authenticate
        # below is still required; no third-party source/bootstrap patch is used.
        from kaggle.api.kaggle_api_extended import KaggleApi
        api=KaggleApi();api.authenticate()
    except SystemExit as error:raise RuntimeError('official_sdk_authentication_failed_details_private') from error
    return api


def run(*,intent,attempt):
    os.umask(0o077);intent_path=Path(intent).resolve();value=validate_intent(intent_path)
    need(type(attempt)is int and 1<=attempt<=10000,'explicit_attempt_number_required')
    record=WORK/'attempts'/f'{attempt:05d}.launch.json';launch_record=read(record)
    need(launch_record.get('attempt')==attempt and launch_record.get('intent_sha256')==sha(intent_path),
        'actual_exact_launch_intent_required')
    start_path=WORK/'attempts'/f'{attempt:05d}.start.json';exit_path=WORK/'attempts'/f'{attempt:05d}.exit.json'
    need(not start_path.exists() and not exit_path.exists(),'attempt_already_started_use_launcher_explicit_resume')
    with lock(WORK/'runner.lock'):
        atomic(start_path,{'attempt':attempt,'pid':os.getpid(),'started_at_utc':now(),'intent_sha256':sha(intent_path)},immutable=True)
        def progress(operator_status,publisher=None,**extra):
            safe={'operator_status':operator_status,'attempt':attempt,'updated_at_utc':now(),
                'intent_sha256':sha(intent_path),'publisher':safe_progress(publisher or {}),**extra}
            atomic(WORK/'progress.safe.json',safe)
        progress('VERIFYING_ACTUAL_FORMAL_BUNDLE_NO_AUTH')
        code=1;phase='FAILED_REQUIRES_OPERATOR_NO_AUTORETRY'
        try:
            with private_log(WORK/'sdk.private.log') as private,redirect_stdout(private),redirect_stderr(private):
                helper=load_helper(value['helper_path'])
                sys.path[:0]=[str(SDK),str(SOURCE)]
                helper.prepare_inputs(bundle_root=value['bundle_root'],bundle_manifest_sha256=value['bundle_manifest_sha256'],
                    work=WORK,publisher_source=SOURCE/'scripts/publish_stage4_kaggle.py',
                    policy_source=SOURCE/'src/utils/kaggle_gcs_endpoint14_policy.py',dataset_ref=REF,
                    old_work=OLD_WORK,old_inventory_sha256=value['old_inventory_sha256'],
                    old_journal_sha256=value['old_journal_sha256'],old_prepared_sha256=value['old_prepared_sha256'])
                prepared=read(WORK/'prepared_inputs_private.json');inventory_sha=sha(WORK/'inventory.json')
                manifest=read(Path(value['bundle_root'])/'stage5_bundle_manifest.json')
                compliance_path=manifest['evidence']['compliance']
                compliance=next(row for row in manifest['files'] if row['path']==compliance_path)
                atomic(WORK/'actual_formal_gate_receipt_private.json',{'bundle_manifest_sha256':value['bundle_manifest_sha256'],
                    'actual_formal_release_validation':prepared['formal_release_validation'],
                    'compliance_evidence_relative_path':compliance_path,'compliance_evidence_sha256':compliance['sha256'],
                    'inventory_raw_sha256':inventory_sha,'all_actual_leaf_sha256_prepared':True,
                    'authentication_performed_before_this_gate':False},immutable=True)
                progress('ACTUAL_FORMAL_GATE_PASSED_AUTHENTICATING')
                api=authenticate(read_token(AUTH),WORK)
                pub,copy_leaf,P=helper.bind_authenticated_api(work=WORK,publisher_source=SOURCE/'scripts/publish_stage4_kaggle.py',
                    policy_source=SOURCE/'src/utils/kaggle_gcs_endpoint14_policy.py',expected_inventory_sha256=inventory_sha,
                    expected_sdk_site=SDK,api=api)
                if pub.status().get('status') not in PUBLICATION:
                    helper.observe_base1_mismatch(pub,prepared_work=WORK)
                    imported=helper.import_uploaded_references(pub,prepared_work=WORK)
                    progress('ACTUAL_OLD_BLOB_REFERENCES_IMPORTED_NEW_UPLOADS_PENDING',pub.status(),
                        imported_reference_assets=imported['imported_original_blob_reference_assets'])
                drive_publisher(pub,copy_leaf,emit=lambda current:progress('UPLOADING_OR_READONLY_WAITING_READY',current),
                    poll_seconds=value['reconcile_interval_seconds'],max_wait_seconds=value['max_ready_wait_seconds'])
                ready_dir=WORK/'ready';ready_dir.mkdir(mode=0o700,exist_ok=True)
                ready_path=ready_dir/f'attempt-{attempt:05d}.json'
                receipt=helper.export_ready_receipt(pub,P,prepared_work=WORK,output=ready_path)
                need(receipt['status']=='DATASET_READY_INVENTORY_VERIFIED' and receipt['dataset_version']==2
                    and receipt['expected_base_version']==1,'actual_version2_safe_ready_receipt_required')
                progress('DATASET_READY_ACTUALLY_VERIFIED',receipt,ready_receipt_sha256=sha(ready_path))
                code=0;phase='SUCCEEDED_ACTUAL_DATASET_VERSION2_READY'
        except BaseException as error:
            if isinstance(error,TimeoutError):code=3;phase='STOPPED_WAITING_READY_EXPLICIT_RESUME_ONLY'
            with private_log(WORK/'failure.private.log') as private:traceback.print_exc(file=private)
            previous=read(WORK/'progress.safe.json') if (WORK/'progress.safe.json').exists() else {}
            progress(phase,previous.get('publisher',{}))
        finally:
            os.environ.pop('KAGGLE_API_TOKEN',None)
            atomic(exit_path,{'attempt':attempt,'status':phase,'exit_code':code,'finished_at_utc':now(),
                'intent_sha256':sha(intent_path),'auto_restart_scheduled':False},immutable=True)
        return code


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('launch');p.add_argument('--bundle-root',required=True,type=Path)
    p.add_argument('--bundle-manifest-sha256',required=True);p.add_argument('--helper',required=True,type=Path)
    p.add_argument('--operator-sha256',required=True);p.add_argument('--reconcile-interval-seconds',type=float,default=30)
    p.add_argument('--max-ready-wait-seconds',type=float,default=86400)
    for name in ('old-inventory-sha256','old-journal-sha256','old-prepared-sha256'):p.add_argument('--'+name,required=True)
    p=sub.add_parser('resume');p.add_argument('--intent-sha256',required=True)
    sub.add_parser('status')
    p=sub.add_parser('run');p.add_argument('--intent',required=True,type=Path);p.add_argument('--attempt',required=True,type=int)
    args=vars(parser.parse_args(argv));command=args.pop('command')
    if command=='run':return run(**args)
    if command=='launch':result=launch(**args)
    elif command=='resume':result=launch(resume=True,**args)
    else:result=status()
    print(json.dumps(result,sort_keys=True));return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except BaseException as error:
        if isinstance(error,SystemExit):raise
        print(json.dumps({'status':'STAGE5_DATASET_OPERATOR_STOPPED_DETAILS_PRIVATE_NO_AUTO_RETRY',
            'authentication_or_api_success_claimed':False}),file=sys.stderr)
        raise SystemExit(1) from None
