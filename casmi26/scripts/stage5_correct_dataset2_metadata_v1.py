#!/usr/bin/env python3
"""One optional metadata-only description correction; existing intents are read-only.

No import, plan, status or test action authenticates. Root may explicitly run
one UpdateDatasetMetadata after Dataset2 is actually READY. No file/tree read,
new version, upload, Notebook, submission, remote compute, power or Git action.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager,redirect_stdout,redirect_stderr
from datetime import datetime,timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import traceback
import uuid

sys.dont_write_bytecode=True
O=Path('/workspace/private-autodl/stage5-operator')
DRIVER=O/'stage5_actual_code_driver_r3.py'
DRIVER_SHA='457ae8ce3790b41e8f0ce1dce7c00f0453f4f5a8701746f57fae17643c057013'
WORK=O/'stage5-dataset2-metadata-correction-v1'
OWNER='zgs6666';SLUG='casmi26-stage5-clean-gpu-assets';REF=OWNER+'/'+SLUG
FORMAT='casmi26-stage5-dataset2-metadata-scope-correction-v1'
MARKER='<!-- CASMI26_STAGE5_V2_DEPLOYMENT_SCOPE_CORRECTION_V1 -->'
CORRECTION=(MARKER+'\n'
 '### Stage5 v2 validation scope correction\n\n'
 'Dataset v2 completed a fresh 30-molecule AutoDL GPU deployment check under native network isolation. '
 'The full 400-molecule validation is the unchanged historical run on the prior layout; v2 did not repeat a full 400-molecule replay. '
 'The older version-note text mentioning a fresh deployment400 is stale and is superseded by this scope statement. '
 'Existing model weights, numerical inference code and full-library embeddings were reused. '
 'The Kaggle public commit smoke mode is configured for 3 real molecules; an official hidden competition rerun processes the complete test set. '
 'This metadata-only correction creates no new Dataset version and makes no claim that Kaggle scoring has completed.')

class CorrectionBlocked(RuntimeError):pass

def need(ok,reason):
 if not ok:raise CorrectionBlocked(reason)

def utc():return datetime.now(timezone.utc).isoformat()
def raw(d):return (json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def physical(p):
 p=Path(p);need(p.is_absolute() and '..' not in p.parts and not any(q.is_symlink() for q in (p,*p.parents)),'physical_absolute_regular_path_required');return p

def read(p):
 p=physical(p);need(p.is_file() and p.stat().st_size<=16*1024**2,'bounded_regular_private_JSON_required');return json.loads(p.read_bytes())

def new(p,d):
 p=physical(p);p.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
 fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
 with os.fdopen(fd,'wb') as f:f.write(raw(d));f.flush();os.fsync(f.fileno())
 directory=os.open(p.parent,os.O_DIRECTORY)
 try:os.fsync(directory)
 finally:os.close(directory)

def status_file(work,d):
 name=work/('status-'+uuid.uuid4().hex+'.json');new(name,d)
 target=work/'status.json';need(not target.is_symlink(),'status_symlink_refused');os.replace(name,target)
 directory=os.open(work,os.O_DIRECTORY)
 try:os.fsync(directory)
 finally:os.close(directory)

@contextmanager
def locked(work):
 work=physical(work);work.mkdir(mode=0o700,parents=True,exist_ok=True);os.chmod(work,0o700)
 fd=os.open(work/'operation.lock',os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
 try:
  fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);yield
 finally:os.close(fd)

def sdk_types():
 from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest,ApiGetDatasetMetadataRequest,ApiUpdateDatasetMetadataRequest
 from kagglesdk.datasets.types.dataset_types import DatasetSettings
 return ApiGetDatasetRequest,ApiGetDatasetMetadataRequest,ApiUpdateDatasetMetadataRequest,DatasetSettings

def basic(api,types):
 req=types[0]();req.owner_slug=OWNER;req.dataset_slug=SLUG
 with api.build_kaggle_client() as client:result=client.datasets.dataset_api_client.get_dataset(req)
 reference=result.ref
 if isinstance(reference,str) and reference.startswith('/datasets/'):reference=reference[len('/datasets/'):]
 need(reference==REF and type(result.current_version_number) is int and result.current_version_number==2
  and result.is_private is True,'exact_actual_private_Dataset2_identity_required')
 return {'ref':reference,'version':result.current_version_number,'private':result.is_private}

def settings(api,types):
 req=types[1]();req.owner_slug=OWNER;req.dataset_slug=SLUG
 with api.build_kaggle_client() as client:response=client.datasets.dataset_api_client.get_dataset_metadata(req)
 need(not response.error_message and response.info is not None,'actual_Dataset_metadata_response_required')
 info=response.info
 need(info.is_private is True,'metadata_must_remain_private')
 need(info.dataset_slug in (None,'',SLUG) and info.owner_user in (None,'',OWNER),'metadata_identity_conflict')
 # Native DatasetInfo deliberately duplicates DatasetSettings fields. Clone
 # every typed setting; never create defaults that could clear privacy/lists.
 value=types[3].from_dict(info.to_dict(ignore_defaults=False))
 need(value.is_private is True,'cloned_settings_private_required')
 return value

def without_description(d):return {k:v for k,v in d.items() if k!='description'}

def desired_settings(current,types):
 original=current.to_dict(ignore_defaults=False);desired=types[3].from_dict(original)
 description=current.description
 need(isinstance(description,str),'native_description_string_required')
 if MARKER in description:
  need(description.count(MARKER)==1 and CORRECTION in description,'existing_scope_marker_content_conflict')
 else:desired.description=description+('\n\n' if description else '')+CORRECTION
 target=desired.to_dict(ignore_defaults=False)
 need(without_description(target)==without_description(original) and target.get('isPrivate') is True,
  'only_description_may_change_all_other_settings_preserved')
 return original,target

def verify_readback(api,types,intent):
 actual_basic=basic(api,types);current=settings(api,types).to_dict(ignore_defaults=False)
 need(actual_basic==intent['basic_before'],'basic_version_or_privacy_changed')
 expected=intent['requested_settings']
 need(without_description(current)==without_description(intent['original_settings']),
  'non_description_metadata_changed_requires_review')
 need(current==expected and current['description'].count(MARKER)==1 and CORRECTION in current['description'],
  'scope_correction_not_observed_readonly_reconciliation_only')
 return actual_basic,current

def run_with_api(api,work,types=None):
 """Caller owns the lock; injected API/types support offline tests only."""
 work=physical(work);types=sdk_types() if types is None else types
 intent_path=work/'intent.json';had_intent=intent_path.exists();write_invocations=0
 if had_intent:
  intent=read(intent_path)
  need(intent.get('format')==FORMAT and intent.get('source_sha256')==sha(__file__)
   and intent.get('dataset_ref')==REF and intent.get('marker')==MARKER
   and intent.get('one_UpdateDatasetMetadata_only') is True,'existing_immutable_correction_intent_binding_required')
 else:
  before=basic(api,types);original=requested=None
  original,requested=desired_settings(settings(api,types),types)
  intent={'format':FORMAT,'created_at_utc':utc(),'dataset_ref':REF,'source_sha256':sha(__file__),
   'auth_driver_sha256':DRIVER_SHA,'marker':MARKER,'basic_before':before,
   'original_settings':original,'requested_settings':requested,'one_UpdateDatasetMetadata_only':True,
   'new_Dataset_version_or_file_change_requested':False,'is_private_preserved':True}
  # Persist and fsync before any write. A preexisting intent never writes again,
  # even if the previous request response was lost or explicitly rejected.
  new(intent_path,intent)
  if original!=requested:
   req=types[2]();req.owner_slug=OWNER;req.dataset_slug=SLUG;req.settings=types[3].from_dict(requested)
   need(req.settings.is_private is True,'native_update_must_explicitly_remain_private')
   new(work/'write_started.json',{'source_sha256':sha(__file__),'intent_sha256':sha(intent_path),
    'rpc':'UpdateDatasetMetadata','write_invocations':1,'no_CreateDatasetVersion_RPC':True})
   write_invocations=1
   try:
    with api.build_kaggle_client() as client:response=client.datasets.dataset_api_client.update_dataset_metadata(req)
    # Preserve actual response before interpretation, not a synthetic success.
    new(work/'actual_update_response_private.json',response.to_dict(ignore_defaults=False))
    need(isinstance(response.errors,list) and not response.errors,'native_metadata_update_explicit_rejection')
   except BaseException as error:
    new(work/'write_exception_private.json',{'error_class':type(error).__name__,'traceback_private':traceback.format_exc(),
     'write_retry_forbidden':True,'existing_intent_requires_readonly_reconciliation':True})
    raise
  else:new(work/'no_write_existing_marker.json',{'status':'CORRECTION_ALREADY_PRESENT_READONLY','actual_write_invocations':0})
 need(intent.get('basic_before')=={'ref':REF,'version':2,'private':True}
  and isinstance(intent.get('original_settings'),dict) and isinstance(intent.get('requested_settings'),dict)
  and intent['original_settings'].get('isPrivate') is True and intent['requested_settings'].get('isPrivate') is True
  and without_description(intent['original_settings'])==without_description(intent['requested_settings'])
  and intent['requested_settings'].get('description','').count(MARKER)==1
  and CORRECTION in intent['requested_settings'].get('description','')
  and intent['requested_settings']['description'].startswith(intent['original_settings'].get('description') or ''),
  'stored_intent_description_only_private_scope_binding_required')
 current_basic,current=verify_readback(api,types,intent)
 proof={'format':FORMAT+'-actual-verification','status':'DATASET2_METADATA_DESCRIPTION_CORRECTION_VERIFIED',
  'observed_at_utc':utc(),'dataset_ref':REF,'dataset_version':2,'private':True,'basic_before':intent['basic_before'],
  'basic_after':current_basic,'correction_marker':MARKER,'description_sha256':hashlib.sha256(current['description'].encode()).hexdigest(),
  'all_other_settings_unchanged':True,'intent_sha256':sha(intent_path),'source_sha256':sha(__file__),
  'write_invocations_this_run':write_invocations,'this_run_reconciled_existing_intent_readonly':had_intent,
  'no_Dataset_version_or_file_changes_requested':True,'version_notes_text_itself_modified':False,
  'ListTree_or_file_inventory_reads_performed':False,'full390_inventory_verified_by_this_metadata_helper':False,
  'Notebook_Submit_GPU_power_or_Git_action_performed':False}
 new(work/('verified-'+uuid.uuid4().hex+'.json'),proof);return proof

def auth_api():
 p=physical(DRIVER);need(sha(p)==DRIVER_SHA,'frozen_latest_auth_driver3_required')
 spec=importlib.util.spec_from_file_location('_metadata_correction_latest_auth_driver',p);module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
 return module.load_api()

def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('plan','status','run'))
 p.add_argument('--execute',action='store_true');p.add_argument('--work',type=Path,default=WORK);a=p.parse_args(argv)
 need(physical(a.work)==WORK,'exact_private_metadata_correction_work_required');os.umask(0o077)
 if a.action=='plan':
  print(json.dumps({'status':'METADATA_ONLY_CORRECTION_PLAN_NO_API','dataset_ref':REF,'version':2,
   'new_Dataset_version_requested':False,'native_write':'UpdateDatasetMetadata','existing_intent_write_retries':0,
   'only_description_change':True,'actual_API_action_performed':False}));return 0
 if a.action=='status':
  print(json.dumps(read(a.work/'status.json') if (a.work/'status.json').exists() else {'status':'NOT_STARTED_NO_API'}));return 0
 need(a.execute,'explicit_execute_required_for_authenticated_metadata_operation')
 with locked(a.work):
  log=a.work/('operator-'+uuid.uuid4().hex+'.private.log');fd=os.open(log,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
  result=None;error=None
  with os.fdopen(fd,'w') as sink,redirect_stdout(sink),redirect_stderr(sink):
   try:result=run_with_api(auth_api(),a.work)
   except BaseException as caught:
    if isinstance(caught,KeyboardInterrupt):raise
    traceback.print_exc(file=sink);error=type(caught).__name__
  safe=result if result is not None else {'format':FORMAT+'-observed-state','status':'METADATA_CORRECTION_NOT_VERIFIED_DETAILS_PRIVATE',
   'observed_at_utc':utc(),'error_class':error,'immutable_intent_exists':(a.work/'intent.json').exists(),
   'no_automatic_write_retry':True,'Kaggle_Notebook_or_submission_blocked_by_this_helper':False}
  new(a.work/('operation-'+uuid.uuid4().hex+'.receipt.json'),safe);status_file(a.work,safe)
  print(json.dumps(safe,sort_keys=True));return 0 if result is not None else 78

if __name__=='__main__':raise SystemExit(main())
