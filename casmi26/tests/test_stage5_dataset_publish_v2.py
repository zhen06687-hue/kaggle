"""Real pinned CD2 with tiny files/fake GCS; never actual upload/publication."""
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time
import pytest

HERE=Path(__file__).resolve().parents[1]/'scripts'
PROJECT=HERE.parent
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
H=load('dataset_v2',HERE/'stage5_dataset_publish_v2_prepare.py')
OLD=load('dataset_original',HERE/'stage5_dataset_publish_prepare.py')
PUBLISHER=PROJECT/'scripts/publish_stage4_kaggle.py';POLICY=PROJECT/'src/utils/kaggle_gcs_endpoint14_policy.py'

def dump(path,value):
 path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value));path.chmod(0o600);return path

def formal(bundle,files):
 rows=[{'path':x,'sha256':H.sha(bundle/x),'size_bytes':(bundle/x).stat().st_size} for x in files]
 return dump(bundle/'stage5_bundle_manifest.json',{'format':'casmi26-stage5-loose-offline-v1',
  'release_stage':'formal','formal_release_evidence_verified':True,'model_scope':'5fold_ensemble',
  'python_target':'3.13','torch_provider':'system_cuda','candidate_count':4236694,'files':rows})

class Fake:
 def __init__(self,P,info=None):self.P=P;self.info=info;self.uploads=[];self.probes=0;self.versions=0;self.lost=False;self.reject=False
 def probe_blob(self,proof,size,md5):
  self.probes+=1
  return {'state':'COMPLETE','completion_protocol_verified':True,'http_status':200,
   'server_size_metadata_verified':True,'server_reported_size_bytes':size,
   'server_md5_verified':True,'server_sha256_verified':False,'expected_content_length':size}
 def upload_leaf(self,path,a,*,resume,pending,on_started,on_confirmed):
  self.uploads.append(a['path']);digest=self.P.digests(path)
  start={'path':str(path),'token':'synthetic-token-'+hashlib.sha256(a['path'].encode()).hexdigest(),
   'create_url':'https://storage.googleapis.com/synthetic-fixture',
   'upload_started_epoch_seconds':int(time.time()),'request':{'type':'DATASET','name':path.name,'contentLength':a['size_bytes']}}
  on_started(start);on_confirmed({**start,**self.probe_blob({},a['size_bytes'],digest['md5_base64']),
   'local_sha256':digest['sha256'],'local_md5_base64':digest['md5_base64']})
 def dataset_info(self,ref):return self.info
 def publish_tokens(self,inventory,leaves,*,mode,version_notes=None):
  self.versions+=1
  assert mode=='version' and version_notes
  self.info={'ref':inventory['dataset_ref'],'version':2,'is_private':True,'status':'READY',
   'files':[{'name':a['path'],'bytes':a['size_bytes']} for a in inventory['assets']]}
  if self.lost:raise RuntimeError('synthetic accepted response lost')
  return {'ref':inventory['dataset_ref'],'status':'accepted'}

@pytest.fixture
def setup(tmp_path):
 oldbundle=tmp_path/'oldbundle';oldbundle.mkdir()
 for name,body in [('keep.npy',b'fixed numeric bytes'),('pool.json.gz',b'compressed fixture original bytes'),('changed.json',b'old metadata')]:
  (oldbundle/name).write_bytes(body)
 oldmanifest=formal(oldbundle,['keep.npy','pool.json.gz','changed.json'])
 oldwork=tmp_path/'stage5-old-v1'
 opts=dict(publisher_source=PUBLISHER,policy_source=POLICY,release_validator=lambda *a:{'validated':True})
 OLD.prepare_inputs(bundle_root=oldbundle,bundle_manifest_sha256=H.sha(oldmanifest),work=oldwork,**opts)
 oldP,oldinv,_=OLD.load_prepared(oldwork,PUBLISHER,POLICY,expected_inventory_sha256=H.sha(oldwork/'inventory.json'))
 fake=Fake(oldP);pub=oldP.Publisher(oldwork/'publisher',oldinv,backend=OLD.StrictCompletionBackend(oldP,fake,H.DEFAULT_REF),reserve_bytes=0)
 while not pub.status().get('ready_to_publish'):pub.upload_next(OLD.remote_source_copy(oldP,oldbundle))
 with pub._lock():
  state=pub._load();state['publication']={'status':'PUBLICATION_AMBIGUOUS','mode':'create','expected_version':1,'delete_old_versions':False};pub._save(state)
 oldjournal=pub.journal
 newbundle=tmp_path/'newbundle';newbundle.mkdir()
 os.link(oldbundle/'keep.npy',newbundle/'keep.npy')
 os.link(oldbundle/'pool.json.gz',newbundle/'pool.json.gzip.bin')
 (newbundle/'changed.json').write_bytes(b'new metadata')
 newmanifest=formal(newbundle,['keep.npy','pool.json.gzip.bin','changed.json'])
 work=tmp_path/'stage5-new-v2'
 options={**opts,'bundle_root':newbundle,'bundle_manifest_sha256':H.sha(newmanifest),'work':work,'old_work':oldwork,
  'old_inventory_sha256':H.sha(oldwork/'inventory.json'),'old_journal_sha256':H.sha(oldjournal),
  'old_prepared_sha256':H.sha(oldwork/'prepared_inputs_private.json')}
 H.prepare_inputs(**options)
 P,inv,prepared=H.load_prepared(work,PUBLISHER,POLICY,expected_inventory_sha256=H.sha(work/'inventory.json'))
 info={'ref':H.DEFAULT_REF,'version':1,'is_private':True,'status':'READY',
  'files':[{'name':a['path'][:-3] if a['path'].endswith('.gz') else a['path'],
   'bytes':a['size_bytes']+8 if a['path'].endswith('.gz') else a['size_bytes']} for a in oldinv['assets']]}
 backend=Fake(P,info);wrapper=H.StrictCompletionBackend(P,backend,H.DEFAULT_REF)
 newpub=P.Publisher(work/'publisher',inv,backend=wrapper,reserve_bytes=0);wrapper.publisher_instance=newpub
 return SimpleNamespace(oldwork=oldwork,oldjournal=oldjournal,oldbundle=oldbundle,bundle=newbundle,work=work,
  options=options,P=P,inventory=inv,prepared=prepared,backend=backend,pub=newpub)


def test_prepare_records_historical_ctime_and_new_verified_aliases(setup):
 audit=setup.prepared['original_v1_retained_source_audit']
 assert audit['all_original_bytes_verified'] is True
 assert {r['path'] for r in audit['expected_hardlink_ctime_variations']}=={'keep.npy','pool.json.gz'}
 assert audit['same_inode_new_actual_full_SHA_MD5_source_rows']==2
 assert setup.prepared['expected_new_dataset_version']==2 and setup.prepared['expected_base_version']==1
 assert len(setup.prepared['asset_md5_base64'])==len(setup.inventory['assets'])


def test_import_reuses_only_exact_path_bytes_and_marks_not_new_upload(setup):
 old=setup.oldjournal.read_bytes();projection=H.observe_base1_mismatch(setup.pub,prepared_work=setup.work)
 assert len(projection['transformed_gzip_assets'])==1 and projection['raw_SDK_journal_token_or_signed_URL_included'] is False
 receipt=H.import_uploaded_references(setup.pub,prepared_work=setup.work)
 assert receipt['imported_original_blob_reference_assets']==1
 assert receipt['pending_new_upload_assets']==3 and receipt['newly_uploaded_assets']==0
 assert setup.backend.uploads==[] and setup.backend.probes==1
 entry=setup.pub._load()['assets']['keep.npy']
 assert entry['newly_uploaded'] is False and entry['imported_from_actual_original_blob_reference'] is True
 assert entry['actual_new_bundle_source_entity']!=entry['original_transport_entity']
 assert setup.oldjournal.read_bytes()==old
 assert H.import_uploaded_references(setup.pub,prepared_work=setup.work)==receipt


def test_new_uploads_then_unique_version2_and_actual_READY_export(setup):
 old=setup.oldjournal.read_bytes();H.observe_base1_mismatch(setup.pub,prepared_work=setup.work)
 H.import_uploaded_references(setup.pub,prepared_work=setup.work)
 while not setup.pub.status().get('ready_to_publish'):setup.pub.upload_next(H.remote_source_copy(setup.P,setup.bundle))
 assert 'keep.npy' not in setup.backend.uploads and 'pool.json.gzip.bin' in setup.backend.uploads
 out=setup.pub.publish(mode='version',expected_base_version=1,version_notes='opaque unit fixture')
 assert out['status']=='DATASET_READY_INVENTORY_VERIFIED' and out['dataset_version']==2
 setup.pub.publish(mode='version',expected_base_version=1,version_notes='must not repeat')
 assert setup.backend.versions==1
 receipt=H.export_ready_receipt(setup.pub,setup.P,prepared_work=setup.work,output=setup.work/'ready_actual.json')
 assert receipt['format']=='casmi26-stage5-private-dataset-ready-receipt-v2'
 assert receipt['dataset_version']==2 and receipt['expected_base_version']==1
 assert receipt['imported_original_blob_reference_assets']==1 and receipt['newly_uploaded_assets']==3
 assert receipt['pending_new_upload_assets']==0 and receipt['old_token_reuse_acceptance_proven_by_actual_version2_READY'] is True
 assert receipt['server_sha256_verified'] is False and setup.oldjournal.read_bytes()==old


def test_create_or_other_base_transaction_rejected_before_native_write(setup):
 wrapper=setup.pub.backend
 with pytest.raises(Exception):wrapper.publish_tokens(setup.inventory,[],mode='create')
 with setup.pub._lock():
  state=setup.pub._load();state['publication']={'mode':'version','expected_version':3,'expected_base_version':2,'delete_old_versions':False};setup.pub._save(state)
 with pytest.raises(Exception):wrapper.publish_tokens(setup.inventory,[],mode='version',version_notes='wrong base')
 assert setup.backend.versions==0


@pytest.mark.parametrize('kind',['MD5','request_name','source_SHA','old_journal_changed','unexplained_ctime'])
def test_corrupt_reference_inputs_fail_before_any_body_upload(setup,kind):
 if kind in {'MD5','request_name','source_SHA'}:
  d=H.read(setup.oldjournal);e=d['assets']['keep.npy']
  if kind=='MD5':e['blob']['local_md5_base64']='not expected'
  elif kind=='request_name':e['blob']['request']['name']='renamed.npy'
  else:e['blob']['local_sha256']='0'*64
  setup.oldjournal.write_text(json.dumps(d))
  # Explicit fixture re-pin selects malformed evidence so semantic guards,
  # rather than only immutable-byte guards, are exercised.
  prep=H.read(setup.work/'prepared_inputs_private.json');prep['original_v1_reference_inputs']['journal']=H.evidence(setup.oldjournal)
  (setup.work/'prepared_inputs_private.json').write_text(json.dumps(prep))
 elif kind=='old_journal_changed':setup.oldjournal.write_text('{}')
 else:
  p=setup.oldbundle/'changed.json';p.chmod(0o600)
 with pytest.raises(Exception):H.import_uploaded_references(setup.pub,prepared_work=setup.work)
 assert setup.backend.uploads==[] and setup.backend.versions==0


def test_metadata_retry_only_http_reads_and_mismatch_hard_failure():
 calls=[];sleeps=[]
 class Transient(Exception):response=SimpleNamespace(status_code=499)
 def read():
  calls.append(1)
  if len(calls)<3:raise Transient()
  return {'status':'READY'}
 assert H.read_metadata_retry(read,sleep=sleeps.append)['status']=='READY'
 assert len(calls)==3 and sleeps==[10,20]
 calls.clear()
 def mismatch():calls.append(1);raise ValueError('server_inventory_size_mismatch')
 with pytest.raises(ValueError):H.read_metadata_retry(mismatch,sleep=sleeps.append)
 assert len(calls)==1
