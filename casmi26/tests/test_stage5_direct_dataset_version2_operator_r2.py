"""Tiny deterministic transactions; no actual network/SDK authentication."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest

P=Path(__file__).resolve().parents[1]/'scripts/stage5_direct_dataset_version2_operator_r2.py'
s=importlib.util.spec_from_file_location('version2_operator_fixture',P);O=importlib.util.module_from_spec(s);s.loader.exec_module(O)

class Pub:
 def __init__(self,tmp_path,phase='OFFLINE_PLAN',lost=False,versions=(2,),mismatch=False):
  self.work_dir=tmp_path;self.phase=phase;self.lost=lost;self.native_versions=iter(versions);self.version=1
  self.manifest={'dataset_ref':O.REF};self.backend=SimpleNamespace(dataset_info=self.info)
  self.uploads=self.writes=self.reads=self.infos=0;self.mismatch=mismatch
 def status(self):return {'status':self.phase,'ready_to_publish':self.phase!='OFFLINE_PLAN'}
 def upload_next(self,copy):self.uploads+=1;self.phase='UPLOADING_ASSETS';return self.status()
 def publish(self,*,mode,expected_base_version,version_notes):
  assert mode=='version' and expected_base_version==1 and version_notes
  self.writes+=1;self.phase='PUBLICATION_AMBIGUOUS' if self.lost else 'PUBLICATION_ACCEPTED'
  if self.lost:raise RuntimeError('synthetic lost accepted response')
  return self.status()
 def info(self,ref):
  self.infos+=1;self.version=next(self.native_versions,self.version)
  return {'ref':ref,'version':self.version,'is_private':True,'status':'READY','files':[]}
 def reconcile(self):
  self.reads+=1
  if self.mismatch:raise ValueError('server_inventory_size_mismatch')
  self.phase='DATASET_READY_INVENTORY_VERIFIED';return self.status()


def drive(p,**kwargs):return O.drive_publisher(p,None,emit=lambda _:None,poll_seconds=5,max_wait_seconds=60,sleep=lambda _:None,**kwargs)


def test_first_transaction_version2_base1_once_only(tmp_path):
 p=Pub(tmp_path);assert drive(p)['status']=='DATASET_READY_INVENTORY_VERIFIED'
 assert (p.uploads,p.writes,p.reads)==(1,1,1)

@pytest.mark.parametrize('phase',sorted(O.PUBLICATION))
def test_existing_intent_never_uploads_or_repeats_native_version(tmp_path,phase):
 p=Pub(tmp_path,phase=phase);drive(p)
 assert p.uploads==p.writes==0 and p.reads==1


def test_lost_write_switches_to_readonly_no_second_version(tmp_path):
 p=Pub(tmp_path,lost=True);drive(p);drive(p)
 assert p.writes==1 and p.uploads==1


def test_old_base1_observed_ready_waits_without_fake2_or_inventory_bypass(tmp_path):
 p=Pub(tmp_path,phase='PUBLICATION_AMBIGUOUS',versions=(1,1,2));events=[];sleeps=[]
 O.drive_publisher(p,None,emit=events.append,poll_seconds=5,max_wait_seconds=60,sleep=sleeps.append)
 assert p.writes==p.uploads==0 and p.reads==1 and p.infos==3 and sleeps==[5,5]
 assert [e['observed_native_version'] for e in events if 'observed_native_version' in e]==[1,1]


def test_inventory_mismatch_is_hard_failure_without_retry(tmp_path):
 p=Pub(tmp_path,phase='PUBLICATION_AMBIGUOUS',mismatch=True)
 with pytest.raises(ValueError,match='server_inventory_size_mismatch'):drive(p)
 assert p.reads==1 and p.writes==p.uploads==0


def test_explicit_native_rejection_is_preserved_hard_failure(tmp_path):
 p=Pub(tmp_path,phase='PUBLICATION_AMBIGUOUS')
 O.atomic(tmp_path/'actual_publish_response_private.json',{'response':{'error':'synthetic token reuse rejected'}})
 with pytest.raises(ValueError,match='explicitly_rejected'):drive(p)
 assert p.writes==p.uploads==p.reads==p.infos==0


def test_paced_timeout_requires_explicit_resume_no_native_retry(tmp_path):
 p=Pub(tmp_path,phase='PUBLICATION_AMBIGUOUS',versions=(1,1,1,1));ticks=iter([0,0,10,20]);sleeps=[]
 with pytest.raises(TimeoutError):O.drive_publisher(p,None,emit=lambda _:None,poll_seconds=5,max_wait_seconds=20,
  sleep=sleeps.append,clock=lambda:next(ticks))
 assert p.writes==p.uploads==p.reads==0 and p.infos==3 and sleeps==[5,5]


def test_version3_external_change_is_hard_failure(tmp_path):
 p=Pub(tmp_path,phase='PUBLICATION_AMBIGUOUS',versions=(3,))
 with pytest.raises(ValueError,match='unexpected_dataset_version'):drive(p)
 assert p.writes==p.reads==0


def test_upload_failure_never_retries_or_publishes_version(tmp_path):
 p=Pub(tmp_path)
 def fail(_):p.uploads+=1;raise RuntimeError('synthetic ambiguous body upload')
 p.upload_next=fail
 with pytest.raises(RuntimeError):drive(p)
 assert p.uploads==1 and p.writes==p.reads==0


def test_intent_binds_new_work_base1_version2_and_all_original_input_hashes(tmp_path,monkeypatch):
 import json
 H=Path(__file__).resolve().parents[1]/'scripts/stage5_dataset_publish_v3_prepare.py'
 stage5=tmp_path/'compute/stage5';source=stage5/'source/repo-r8/casmi26';source.mkdir(parents=True)
 for key,value in {'S':stage5,'WORK':stage5/'runtime/stage5-dataset-version2-publish-r2',
  'OLD_WORK':stage5/'runtime/stage5-dataset-publish-r1','SOURCE':source,
  'SDK':stage5/'runtime/private-publish/sdk-site','AUTH':stage5/'runtime/private-publish/operator_auth.json',
  'HELPER_SHA':O.sha(H)}.items():monkeypatch.setattr(O,key,value)
 bundle=stage5/'new-formal-fixture';bundle.mkdir()
 path=bundle/'stage5_bundle_manifest.json';path.write_text('{"fixture":true}')
 intent=O.make_intent(bundle_root=bundle,bundle_manifest_sha256=O.sha(path),helper=H,operator_sha256=O.sha(O.__file__),
  old_inventory_sha256='a'*64,old_journal_sha256='b'*64,old_prepared_sha256='c'*64)
 O.atomic(O.WORK/'intent.json',intent,immutable=True)
 assert O.validate_intent(O.WORK/'intent.json')==intent
 assert intent['expected_base_version']==1 and intent['expected_new_version']==2 and intent['delete_old_versions'] is False
 changed={**intent,'expected_new_version':1};O.atomic(O.WORK/'wrong.json',changed,immutable=True)
 with pytest.raises(ValueError):O.validate_intent(O.WORK/'wrong.json')
 before=(O.WORK/'intent.json').read_bytes()
 with pytest.raises(ValueError):O.atomic(O.WORK/'intent.json',{**intent,'old_journal_sha256':'d'*64},immutable=True)
 assert (O.WORK/'intent.json').read_bytes()==before


def test_frozen_CD2_and_v1_helpers_are_preserved():
 root=Path(__file__).resolve().parents[1]
 assert O.sha(root/'scripts/publish_stage4_kaggle.py')=='cd2df7dc41ae185377dc6c8fc707d307f01fcfeb8ccbbc9febf8545f1bfea9d5'
 assert O.sha(Path(__file__).resolve().parents[1]/'scripts/stage5_dataset_publish_prepare.py')=='49a4428b81fb5325aaa8fad741e9549826816d51df063b8c4db79d0fdb53478c'
 assert O.sha(Path(__file__).resolve().parents[1]/'scripts/stage5_direct_dataset_operator.py')=='60678a6a4d30c1efd95924620d61cbcff576a4222a4182c49912f284bc45ca59'
