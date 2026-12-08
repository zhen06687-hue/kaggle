"""Durability tests with real pinned publisher and authored FakeBackend only."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

PROJECT=Path(__file__).resolve().parents[1]
BASE=PROJECT/'scripts'
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
O=load('dataset_operator_test',BASE/'stage5_direct_dataset_operator.py')
H=load('dataset_scope_helper_test',BASE/'stage5_dataset_publish_prepare.py')


@pytest.fixture(autouse=True)
def restore_umask():
    previous=os.umask(0o077)
    yield
    os.umask(previous)


def scope(tmp_path,monkeypatch):
    root=tmp_path/'compute';s=root/'stage5';source=s/'source/repo-r7/casmi26'
    for name,value in {'ROOT':root,'S':s,'WORK':s/'runtime/stage5-dataset-publish-r1','SOURCE':source,
        'SDK':s/'runtime/private-publish/sdk-site','AUTH':s/'runtime/private-publish/operator_auth.json'}.items():
        monkeypatch.setattr(O,name,value)
    source.mkdir(parents=True)
    (source/'scripts').mkdir();(source/'src/utils').mkdir(parents=True)
    shutil.copyfile(PROJECT/'scripts/publish_stage4_kaggle.py',source/'scripts/publish_stage4_kaggle.py')
    shutil.copyfile(PROJECT/'src/utils/kaggle_gcs_endpoint14_policy.py',source/'src/utils/kaggle_gcs_endpoint14_policy.py')
    bundle=s/'formal-unit-fixture';bundle.mkdir()
    (bundle/'payload.txt').write_text('authored fixture, not actual CASMI inference assets\n')
    (bundle/'provenance').mkdir()
    (bundle/'provenance/compliance.json').write_text(json.dumps({'authored_test_fixture':True}))
    files=[{'path':path.relative_to(bundle).as_posix(),'size_bytes':path.stat().st_size,'sha256':H.sha(path)}
        for path in sorted(bundle.rglob('*')) if path.is_file()]
    manifest={'format':'casmi26-stage5-loose-offline-v1','release_stage':'formal',
        'formal_release_evidence_verified':True,'model_scope':'5fold_ensemble','python_target':'3.13',
        'torch_provider':'system_cuda','candidate_count':4230315,'files':files,
        'evidence':{'compliance':'provenance/compliance.json'}}
    path=bundle/'stage5_bundle_manifest.json';path.write_text(json.dumps(manifest))
    O.WORK.mkdir(parents=True)
    intent=O.make_intent(bundle_root=bundle,bundle_manifest_sha256=O.sha(path),helper=BASE/'stage5_dataset_publish_prepare.py',
        operator_sha256=O.sha(O.__file__),reconcile_interval_seconds=5,max_ready_wait_seconds=60)
    O.atomic(O.WORK/'intent.json',intent,immutable=True)
    return intent


def attempt(number):
    O.atomic(O.WORK/'attempts'/f'{number:05d}.launch.json',{'attempt':number,
        'intent_sha256':O.sha(O.WORK/'intent.json')},immutable=True)


class Pub:
    def __init__(self,phase='OFFLINE_PLAN',*,upload_error=False,ambiguous=False,ready=True):
        self.phase=phase;self.upload_error=upload_error;self.ambiguous=ambiguous;self.ready=ready
        self.uploads=self.creates=self.reads=0
    def status(self):return {'status':self.phase,'ready_to_publish':self.phase=='UPLOADING_ASSETS','private_token':'fake-private-must-not-project'}
    def upload_next(self,copy):
        self.uploads+=1
        if self.upload_error:raise RuntimeError('authored ambiguous upload')
        self.phase='UPLOADING_ASSETS';return self.status()
    def publish(self,mode):
        assert mode=='create';self.creates+=1;self.phase='PUBLICATION_AMBIGUOUS' if self.ambiguous else 'PUBLICATION_ACCEPTED'
        if self.ambiguous:raise RuntimeError('authored accepted response lost')
        return self.status()
    def reconcile(self):
        self.reads+=1
        if self.ready:self.phase='DATASET_READY_INVENTORY_VERIFIED'
        return self.status()


def test_fresh_upload_create_once_then_read_only_ready():
    p=Pub();events=[]
    out=O.drive_publisher(p,None,emit=events.append,poll_seconds=5,max_wait_seconds=60,sleep=lambda _:None)
    assert out['status']=='DATASET_READY_INVENTORY_VERIFIED'
    assert (p.uploads,p.creates,p.reads)==(1,1,1)
    assert all('private_token' not in row for row in events)


@pytest.mark.parametrize('phase',sorted(O.PUBLICATION))
def test_existing_publication_never_uploads_or_calls_create(phase):
    p=Pub(phase);O.drive_publisher(p,None,emit=lambda _:None,poll_seconds=5,max_wait_seconds=60)
    assert p.uploads==p.creates==0 and p.reads==1


def test_ambiguous_create_immediately_switches_to_only_read_reconcile():
    p=Pub(ambiguous=True)
    assert O.drive_publisher(p,None,emit=lambda _:None,poll_seconds=5,max_wait_seconds=60)['status']=='DATASET_READY_INVENTORY_VERIFIED'
    assert p.creates==1 and p.reads==1


def test_ambiguous_upload_stops_without_retry_or_create():
    p=Pub(upload_error=True)
    with pytest.raises(RuntimeError):O.drive_publisher(p,None,emit=lambda _:None,poll_seconds=5,max_wait_seconds=60)
    assert p.uploads==1 and p.creates==p.reads==0


def test_paced_processing_timeout_readonly_and_no_automatic_write():
    p=Pub('PUBLICATION_ACCEPTED',ready=False);times=iter([0,0,10,20]);sleeps=[]
    with pytest.raises(TimeoutError):O.drive_publisher(p,None,emit=lambda _:None,poll_seconds=5,
        max_wait_seconds=20,sleep=sleeps.append,clock=lambda:next(times))
    assert p.creates==p.uploads==0 and p.reads==3 and sleeps==[5,5]


def test_gate_failure_never_reads_token_or_authenticates(tmp_path,monkeypatch):
    scope(tmp_path,monkeypatch);attempt(1)
    class InvalidGate:
        def prepare_inputs(self,**kwargs):raise ValueError('authored actual formal gate failure')
    monkeypatch.setattr(O,'load_helper',lambda _:InvalidGate())
    forbidden=[]
    monkeypatch.setattr(O,'read_token',lambda _:forbidden.append('token'))
    monkeypatch.setattr(O,'authenticate',lambda *_:forbidden.append('auth'))
    assert O.run(intent=O.WORK/'intent.json',attempt=1)==1
    assert forbidden==[]
    exit=O.read(O.WORK/'attempts/00001.exit.json')
    assert exit['status']=='FAILED_REQUIRES_OPERATOR_NO_AUTORETRY' and exit['auto_restart_scheduled'] is False
    assert not (O.WORK/'publisher/publisher.json').exists()


def test_auth_file_only_exact_owner0600_single_token_schema(tmp_path,monkeypatch):
    scope(tmp_path,monkeypatch);O.AUTH.parent.mkdir(parents=True,exist_ok=True)
    O.AUTH.write_text(json.dumps({'KAGGLE_API_TOKEN':'authored-not-real'}));O.AUTH.chmod(0o600)
    assert O.read_token(O.AUTH)=='authored-not-real'
    O.AUTH.chmod(0o644)
    with pytest.raises(ValueError,match='owner0600'):O.read_token(O.AUTH)
    O.AUTH.chmod(0o600);O.AUTH.write_text(json.dumps({'KAGGLE_API_TOKEN':'authored-not-real','extra':'no'}))
    with pytest.raises(ValueError,match='single_token'):O.read_token(O.AUTH)


class FakeBackend:
    def __init__(self,P,inventory):self.P=P;self.inventory=inventory;self.info=None;self.creates=self.uploads=0
    def upload_leaf(self,path,asset,*,resume,pending,on_started,on_confirmed):
        self.uploads+=1;d=self.P.digests(path)
        proof={'path':str(path),'token':'authored-not-real-upload-token','create_url':'https://storage.googleapis.com/authored',
            'request':{'name':path.name},'local_sha256':d['sha256'],'local_md5_base64':d['md5_base64'],
            'expected_content_length':asset['size_bytes'],**self.probe_blob({},asset['size_bytes'],d['md5_base64'])}
        on_started(proof);on_confirmed(proof)
    def probe_blob(self,proof,size,md5):return {'state':'COMPLETE','http_status':200,'completion_protocol_verified':True,
        'server_size_metadata_verified':True,'server_reported_size_bytes':size,'server_md5_verified':True}
    def dataset_info(self,ref):return self.info
    def publish_tokens(self,manifest,leaves,*,mode,version_notes=None):
        self.creates+=1;self.info={'ref':manifest['dataset_ref'],'version':1,'is_private':True,'status':'READY',
            'files':[{'name':row['path'],'bytes':row['size_bytes']} for row in manifest['assets']]}
        return {'ref':manifest['dataset_ref']}


def test_real_publisher_journal_root_explicit_second_attempt_never_reuploads_or_recreates(tmp_path,monkeypatch):
    scope(tmp_path,monkeypatch);attempt(1)
    O.AUTH.parent.mkdir(parents=True,exist_ok=True);O.AUTH.write_text(json.dumps({'KAGGLE_API_TOKEN':'authored-not-real'}));O.AUTH.chmod(0o600)
    backend=[None];auth_count=[]
    class Helper:
        def prepare_inputs(self,**kwargs):return H.prepare_inputs(**kwargs,
            release_validator=lambda *_:{'validated':True,'authored_test_fixture_not_actual_science':True})
        def bind_authenticated_api(self,**kwargs):
            P,inventory,receipt=H.load_prepared(kwargs['work'],kwargs['publisher_source'],kwargs['policy_source'],
                expected_inventory_sha256=kwargs['expected_inventory_sha256'])
            if backend[0] is None:backend[0]=FakeBackend(P,inventory)
            pub=P.Publisher(O.WORK/'publisher',inventory,backend=H.StrictCompletionBackend(P,backend[0],O.REF),reserve_bytes=0)
            return pub,H.remote_source_copy(P,receipt['bundle_root']),P
        export_ready_receipt=staticmethod(H.export_ready_receipt)
    monkeypatch.setattr(O,'load_helper',lambda _:Helper())
    monkeypatch.setattr(O,'authenticate',lambda token,work:auth_count.append('authored-no-real-auth') or object())
    assert O.run(intent=O.WORK/'intent.json',attempt=1)==0
    first_uploads=backend[0].uploads
    assert backend[0].creates==1
    assert O.read(O.WORK/'ready/attempt-00001.json')['server_sha256_verified'] is False
    attempt(2)
    assert O.run(intent=O.WORK/'intent.json',attempt=2)==0
    assert backend[0].creates==1 and backend[0].uploads==first_uploads
    assert O.status()['status']=='DATASET_READY_ACTUALLY_VERIFIED'
    assert len(auth_count)==2
    assert 'authored-not-real-upload-token' not in (O.WORK/'progress.safe.json').read_text()


def test_intent_mismatch_and_reusing_attempt_are_rejected(tmp_path,monkeypatch):
    scope(tmp_path,monkeypatch);attempt(1)
    with pytest.raises(ValueError,match='exact_operator_intent'):O.validate_intent(O.WORK/'intent.json','0'*64)
    O.atomic(O.WORK/'attempts/00001.start.json',{'authored_existing_start':True},immutable=True)
    with pytest.raises(ValueError,match='attempt_already_started'):O.run(intent=O.WORK/'intent.json',attempt=1)


def test_launcher_sanitizes_environment_and_requires_explicit_resume(tmp_path,monkeypatch):
    intent=scope(tmp_path,monkeypatch)
    observed=[];monkeypatch.setenv('KAGGLE_API_TOKEN','authored-never-forward')
    monkeypatch.setenv('AUTODL_JUPYTER_URL','authored-never-forward')
    class Process:
        pid=99999999
    def popen(command,**kwargs):observed.append((command,kwargs));return Process()
    monkeypatch.setattr(O.subprocess,'Popen',popen)
    result=O.launch(bundle_root=intent['bundle_root'],bundle_manifest_sha256=intent['bundle_manifest_sha256'],
        helper=intent['helper_path'],operator_sha256=O.sha(O.__file__),reconcile_interval_seconds=5,max_ready_wait_seconds=60)
    assert result['launch_performed'] is True
    assert 'KAGGLE_API_TOKEN' not in observed[0][1]['env'] and 'AUTODL_JUPYTER_URL' not in observed[0][1]['env']
    assert observed[0][1]['env']['PYTHONPATH']==str(O.SDK)+os.pathsep+str(O.SOURCE)
    with pytest.raises(ValueError,match='use_explicit_resume'):
        O.launch(bundle_root=intent['bundle_root'],bundle_manifest_sha256=intent['bundle_manifest_sha256'],
            helper=intent['helper_path'],operator_sha256=O.sha(O.__file__),reconcile_interval_seconds=5,max_ready_wait_seconds=60)
    assert len(observed)==1
    resumed=O.launch(resume=True,intent_sha256=O.sha(O.WORK/'intent.json'))
    assert resumed['attempt']==2 and len(observed)==2
