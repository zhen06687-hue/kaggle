"""Single-leaf disk bounds, crash recovery, native SDK DTOs and private output."""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import time

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/publish_stage4_kaggle.py'
spec = importlib.util.spec_from_file_location('stage4_publisher_test_module', SCRIPT)
P = importlib.util.module_from_spec(spec);sys.modules[spec.name] = P;spec.loader.exec_module(P)
SECRET_TOKEN = 'synthetic-token-not-an-actual-credential'
SECRET_URL = 'https://storage.googleapis.com/upload?upload_id=synthetic-private-session'


@pytest.fixture
def setup(tmp_path):
    content = {'stage4_manifest.json': b'{"kind":"fixture"}',
        'folds/fold_0/embeddings.npy': b'first-index'*19,
        'folds/fold_1/embeddings.npy': b'second-index'*23}
    assets = [{'path': name,'size_bytes': len(raw),'sha256': hashlib.sha256(raw).hexdigest()} for name,raw in content.items()]
    manifest = {'dataset_ref': P.DEFAULT_REF,'title':'CASMI26 Stage4 Private GPU Assets','license_name':'other',
        'bundle_manifest_sha256':assets[0]['sha256'],'assets':assets}
    work = tmp_path/'publisher';backend = FakeBackend(manifest);publisher = P.Publisher(work,manifest,backend,reserve_bytes=0)
    sources=tmp_path/'sources';sources.mkdir()
    for name,raw in content.items():
        path=sources/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
    old_zip=tmp_path/'stage3-runtime.zip';old_zip.write_bytes(b'old archive must remain untouched')
    downloads=[]
    def download(asset,destination):
        assert not any(p.is_file() for p in publisher.transit.rglob('*'))
        downloads.append(asset['path']);destination.write_bytes(content[asset['path']])
    return SimpleNamespace(manifest=manifest,content=content,work=work,backend=backend,publisher=publisher,
        download=download,downloads=downloads,sources=sources,old_zip=old_zip)


class FakeBackend:
    def __init__(self,manifest):
        self.manifest=manifest;self.upload_calls=[];self.body_uploads=0;self.publish_calls=[];self.completed={};self.current=None
        self.failure=None;self.md5s={}
    def upload_leaf(self,path,asset,*,resume,pending,on_started,on_confirmed):
        self.upload_calls.append((asset['path'],resume))
        if resume and pending is None:raise P.PublishError('resumable_state_missing_reconcile_required')
        token=(pending or {}).get('token',SECRET_TOKEN+'-'+str(len(self.completed)))
        start={'path':str(path),'request':{'name':path.name},'token':token,'create_url':SECRET_URL,
            'upload_started_epoch_seconds':int(time.time())}
        on_started(start)
        if token not in self.completed:
            self.body_uploads+=1;self.completed[token]=asset['sha256']
        if self.failure=='after_gcs_before_confirm':self.failure=None;raise RuntimeError(SECRET_URL)
        local=P.digests(path);self.md5s[token]=local['md5_base64']
        proof={**start,'state':'COMPLETE','completion_protocol_verified':True,'http_status':200,
            'expected_content_length':asset['size_bytes'],'local_sha256':asset['sha256'],'server_sha256_verified':False}
        if self.failure=='mutate_source':path.write_bytes(b'changed-source')
        on_confirmed(proof)
        if self.failure=='after_confirm':self.failure=None;raise RuntimeError('lost return after durable confirmation')
    def probe_blob(self,proof,size,md5):
        assert proof['token'] in self.completed
        assert self.md5s.get(proof['token'],md5)==md5
        return {'state':'COMPLETE','completion_protocol_verified':True,'http_status':200,'server_sha256_verified':False}
    def dataset_info(self,ref):return self.current
    def publish_tokens(self,manifest,leaves,*,mode,version_notes):
        self.publish_calls.append((mode,deepcopy(leaves),version_notes))
        version=1 if mode=='create' else self.current['version']+1
        self.current={'ref':manifest['dataset_ref'],'is_private':True,'version':version,'status':'READY',
            'files':[{'name':a['path'],'bytes':a['size_bytes']} for a in manifest['assets']]}
        if self.failure=='lost_create_response':raise RuntimeError(SECRET_URL)
        return {'ref':manifest['dataset_ref'],'status':'accepted'}


def upload_all(s):
    result=s.publisher.plan()
    for _ in s.manifest['assets']:result=s.publisher.upload_next(s.download)
    return result


def test_single_leaf_sequence_verifies_releases_and_preserves_sources_and_old_zip(setup):
    s=setup;before=s.old_zip.read_bytes()
    for n,asset in enumerate(s.manifest['assets'],1):
        result=s.publisher.upload_next(s.download)
        assert result['released_assets']==n and result['local_transit_files']==0
        assert not (s.publisher.transit/asset['path']).exists()
    assert result['ready_to_publish'] and s.backend.body_uploads==3
    assert s.old_zip.read_bytes()==before
    for name,raw in s.content.items():assert (s.sources/name).read_bytes()==raw
    state=P.read_json(s.publisher.journal)
    assert all(row['blob']['completion_protocol_verified'] for row in state['assets'].values())
    assert not s.publisher.journal.stat().st_mode&0o077
    assert SECRET_TOKEN not in json.dumps(s.publisher.status()) and SECRET_URL not in json.dumps(s.publisher.status())


def test_complete_gcs_before_journal_callback_is_resumed_without_uploading_body_twice(setup):
    s=setup;s.backend.failure='after_gcs_before_confirm'
    with pytest.raises(P.PublishError,match='leaf_transfer'):s.publisher.upload_next(s.download)
    assert (s.publisher.transit/s.manifest['assets'][0]['path']).exists()
    assert s.backend.body_uploads==1
    result=s.publisher.upload_next(s.download)
    assert result['released_assets']==1 and s.backend.body_uploads==1 and s.downloads==[s.manifest['assets'][0]['path']]
    assert s.backend.upload_calls[-1][1] is True


def test_durable_completion_followed_by_lost_return_does_not_repeat_sdk_upload(setup):
    s=setup;s.backend.failure='after_confirm'
    with pytest.raises(P.PublishError):s.publisher.upload_next(s.download)
    assert P.read_json(s.publisher.journal)['assets'][s.manifest['assets'][0]['path']]['status']=='GCS_CONFIRMED'
    assert s.publisher.upload_next(s.download)['released_assets']==1
    assert len(s.backend.upload_calls)==1


def test_crash_after_file_unlink_can_finish_release_from_confirmed_journal(setup,monkeypatch):
    s=setup;original=s.publisher._release
    def crash(state,asset):
        (s.publisher.transit/asset['path']).unlink();raise RuntimeError('crash after unlink')
    monkeypatch.setattr(s.publisher,'_release',crash)
    with pytest.raises(P.PublishError):s.publisher.upload_next(s.download)
    monkeypatch.setattr(s.publisher,'_release',original)
    assert s.publisher.upload_next(s.download)['released_assets']==1 and len(s.backend.upload_calls)==1


def test_upload_started_without_any_session_identity_stays_ambiguous(setup):
    s=setup
    def fail_without_start(*args,**kwargs):raise RuntimeError('response lost before session was persisted')
    s.backend.upload_leaf=fail_without_start
    with pytest.raises(P.PublishError):s.publisher.upload_next(s.download)
    state=P.read_json(s.publisher.journal);entry=state['assets'][s.manifest['assets'][0]['path']]
    assert entry['status']=='UPLOAD_STARTED' and not entry.get('pending_blob')
    assert (s.publisher.transit/s.manifest['assets'][0]['path']).exists()
    def refuse(path,asset,**kwargs):
        assert kwargs['resume'] and kwargs['pending'] is None
        raise P.PublishError('resumable_state_missing_reconcile_required')
    s.backend.upload_leaf=refuse
    with pytest.raises(P.PublishError,match='state_missing'):s.publisher.upload_next(s.download)
    assert not s.backend.publish_calls


def test_wrong_download_sha_or_changed_during_upload_never_deletes_or_publishes(setup):
    s=setup
    def bad(asset,path):path.write_bytes(b'not the expected content')
    with pytest.raises(P.PublishError,match='sha256'):s.publisher.upload_next(bad)
    assert len(s.backend.upload_calls)==0 and any(s.publisher.transit.rglob('*.json'))
    # A new independent journal tests mutation AFTER a valid transfer starts.
    s.publisher=P.Publisher(s.work.parent/'other',s.manifest,s.backend,reserve_bytes=0)
    s.backend.failure='mutate_source'
    with pytest.raises(P.PublishError,match='sha256'):
        s.publisher.upload_next(lambda asset,path:path.write_bytes(s.content[asset['path']]))
    assert (s.publisher.transit/s.manifest['assets'][0]['path']).exists() and not s.backend.publish_calls


def test_insufficient_disk_stops_before_download_and_preserves_old_archive(setup,monkeypatch):
    s=setup;monkeypatch.setattr(P.shutil,'disk_usage',lambda p:SimpleNamespace(free=0))
    with pytest.raises(P.PublishError,match='insufficient_space'):s.publisher.upload_next(s.download)
    assert not s.downloads and s.old_zip.exists()


def test_foreign_transit_file_and_symlink_download_are_never_deleted_or_chmodded(setup):
    s=setup;P.private_dir(s.publisher.transit);foreign=s.publisher.transit/'foreign.bin';foreign.write_bytes(b'foreign');foreign.chmod(0o600)
    with pytest.raises(P.PublishError,match='multiple_transit'):s.publisher.upload_next(s.download)
    assert foreign.read_bytes()==b'foreign'
    foreign.unlink();before=s.old_zip.stat().st_mode
    def symlink(asset,path):path.symlink_to(s.old_zip)
    with pytest.raises(P.PublishError,match='symlink'):s.publisher.upload_next(symlink)
    assert s.old_zip.stat().st_mode==before and s.old_zip.read_bytes()==b'old archive must remain untouched'


def test_publish_native_create_once_and_only_ready_inventory_is_called_verified(setup):
    s=setup;upload_all(s);result=s.publisher.publish()
    assert result['status']=='DATASET_READY_INVENTORY_VERIFIED' and result['dataset_version']==1
    assert result['server_file_sizes_verified'] and result['server_sha256_verified'] is False
    assert len(s.backend.publish_calls)==1
    assert s.publisher.publish()['status']=='DATASET_READY_INVENTORY_VERIFIED'
    assert len(s.backend.publish_calls)==1


def test_lost_create_response_is_reconciled_read_only_not_created_again(setup):
    s=setup;upload_all(s);s.backend.failure='lost_create_response'
    with pytest.raises(P.PublishError,match='ambiguous'):s.publisher.publish()
    assert P.read_json(s.publisher.journal)['publication']['status']=='PUBLICATION_AMBIGUOUS'
    assert s.publisher.publish()['status']=='DATASET_READY_INVENTORY_VERIFIED'
    assert len(s.backend.publish_calls)==1


def test_ambiguous_create_with_absent_dataset_never_retries_native_create(setup):
    s=setup;upload_all(s)
    def unknown(*args,**kwargs):s.backend.publish_calls.append(('unknown',[],None));raise RuntimeError('timeout')
    s.backend.publish_tokens=unknown
    with pytest.raises(P.PublishError):s.publisher.publish()
    assert s.publisher.publish()['status']=='PUBLICATION_AMBIGUOUS'
    assert len(s.backend.publish_calls)==1


def test_existing_dataset_is_not_overwritten_create_and_version_keeps_old_versions(setup):
    s=setup;upload_all(s);s.backend.current={'ref':P.DEFAULT_REF,'version':1,'is_private':True,'status':'READY','files':[]}
    with pytest.raises(P.PublishError,match='target_absent'):s.publisher.publish()
    result=s.publisher.publish(mode='version',expected_base_version=1,version_notes='New verified Stage4 bundle')
    assert result['dataset_version']==2
    assert P.read_json(s.publisher.journal)['publication']['delete_old_versions'] is False
    assert s.backend.publish_calls[0][0]=='version'


@pytest.mark.parametrize('override', [{'is_private':False},{'version':2},{'files':[]},
    {'files':[{'name':'stage4_manifest.json','bytes':True}]}])
def test_ready_reconciliation_rejects_privacy_version_inventory_or_typed_size_mismatch(setup,override):
    s=setup;upload_all(s)
    def accept_without_ready(manifest,leaves,**kwargs):
        s.backend.current={'ref':P.DEFAULT_REF,'version':1,'is_private':True,'status':'READY',
            'files':[{'name':a['path'],'bytes':a['size_bytes']} for a in s.manifest['assets']]}
        s.backend.current.update(override)
        return {'ref':P.DEFAULT_REF}
    s.backend.publish_tokens=accept_without_ready
    with pytest.raises(P.PublishError):s.publisher.publish()


def test_inventory_change_or_stage3_target_is_rejected_before_any_mutation(setup):
    s=setup;s.publisher.upload_next(s.download);changed=deepcopy(s.manifest);changed['assets'][0]['sha256']='0'*64
    # Keep bundle-self binding valid, then reject mismatch against existing journal.
    changed['bundle_manifest_sha256']='0'*64
    other=P.Publisher(s.work,changed,s.backend,reserve_bytes=0)
    with pytest.raises(P.PublishError,match='journal_binding'):other.upload_next(s.download)
    changed=deepcopy(s.manifest);changed['dataset_ref']='zgs6666/casmi26-stage3-private-gpu-assets'
    with pytest.raises(P.PublishError,match='stage4'):P.Publisher(s.work,changed)


@pytest.mark.parametrize('name',['../secret','a/../../b','/absolute','a//b','a\\b','./a','a/./b'])
def test_unsafe_asset_paths_fail_closed(name):
    with pytest.raises(P.PublishError):P.asset_path(name)


def test_offline_cli_does_not_construct_backend_or_create_work_dir(setup,monkeypatch,capsys):
    s=setup;inventory=s.work.parent/'inventory.json';inventory.write_text(json.dumps(s.manifest))
    def forbidden(*args,**kwargs):raise AssertionError('API authentication forbidden in offline plan')
    monkeypatch.setattr(P,'OfficialBackend',forbidden)
    assert P.main(['publish','--inventory',str(inventory),'--work-dir',str(s.work)])==0
    out=capsys.readouterr();assert json.loads(out.out)['network_executed'] is False and not s.work.exists()


def test_cli_failure_never_prints_raw_tokens_urls_or_unknown_exception_text(setup,monkeypatch,capsys):
    s=setup;inventory=s.work.parent/'inventory.json';inventory.write_text(json.dumps(s.manifest))
    def dangerous(*args,**kwargs):
        print(SECRET_TOKEN+' '+SECRET_URL)
        raise RuntimeError(SECRET_TOKEN+' '+SECRET_URL)
    monkeypatch.setattr(P,'OfficialBackend',dangerous)
    assert P.main(['publish','--inventory',str(inventory),'--work-dir',str(s.work),'--execute'])==1
    captured=capsys.readouterr();text=captured.err+captured.out
    assert SECRET_TOKEN not in text and SECRET_URL not in text and 'RuntimeError' in text


@pytest.mark.parametrize('value',[True,False,0,-1,'0','-1','1.0',1.0,None])
def test_native_versions_reject_ambiguous_or_nonpositive_values(value):
    with pytest.raises(P.PublishError):P.positive_id(value)


def test_native_ref_and_versions_accept_only_unambiguous_actual_sdk_forms():
    assert P.positive_id('3')==3
    assert P.canonical_ref('/datasets/'+P.DEFAULT_REF,'https://www.kaggle.com/datasets/'+P.DEFAULT_REF)==P.DEFAULT_REF
    with pytest.raises(P.PublishError):P.canonical_ref(P.DEFAULT_REF,'https://evil.invalid/datasets/'+P.DEFAULT_REF)
    with pytest.raises(P.PublishError):P.canonical_ref(P.DEFAULT_REF,'https://www.kaggle.com/datasets/'+P.DEFAULT_REF+'?token=synthetic')


def native_types():
    return pytest.importorskip('kagglesdk.datasets.types.dataset_api_service')


def test_real_sdk_directory_tree_retains_nested_duplicate_basenames():
    native_types()
    files,dirs=P.OfficialBackend.native_file_tree([{'path':'manifest.json','token':'root'},
        {'path':'fold_0/embeddings.npy','token':'fold0'},{'path':'fold_1/embeddings.npy','token':'fold1'}])
    assert [f.token for f in files]==['root']
    assert [d.name for d in dirs]==['fold_0','fold_1']
    assert [d.files[0].token for d in dirs]==['fold0','fold1']
    assert dirs[0].to_dict()['name']=='fold_0'


def test_real_sdk_native_create_and_version_use_tokens_and_explicit_private_no_delete(setup):
    T=native_types();requests=[]
    def create(request):
        requests.append(request);response=T.ApiCreateDatasetResponse();response.ref=P.DEFAULT_REF
        response.url='https://www.kaggle.com/datasets/'+P.DEFAULT_REF;response.status='accepted';return response
    @contextmanager
    def client():yield SimpleNamespace(datasets=SimpleNamespace(dataset_api_client=SimpleNamespace(create_dataset=create,create_dataset_version=create)))
    api=SimpleNamespace(get_config_value=lambda name:'zgs6666',build_kaggle_client=client)
    backend=P.OfficialBackend(setup.work,api)
    leaves=[{'path':a['path'],'token':'token'+str(i)} for i,a in enumerate(setup.manifest['assets'])]
    manifest=P.normalize_manifest(setup.manifest)
    backend.publish_tokens(manifest,leaves,mode='create')
    backend.publish_tokens(manifest,leaves,mode='version',version_notes='new')
    assert requests[0].is_private is True and requests[0].license_name=='other'
    assert requests[0].to_dict()['isPrivate'] is True
    assert requests[1].body.delete_old_versions is False
    assert requests[1].body.to_dict(ignore_defaults=False)['deleteOldVersions'] is False
    assert len(requests[0].files)==1 and len(requests[0].directories)==1


class NativeContext:
    registry={}
    events=[]
    def __init__(self,no_resume=False):self.files=[]
    def __enter__(self):return self
    def __exit__(self,kind,value,tb):
        if kind is None:
            self.events.append('sdk_cleanup')
            for f in self.files:self.registry.pop(f.path,None)
    def new_resumable_file_upload(self,path,request):
        old=self.registry.get(path)
        f=SimpleNamespace(path=path,start_blob_upload_request=request,timestamp=int(time.time()),
            can_resume=old is not None,start_blob_upload_response=old['response'] if old else None)
        if old:f.timestamp=old['timestamp']
        def initiated(response):
            f.can_resume=True;f.start_blob_upload_response=response
            self.registry[path]={'response':response,'timestamp':f.timestamp,'request':request.to_dict()}
        def completed():self.events.append('sdk_completed')
        f.upload_initiated=initiated;f.upload_completed=completed;self.files.append(f);return f


class NativeResult:
    COMPLETE='complete'
    INCOMPLETE='incomplete'


class NativeAPI:
    def __init__(self):
        self.starts=[];self.bodies=[];self.complete=False;self.outcome=NativeResult.COMPLETE;self.lose_start=False
        self.drop_body_response=False
    @contextmanager
    def build_kaggle_client(self):
        B=pytest.importorskip('kagglesdk.blobs.types.blob_api_service')
        def start(request):
            self.starts.append(request)
            if self.lose_start:raise RuntimeError('lost response before token was persisted')
            r=B.ApiStartBlobUploadResponse();r.token=SECRET_TOKEN;r.create_url=SECRET_URL;return r
        yield SimpleNamespace(blobs=SimpleNamespace(blob_api_client=SimpleNamespace(start_blob_upload=start)))
    def upload_complete(self,path,url,quiet,resume):
        self.bodies.append({'path':path,'url':url,'quiet':quiet,'resume':resume});self.complete=True
        return NativeResult.INCOMPLETE if self.drop_body_response else self.outcome
    def probe(self,url,size,md5):
        return {'state':'COMPLETE' if self.complete else 'INCOMPLETE','completion_protocol_verified':self.complete,
            'http_status':200 if self.complete else 308,'expected_content_length':size,'server_sha256_verified':False}


def native_publisher(s):
    native_types();NativeContext.registry={};NativeContext.events=[]
    api=NativeAPI();backend=P.OfficialBackend(s.work,api,context_factory=NativeContext,
        upload_result=NativeResult,gcs_probe=api.probe)
    return P.Publisher(s.work,s.manifest,backend,reserve_bytes=0),api,backend


def test_real_sdk_blob_request_and_durable_confirmation_precede_context_cleanup(setup):
    s=setup;s.publisher,api,backend=native_publisher(s)
    result=s.publisher.upload_next(s.download)
    assert result['released_assets']==1 and len(api.starts)==len(api.bodies)==1
    req=api.starts[0]
    assert req.name=='stage4_manifest.json' and req.content_length==s.manifest['assets'][0]['size_bytes']
    assert req.to_dict()['type']=='DATASET'
    assert req.last_modified_epoch_seconds>0 and api.bodies[0]['resume'] is False
    journal=P.read_json(s.publisher.journal);entry=journal['assets']['stage4_manifest.json']
    assert entry['status']=='LOCAL_RELEASED' and entry['blob']['token']==SECRET_TOKEN
    assert NativeContext.events==['sdk_completed','sdk_cleanup']
    assert not NativeContext.registry


def test_native_completed_gcs_with_lost_body_response_resumes_without_second_body(setup):
    s=setup;s.publisher,api,backend=native_publisher(s);api.drop_body_response=True
    with pytest.raises(P.PublishError,match='not_complete'):s.publisher.upload_next(s.download)
    assert len(api.starts)==len(api.bodies)==1 and NativeContext.registry
    result=s.publisher.upload_next(s.download)
    assert result['released_assets']==1 and len(api.starts)==len(api.bodies)==1
    assert not NativeContext.registry


def test_native_missing_sdk_file_can_recover_from_exact_durable_pending_session_not_new_start(setup):
    s=setup;s.publisher,api,backend=native_publisher(s);api.drop_body_response=True
    with pytest.raises(P.PublishError):s.publisher.upload_next(s.download)
    NativeContext.registry.clear()
    assert s.publisher.upload_next(s.download)['released_assets']==1
    assert len(api.starts)==len(api.bodies)==1


def test_native_lost_start_response_cannot_blindly_start_again(setup):
    s=setup;s.publisher,api,backend=native_publisher(s);api.lose_start=True
    with pytest.raises(P.PublishError):s.publisher.upload_next(s.download)
    assert len(api.starts)==1 and not api.bodies
    with pytest.raises(P.PublishError,match='state_missing'):s.publisher.upload_next(s.download)
    assert len(api.starts)==1 and (s.publisher.transit/'stage4_manifest.json').exists()


def test_native_unknown_gcs_completion_preserves_local_leaf(setup):
    s=setup;s.publisher,api,backend=native_publisher(s)
    backend.gcs_probe=lambda *args:{'state':'INCOMPLETE','completion_protocol_verified':False}
    with pytest.raises(P.PublishError,match='gcs_completion'):s.publisher.upload_next(s.download)
    assert (s.publisher.transit/'stage4_manifest.json').exists()


def response_session(monkeypatch,code,metadata,headers=None):
    calls=[]
    class Session:
        auth='must be cleared'
        headers={}
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def put(self,url,**kwargs):
            calls.append({'url':url,'auth':self.auth,**kwargs})
            def body():
                if metadata is None:raise ValueError('no JSON metadata')
                return metadata
            return SimpleNamespace(status_code=code,headers=headers or {},json=body)
    import requests
    monkeypatch.setattr(requests,'Session',Session)
    return calls


def test_gcs_query_uses_no_kaggle_auth_and_never_claims_server_sha(monkeypatch,setup):
    calls=response_session(monkeypatch,200,{'size':'12','md5Hash':'fixture-digest'})
    backend=P.OfficialBackend(setup.work,api=SimpleNamespace())
    proof=backend._probe(SECRET_URL,12,'fixture-digest')
    assert proof['completion_protocol_verified'] and proof['server_size_metadata_verified'] and proof['server_md5_verified']
    assert proof['server_sha256_verified'] is False
    assert isinstance(calls[0]['auth'],P._NoForwardedAuth)
    prepared=SimpleNamespace(headers={'Authorization':'must-not-forward','Other':'retained'})
    calls[0]['auth'](prepared)
    assert 'Authorization' not in prepared.headers and prepared.headers['Other']=='retained'
    assert calls[0]['headers']=={'Content-Length':'0','Content-Range':'bytes */12'}
    assert calls[0]['allow_redirects'] is False and calls[0]['timeout']==(15,60)


@pytest.mark.parametrize('code,metadata',[(200,{'size':'11'}),(200,{'size':True}),(201,{'size':'12','md5Hash':'wrong'}),(404,{})])
def test_gcs_wrong_size_digest_or_expired_session_is_not_complete(monkeypatch,setup,code,metadata):
    response_session(monkeypatch,code,metadata)
    backend=P.OfficialBackend(setup.work,api=SimpleNamespace())
    with pytest.raises(P.PublishError):backend._probe(SECRET_URL,12,'fixture-digest')


def test_gcs_308_is_explicit_incomplete_and_completed_empty_metadata_is_protocol_only(monkeypatch,setup):
    backend=P.OfficialBackend(setup.work,api=SimpleNamespace())
    response_session(monkeypatch,308,{})
    assert backend._probe(SECRET_URL,12,None)['completion_protocol_verified'] is False
    response_session(monkeypatch,200,None)
    proof=backend._probe(SECRET_URL,12,None)
    assert proof['completion_protocol_verified'] and proof['server_size_metadata_verified'] is False
    assert proof['server_md5_verified'] is False and proof['server_sha256_verified'] is False


def test_interrupted_parallel_partial_resumes_without_requiring_an_extra_full_leaf_of_disk(setup,monkeypatch):
    s=setup;calls=[]
    def interrupted(asset,path):
        calls.append(asset['path']);partial=path.with_name(path.name+'.parallel.partial');side=path.with_name(path.name+'.parallel.partial.json')
        if not partial.exists():
            partial.write_bytes(s.content[asset['path']]);side.write_text('{"fixture":"owned resume state"}')
            raise RuntimeError('download connection interrupted before atomic rename')
        partial.replace(path);side.unlink()
    with pytest.raises(P.PublishError):s.publisher.upload_next(interrupted)
    monkeypatch.setattr(P.shutil,'disk_usage',lambda p:SimpleNamespace(free=0))
    assert s.publisher.upload_next(interrupted)['released_assets']==1
    assert len(calls)==2 and s.backend.body_uploads==1


def test_native_token_inventory_cannot_drop_assets_or_target_stage3(setup):
    native_types();backend=P.OfficialBackend(setup.work,api=SimpleNamespace(get_config_value=lambda k:'zgs6666'))
    manifest=P.normalize_manifest(setup.manifest)
    with pytest.raises(P.PublishError,match='token_inventory'):backend.publish_tokens(manifest,[],mode='create')
    manifest['dataset_ref']='zgs6666/casmi26-stage3-private-gpu-assets'
    with pytest.raises(P.PublishError,match='stage4'):backend.publish_tokens(manifest,[],mode='create')


def test_programmatic_publisher_suppresses_backend_read_progress_with_sensitive_text(setup,capsys):
    s=setup;upload_all(s)
    original=s.backend.dataset_info
    def noisy(ref):
        print(SECRET_URL+' '+SECRET_TOKEN)
        return original(ref)
    s.backend.dataset_info=noisy
    s.publisher.publish()
    output=capsys.readouterr();assert not output.out and not output.err


def dataset_api(setup,*,denied=False,owned_pages=None,username='zgs6666',file_pages=None):
    T=native_types();requests=[];tree_requests=[]
    native=T.ApiDataset.from_dict({'ref':P.DEFAULT_REF,'isPrivate':True,'currentVersionNumber':'1'})
    @contextmanager
    def client():
        def get(request):
            requests.append(request)
            if denied:
                import requests as rq
                error=rq.exceptions.HTTPError('private denial '+SECRET_URL);error.response=SimpleNamespace(status_code=403);raise error
            return native
        def tree(request):
            tree_requests.append(request)
            if file_pages is not None:
                page=file_pages[0 if not request.page_token else int(request.page_token)]
                page.directories=[];return page
            from kagglesdk.datasets.databundles.types.databundle_api_types import ApiDirectoryContent
            files=[];directories=set()
            for asset in setup.manifest['assets']:
                path=Path(asset['path']);prefix=request.path+'/' if request.path else ''
                if not asset['path'].startswith(prefix):continue
                rest=asset['path'][len(prefix):]
                if '/' in rest:directories.add(rest.split('/')[0])
                else:files.append({'name':path.name,'totalBytes':str(asset['size_bytes'])})
            return ApiDirectoryContent.from_dict({'files':files,'directories':[{'name':name} for name in sorted(directories)]})
        yield SimpleNamespace(datasets=SimpleNamespace(dataset_api_client=SimpleNamespace(get_dataset=get,list_tree_dataset_files=tree)))
    api=SimpleNamespace(build_kaggle_client=client,get_config_value=lambda name:username,
        dataset_list=lambda mine,page:(owned_pages or [[]])[page-1],
        dataset_status=lambda ref,format:json.dumps({'status':'ready','current_version_number':'1'}),
        tree_requests=tree_requests)
    return api,requests


def test_native_dataset_ready_read_uses_actual_metadata_inventory_and_digit_strings(setup):
    api,calls=dataset_api(setup);backend=P.OfficialBackend(setup.work,api)
    info=backend.dataset_info(P.DEFAULT_REF)
    proof=P.verify_ready(info,P.normalize_manifest(setup.manifest),1)
    assert proof['server_file_sizes_verified'] and proof['server_sha256_verified'] is False
    assert calls[0].owner_slug=='zgs6666' and calls[0].dataset_slug=='casmi26-stage4-private-gpu-assets'
    assert len(calls)==2 and {r.path for r in api.tree_requests}=={'','folds','folds/fold_0','folds/fold_1'}
    assert all(r.dataset_version_number==1 for r in api.tree_requests)


def test_missing_owned_dataset_403_requires_complete_positive_owner_listing(setup):
    pages=[[SimpleNamespace(ref='zgs6666/some-existing-private-dataset')],[]]
    api,_=dataset_api(setup,denied=True,owned_pages=pages)
    assert P.OfficialBackend(setup.work,api).dataset_info(P.DEFAULT_REF) is None
    api,_=dataset_api(setup,denied=True,owned_pages=[[]])
    with pytest.raises(P.PublishError,match='identity_unproven'):P.OfficialBackend(setup.work,api).dataset_info(P.DEFAULT_REF)
    api,_=dataset_api(setup,denied=True,owned_pages=[[SimpleNamespace(ref=P.DEFAULT_REF)],[]])
    with pytest.raises(Exception):P.OfficialBackend(setup.work,api).dataset_info(P.DEFAULT_REF)


def test_native_dataset_read_rejects_wrong_auth_owner_or_stalled_file_listing(setup):
    api,_=dataset_api(setup,username='different-user')
    with pytest.raises(P.PublishError,match='owner_not_proven'):P.OfficialBackend(setup.work,api).dataset_info(P.DEFAULT_REF)
    pages=[SimpleNamespace(files=[],error_message='',next_page_token='1'),
        SimpleNamespace(files=[],error_message='',next_page_token='1')]
    api,_=dataset_api(setup,file_pages=pages)
    with pytest.raises(P.PublishError,match='listing_stalled'):P.OfficialBackend(setup.work,api).dataset_info(P.DEFAULT_REF)


def test_reconcile_does_not_claim_local_sha_proof_from_corrupted_asset_journal(setup):
    s=setup;upload_all(s);s.publisher.publish()
    state=P.read_json(s.publisher.journal);state['assets'][s.manifest['assets'][0]['path']]['local_sha256']='0'*64
    P.write_json(s.publisher.journal,state)
    with pytest.raises(P.PublishError,match='verification_state_invalid'):s.publisher.reconcile()
    assert len(s.backend.publish_calls)==1


def test_public_projection_does_not_copy_unknown_private_verification_fields(setup):
    s=setup;upload_all(s);s.publisher.publish()
    state=P.read_json(s.publisher.journal)
    state['publication']['verification']['private_signed_upload_url']=SECRET_URL
    state['publication']['verification']['token']=SECRET_TOKEN
    P.write_json(s.publisher.journal,state)
    public=s.publisher.status()
    assert public['status']=='DATASET_READY_INVENTORY_VERIFIED'
    assert SECRET_URL not in json.dumps(public) and SECRET_TOKEN not in json.dumps(public)
    state['publication']['status']=SECRET_URL
    P.write_json(s.publisher.journal,state)
    with pytest.raises(P.PublishError,match='invalid_private_publication_status'):s.publisher.status()


def test_atomic_download_rename_then_crash_cleans_only_owned_current_sidecars(setup):
    s=setup
    def rename_then_crash(asset,path):
        path.write_bytes(s.content[asset['path']])
        path.with_name(path.name+'.parallel.partial.json').write_text('{"owned":"current leaf"}')
        raise RuntimeError('connection lost after atomic rename')
    with pytest.raises(P.PublishError):s.publisher.upload_next(rename_then_crash)
    assert s.publisher.upload_next(s.download)['released_assets']==1
    assert s.publisher.upload_next(s.download)['released_assets']==2
    assert not any('partial' in p.name for p in s.publisher.transit.rglob('*'))


def test_release_syncs_transit_directory_before_local_released_commit(setup,monkeypatch):
    s=setup;events=[];original_save=s.publisher._save
    monkeypatch.setattr(P,'fsync_directory',lambda path:events.append(('fsync',path)))
    def save(state):
        if state['assets']['stage4_manifest.json']['status']=='LOCAL_RELEASED':events.append(('commit',None))
        return original_save(state)
    monkeypatch.setattr(s.publisher,'_save',save)
    s.publisher.upload_next(s.download)
    assert events[-2:]==[('fsync',s.publisher.transit),('commit',None)]


def test_repeated_publish_wraps_read_failure_without_changing_ready_record(setup):
    s=setup;upload_all(s);s.publisher.publish()
    def fail(ref):raise RuntimeError(SECRET_URL+' '+SECRET_TOKEN)
    s.backend.dataset_info=fail
    with pytest.raises(P.PublishError,match='read_only_reconciliation_failed') as captured:s.publisher.publish()
    assert SECRET_URL not in str(captured.value) and SECRET_TOKEN not in str(captured.value)
    assert P.read_json(s.publisher.journal)['publication']['status']=='DATASET_READY_INVENTORY_VERIFIED'
    assert len(s.backend.publish_calls)==1


@pytest.mark.parametrize('current',[None,{'status':'PROCESSING'}])
def test_live_reconciliation_never_returns_stale_ready_after_target_disappears_or_changes(setup,current):
    s=setup;upload_all(s);s.publisher.publish();s.backend.current=current
    with pytest.raises(P.PublishError,match='no_longer_ready'):s.publisher.reconcile()


def test_dataset_status_version_mismatch_is_not_ready_proof(setup):
    api,_=dataset_api(setup)
    api.dataset_status=lambda ref,format:json.dumps({'status':'ready','current_version_number':'2'})
    with pytest.raises(P.PublishError,match='version_changed'):P.OfficialBackend(setup.work,api).dataset_info(P.DEFAULT_REF)
    assert not api.tree_requests


def test_dataset_metadata_change_during_pinned_tree_traversal_is_rejected(setup):
    api,_=dataset_api(setup);original=api.build_kaggle_client;calls=[]
    @contextmanager
    def client():
        with original() as native:
            get=native.datasets.dataset_api_client.get_dataset
            def changed(request):
                result=get(request);calls.append(1)
                if len(calls)>1:result._current_version_number='2'
                return result
            native.datasets.dataset_api_client.get_dataset=changed
            yield native
    api.build_kaggle_client=client
    with pytest.raises(P.PublishError,match='changed_during_inventory'):P.OfficialBackend(setup.work,api).dataset_info(P.DEFAULT_REF)
    assert all(request.dataset_version_number==1 for request in api.tree_requests)


def test_gcs_header_md5_is_checked_when_json_metadata_is_missing(setup,monkeypatch):
    backend=P.OfficialBackend(setup.work,api=SimpleNamespace())
    response_session(monkeypatch,200,None,{'x-goog-hash':'crc32c=ignored,md5=wrong'})
    with pytest.raises(P.PublishError,match='md5_mismatch'):backend._probe(SECRET_URL,12,'expected')
    response_session(monkeypatch,200,None,{'x-goog-hash':'crc32c=ignored, md5=expected=='})
    assert backend._probe(SECRET_URL,12,'expected==')['server_md5_verified']


@pytest.mark.parametrize('url',['https://evil.invalid/upload','http://storage.googleapis.com/upload',
    'https://storage.googleapis.com:444/upload','https://user@storage.googleapis.com/upload',SECRET_URL+'#fragment'])
def test_signed_upload_uri_rejects_other_hosts_and_unsafe_forms(url):
    with pytest.raises(P.PublishError,match='invalid_signed_upload_session'):P.gcs_session_url(url)


def test_sdk_upload_sessions_disable_netrc_and_redirects_and_restore_factory(monkeypatch):
    import requests
    calls=[]
    class Session:
        def __init__(self):self.auth=None;self.headers={'Authorization':'must-clear'}
        def request(self,method,url,**kwargs):calls.append((method,url,kwargs));return 'fixture'
        def put(self,url,**kwargs):return self.request('PUT',url,**kwargs)
    monkeypatch.setattr(requests,'Session',Session)
    with P.secure_sdk_upload_sessions(SECRET_URL):
        session=requests.Session()
        assert isinstance(session.auth,P._NoForwardedAuth) and not session.headers
        assert session.put(SECRET_URL,data=b'fixture')=='fixture'
        assert calls[0][2]['allow_redirects'] is False
        assert calls[0][2]['timeout']==(15,180)
        with pytest.raises(P.PublishError,match='outside_signed_session'):session.put('https://evil.invalid/upload')
    assert requests.Session is Session and len(calls)==1


def test_native_mutation_session_refuses_redirect_without_resending(setup):
    calls=[]
    def send(request,**options):calls.append(options);return SimpleNamespace(status_code=307)
    session=SimpleNamespace(send=send)
    http=SimpleNamespace(_verbose=True,_session=session,_init_session=lambda:None)
    @contextmanager
    def client():yield SimpleNamespace(http_client=http)
    backend=P.OfficialBackend(setup.work,api=SimpleNamespace(build_kaggle_client=client))
    with backend._native_client() as native:
        with pytest.raises(P.PublishError,match='native_redirect_refused'):
            native.http_client._session.send(SimpleNamespace(url='https://api.kaggle.com/v1/native'))
    assert len(calls)==1 and calls[0]['allow_redirects'] is False and calls[0]['timeout']==(15,120)
    assert session.send is send and http._verbose is False


def test_programmatic_auth_is_quiet_and_rejects_verbose_modes(setup,monkeypatch,capsys):
    from types import ModuleType
    module=ModuleType('kaggle.api.kaggle_api_extended')
    class API:
        args=['--verbose','-v','--fixture']
        def __init__(self):
            assert 'VERBOSE' not in os.environ and 'VERBOSE_OUTPUT' not in os.environ
            print(SECRET_TOKEN)
        def authenticate(self):print(SECRET_URL)
    module.KaggleApi=API
    monkeypatch.setitem(sys.modules,'kaggle',ModuleType('kaggle'))
    monkeypatch.setitem(sys.modules,'kaggle.api',ModuleType('kaggle.api'))
    monkeypatch.setitem(sys.modules,'kaggle.api.kaggle_api_extended',module)
    monkeypatch.setenv('VERBOSE','true');monkeypatch.setenv('VERBOSE_OUTPUT','1')
    backend=P.OfficialBackend(setup.work)
    captured=capsys.readouterr();assert not captured.out and not captured.err
    assert backend.api.args==['--fixture']
