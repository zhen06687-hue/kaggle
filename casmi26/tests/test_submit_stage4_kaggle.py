"""Offline transaction, full400 validation, SDK DTO and privacy regressions."""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest

SCRIPT=Path(__file__).resolve().parents[1]/'scripts/submit_stage4_kaggle.py'
spec=importlib.util.spec_from_file_location('stage4_submit_tests',SCRIPT)
S=importlib.util.module_from_spec(spec);sys.modules[spec.name]=S;spec.loader.exec_module(S)
PROJECT=SCRIPT.parents[1]
TOKEN='synthetic-sensitive-token-for-offline-tests'
URL='https://private.invalid/?token=synthetic-private-test-value'


def private_json(path,value):
    path.write_text(json.dumps(value,sort_keys=True));path.chmod(0o600)


class FakePublisher:
    def __init__(self,inventory):self.manifest=S.P.normalize_manifest(inventory);self.version=1;self.ready=True;self.calls=0
    def reconcile(self):
        self.calls+=1
        return {'status':'DATASET_READY_INVENTORY_VERIFIED' if self.ready else 'PUBLICATION_ACCEPTED',
            'dataset_ref':S.DATASET,'public':False,'private':True,'server_file_sizes_verified':True,
            'local_manifest_asset_sha256_verified':True,'dataset_version':self.version}


class FakeBackend:
    def __init__(self):
        self.current=None;self.status='RUNNING';self.push_calls=[];self.submit_calls=[];self.downloads=0
        self.failure=None;self.available=10000;self.allowed=5;self.matched_submission=None;self.score=None
    def latest_kernel(self,ref):return self.current
    def kernel_info(self,ref,version):return self.current
    def quota(self):return {'available_seconds':self.available}
    def push(self,notebook,**kwargs):
        self.push_calls.append(kwargs)
        version=self.current['version']+1 if self.current is not None else 1
        self.current={'ref':S.KERNEL,'version':version,'kernel_id':513,'is_private':True,'enable_gpu':True,'enable_internet':False,
            'datasets':[S.DATASET+'/1'],'competitions':[S.COMPETITION],'kernels':[],'models':[],'code_sha256':S.code_sha(notebook)}
        if self.failure=='lost_push':raise RuntimeError(URL+' '+TOKEN)
        return {'ref':S.KERNEL,'version':str(version),'kernel_id':'513'}
    def kernel_status(self,ref,version):return {'status':self.status,'has_failure_message':False}
    def download_outputs(self,ref,version,destination):
        self.downloads+=1
        csv=destination/'submission.csv'
        csv.write_text('molecule_id,smiles\n'+''.join(f'id-{i},CC\n' for i in range(400)))
        private_json(destination/S.REPORT,deepcopy(self.report))
        return {'downloaded_files':2,'files':sorted(('submission.csv',S.REPORT))}
    def limits(self):return {'allowed_now':self.allowed}
    def submit(self,ref,version,message):
        self.submit_calls.append((ref,version,message));self.matched_submission=777
        if self.failure=='lost_submit':raise RuntimeError(URL+' '+TOKEN)
        return {'ref':'777'}
    def find_submission(self,message):return self.matched_submission
    def submission_info(self,ref):
        return {'submission_ref':ref,'status':'COMPLETE' if self.score is not None else 'PENDING','public_score':self.score,
            'description':self.submit_calls[0][2],'file_name':'submission.csv','has_error_description':False}


def assertion_proof():
    return {'all_passed':True,'assertions_count':10,'molecules':400,'candidates':400,
        'assertions':{name:True for name in S.ASSERTIONS},'independent_controller_validation':True}


def independent_proof(csv,test):
    return {**assertion_proof(),'python_version':'3.13.5','rdkit_version':'2026.03.3',
        'actual_test_sha256':S.sha(test),'submission_sha256':S.sha(csv)}


def full_report(manifest,binding):
    return {'status':'STAGE4_FULL_INFERENCE_COMPLETED','model_scope':'5fold_ensemble','test_molecules':400,
        'actual_inference_molecules':400,'all_current_test_molecules_inferred':True,'fallback_molecules':0,
        'public_commit_shortcut_used':False,'actual_cuda_scoring_verified':True,'production_cv_blacklist_loaded':False,
        'kaggle_submitted':False,'elapsed_seconds':1700.,'whole_notebook_elapsed_seconds':1720.,'whole_notebook_budget_seconds':32400,
        'actual_test_sha256':binding['test_sha256'],
        'submission_sha256':hashlib.sha256(('molecule_id,smiles\n'+''.join(f'id-{i},CC\n' for i in range(400))).encode()).hexdigest(),
        'submission_validation':assertion_proof(),'feature_contract':{
            'schema_version':manifest['feature_schema_version'],'schema_sha256':manifest['feature_schema_sha256'],
            'source_membership_policy_sha256':manifest['source_membership_policy_sha256']},
        'execution_environment':{'fresh_python_process':True,'cuda_available':True,'system_cuda_torch_preserved':True,
            'native_cuda_probe_passed':True,'python_target_executed':'3.13','torch_provider':'system_cuda','cpu_only_torch':False,
            'inference_device':'cuda','gpu_names':['Tesla T4','Tesla T4'],'cuda_device_count':2,'native_cuda_devices_probed':[0,1],
            'module_origins_verified':{name:True for name in ('torch','rdkit','lightgbm','numpy','polars','pyarrow','numba','llvmlite','PIL','scipy')}},
        'network_guard':{'python_ip_network_blocked':True,'platform_internet_off_independently_required':True,'native_network_isolation_verified':False},
        'bundle_verification':{'verified':True,'format':manifest['format'],'manifest_sha256':binding['manifest_sha256'],
            'model_scope':'5fold_ensemble','candidate_rows':manifest['candidate_rows'],'asset_files':len(manifest['files']),
            'verification_asset_bytes_copied':0,'same_process_verifier_required':True}}


@pytest.fixture
def setup(tmp_path):
    files=[{'path':name,'size_bytes':(PROJECT/name).stat().st_size,'sha256':S.sha(PROJECT/name),'role':'source'} for name in S.SOURCE_CHECKS]
    manifest={'format':'casmi26-stage4-loose-offline-v1','manifest_version':2,
        'feature_schema_version':S.FEATURE_SCHEMA_VERSION,'python_target':'3.13','model_scope':'5fold_ensemble',
        'formal_training_and_cv_verified':True,'torch_provider':'system_cuda','cuda_required':True,
        'public_commit_shortcut_allowed':False,'fallback_predictions_allowed':False,'candidate_rows':4230315,
        'feature_schema_sha256':'a'*64,'source_membership_policy_sha256':'d'*64,'files':files}
    mpath=tmp_path/'stage4_bundle_manifest.json';private_json(mpath,manifest);msha=S.sha(mpath)
    notebook=runpy.run_path(str(PROJECT/'src/inference/stage4_bundle.py'))['stage4_notebook'](msha)
    npath=tmp_path/'notebook.ipynb';private_json(npath,notebook)
    inventory={'dataset_ref':S.DATASET,'license_name':'other','bundle_manifest_sha256':msha,
        'assets':[{k:r[k] for k in ('path','size_bytes','sha256')} for r in files]+
            [{'path':mpath.name,'size_bytes':mpath.stat().st_size,'sha256':msha}]}
    publisher=FakePublisher(inventory);backend=FakeBackend();test=tmp_path/'test.parquet';test.write_bytes(b'fixture current public test')
    control=S.Controller(tmp_path/'submit',publisher=publisher,manifest_path=mpath,notebook_path=npath,
        backend=backend,project=PROJECT,test_path=test,expected_test_sha256=S.sha(test),validator=independent_proof)
    backend.report=full_report(manifest,control.binding)
    return SimpleNamespace(control=control,backend=backend,publisher=publisher,manifest=manifest,notebook=notebook,
        manifest_path=mpath,notebook_path=npath,test=test,work=control.work_dir,inventory=inventory)


def pushed(s):s.control.push();s.backend.status='COMPLETE'
def verified(s):pushed(s);return s.control.verify()


def test_full_transaction_reuses_confirmed_assets_and_submits_code_once(setup):
    s=setup;pushed(s);assert len(s.backend.push_calls)==1
    result=s.control.verify()
    assert result['status']=='VERIFIED' and result['actual_inference_molecules']==400
    assert result['worker_25_minute_target_met'] is False # performance target is not a format failure
    assert result['independent_csv_validation_passed']
    result=s.control.submit();assert result['status']=='CODE_SUBMITTED' and result['submission_status']=='PENDING'
    s.backend.score='0.173'
    result=s.control.ledger();assert result['submission_status']=='COMPLETE' and result['public_score']=='0.173'
    s.control.submit();assert len(s.backend.submit_calls)==1
    assert s.backend.submit_calls[0][:2]==(S.KERNEL,1)
    state=S.P.read_json(s.control.journal)
    assert state['submission']['message'].startswith('Stage4 full400 verified ')
    assert not s.control.journal.stat().st_mode&0o077


def test_lost_push_response_is_read_only_reconciled_not_repeated(setup):
    s=setup;s.backend.failure='lost_push'
    with pytest.raises(S.SubmitError):s.control.push()
    assert S.P.read_json(s.control.journal)['push']['status']=='PUSH_STARTED'
    s.backend.failure=None
    assert s.control.push()['kernel_version']==1 and len(s.backend.push_calls)==1


def test_lost_push_with_no_visible_kernel_stays_pending_and_never_retries(setup):
    s=setup;s.backend.failure='lost_push'
    with pytest.raises(S.SubmitError):s.control.push()
    s.backend.current=None
    assert s.control.push()['status']=='PUSH_STARTED' and len(s.backend.push_calls)==1


def test_lost_code_submit_response_uses_unique_message_and_does_not_resubmit(setup):
    s=setup;verified(s);s.backend.failure='lost_submit'
    with pytest.raises(S.SubmitError):s.control.submit()
    assert S.P.read_json(s.control.journal)['submission']['status']=='SUBMIT_STARTED'
    s.backend.failure=None
    assert s.control.submit()['submission_ref']==777 and len(s.backend.submit_calls)==1
    assert S.P.read_json(s.control.journal)['submission']['reconciled_by_unique_message_marker'] is True


def test_invisible_ambiguous_submission_never_repeats_native_write(setup):
    s=setup;verified(s);s.backend.failure='lost_submit'
    with pytest.raises(S.SubmitError):s.control.submit()
    s.backend.matched_submission=None
    assert s.control.submit()['status']=='SUBMIT_STARTED' and len(s.backend.submit_calls)==1


@pytest.mark.parametrize('change',[
    lambda s:setattr(s.publisher,'ready',False),lambda s:setattr(s.backend,'available',59),
    lambda s:setattr(s.backend,'current',{'ref':S.KERNEL,'version':1})])
def test_push_requires_real_private_ready_dataset_quota_and_absent_new_notebook(setup,change):
    change(setup)
    with pytest.raises(S.SubmitError):setup.control.push()
    assert not setup.backend.push_calls


@pytest.mark.parametrize('change',[
    lambda s:setattr(s.backend,'status','RUNNING'),lambda s:setattr(s.publisher,'version',2),
    lambda s:s.backend.current.update(enable_internet=True),lambda s:s.backend.current.update(code_sha256='b'*64),
    lambda s:s.backend.current.update(datasets=[S.DATASET]),lambda s:s.backend.current.update(version=2)])
def test_verify_requires_exact_complete_version_source_dataset_and_flags(setup,change):
    s=setup;pushed(s);change(s)
    with pytest.raises(S.SubmitError):s.control.verify()
    assert s.backend.downloads==0 and not s.backend.submit_calls


@pytest.mark.parametrize('change',[
    lambda r:r.update(status='FAST_PUBLIC_COMMIT_SMOKE_VERIFIED',actual_inference_molecules=3,fallback_molecules=397),
    lambda r:r.update(actual_inference_molecules=399),lambda r:r.update(actual_cuda_scoring_verified=False),
    lambda r:r.update(fallback_molecules=False),lambda r:r['execution_environment'].update(cpu_only_torch=True),
    lambda r:r['execution_environment'].update(gpu_names=['NVIDIA A40'],cuda_device_count=1,native_cuda_devices_probed=[0]),
    lambda r:r['bundle_verification'].update(manifest_sha256='b'*64),
    lambda r:r['submission_validation']['assertions'].update(csv_roundtrip_integrity=False),
    lambda r:r.update(elapsed_seconds=32400),lambda r:r.update(whole_notebook_elapsed_seconds=32400)])
def test_partial_wrong_gpu_wrong_manifest_failed_assertions_and_timeout_cannot_submit(setup,change):
    s=setup;pushed(s);change(s.backend.report)
    with pytest.raises(S.SubmitError):s.control.verify()
    assert 'verification' not in S.P.read_json(s.control.journal) and not s.backend.submit_calls


def test_independent_csv_assertions_are_required_not_only_worker_claims(setup):
    s=setup;pushed(s);s.control.validator=lambda csv,test:{**independent_proof(csv,test),'all_passed':False}
    with pytest.raises(S.SubmitError,match='ten_actual_independent'):s.control.verify()


def test_submit_requires_unchanged_verified_files_and_limits(setup):
    s=setup;verified(s);s.backend.allowed=0
    with pytest.raises(S.SubmitError,match='daily_submission'):s.control.submit()
    s.backend.allowed=5;(s.work/'output-v1'/'submission.csv').write_text('tampered')
    with pytest.raises(S.SubmitError,match='outputs_changed'):s.control.submit()
    assert not s.backend.submit_calls


def test_binding_rejects_changed_notebook_manifest_or_inventory(setup):
    s=setup;wrong=deepcopy(s.notebook);wrong['cells'][1]['source']=['EXPECTED_STAGE4_MANIFEST_SHA256 = None\n']
    private_json(s.notebook_path,wrong)
    with pytest.raises(S.SubmitError,match='exact_bound_full_inference'):S.inspect_release(s.manifest_path,s.notebook_path,s.publisher.manifest,PROJECT)
    s.publisher.manifest['assets'].pop()
    with pytest.raises(S.SubmitError,match='inventory_release'):S.inspect_release(s.manifest_path,s.notebook_path,s.publisher.manifest,PROJECT)


@pytest.mark.parametrize('change',[
    lambda m:m.update(manifest_version=1),lambda m:m.pop('manifest_version'),
    lambda m:m.update(manifest_version=2.),
    lambda m:m.update(feature_schema_version='casmi26-stage4-continuous-ranker-v1'),
    lambda m:m.pop('feature_schema_version'),lambda m:m.pop('source_membership_policy_sha256'),
    lambda m:m.update(source_membership_policy_sha256='z'*64),
    lambda m:m.update(source_membership_policy_sha256=None)])
def test_release_header_rejects_old_or_unbound_source_membership_policy(setup,change):
    s=setup;manifest=deepcopy(s.manifest);change(manifest);private_json(s.manifest_path,manifest)
    with pytest.raises(S.SubmitError,match='formal_full_stage4_manifest_required'):
        S.inspect_release(s.manifest_path,s.notebook_path,s.publisher.manifest,PROJECT)
    assert not s.backend.push_calls and not s.backend.submit_calls


@pytest.mark.parametrize('change',[
    lambda c:c.pop('source_membership_policy_sha256'),
    lambda c:c.update(source_membership_policy_sha256='b'*64),
    lambda c:c.update(source_membership_policy_sha256='invalid'),
    lambda c:c.pop('schema_version'),
    lambda c:c.update(schema_version='casmi26-stage4-continuous-ranker-v1'),
    lambda c:c.update(schema_sha256='b'*64)])
def test_actual_worker_must_execute_bound_v2_source_membership_contract(setup,change):
    s=setup;pushed(s);change(s.backend.report['feature_contract'])
    with pytest.raises(S.SubmitError,match='feature_schema_mismatch'):s.control.verify()
    assert 'verification' not in S.P.read_json(s.control.journal) and not s.backend.submit_calls


def test_noisy_backend_errors_and_unknown_private_state_fields_never_project_credentials(setup,capsys):
    s=setup
    def noisy(*args,**kwargs):print(TOKEN+' '+URL);raise RuntimeError(TOKEN+' '+URL)
    s.backend.push=noisy
    with pytest.raises(S.SubmitError) as error:s.control.push()
    captured=capsys.readouterr();assert TOKEN not in captured.out+captured.err+str(error.value)
    state=S.P.read_json(s.control.journal);state['token']=TOKEN;state['signed_url']=URL
    public=s.control.public_state(state);assert TOKEN not in json.dumps(public) and URL not in json.dumps(public)
    assert TOKEN in (s.work/'last_error_private.json').read_text()


def test_offline_cli_never_authenticates_or_creates_work(setup,monkeypatch,capsys):
    s=setup;ip=s.work.parent/'inventory.json';private_json(ip,s.inventory)
    monkeypatch.setattr(S,'OfficialBackend',lambda *args:(_ for _ in ()).throw(AssertionError('no auth')))
    args=['submit','--inventory',str(ip),'--manifest',str(s.manifest_path),'--notebook',str(s.notebook_path),
        '--test-path',str(s.test),'--expected-test-sha256',S.sha(s.test),'--work-dir',str(s.work)]
    assert S.main(args)==0 and not s.work.exists()
    assert json.loads(capsys.readouterr().out)['network_executed'] is False


def test_actual_python313_rdkit_independent_validator_checks_real400_csv(tmp_path):
    python=Path('/workspace/stage3-offline-runtime/venv/bin/python')
    if not python.exists():pytest.skip('optional actual Python3.13 controller runtime unavailable')
    import polars as pl
    test=tmp_path/'test.parquet';pl.DataFrame({'molecule_id':[f'id-{i}' for i in range(400)]}).write_parquet(test)
    csv=tmp_path/'submission.csv';csv.write_text('molecule_id,smiles\n'+''.join(f'id-{i},CC\n' for i in range(400)))
    value=S.independent_csv_validation(csv,test,python=python,project=PROJECT,private_dir=tmp_path)
    assert value['all_passed'] and value['assertions_count']==10 and value['molecules']==400
    csv.write_text(csv.read_text().replace('id-3,CC','id-3,invalid-SMILES'))
    with pytest.raises(S.SubmitError,match='independent_python313'):S.independent_csv_validation(csv,test,python=python,project=PROJECT,private_dir=tmp_path)


def native_types():return pytest.importorskip('kagglesdk.kernels.types.kernels_api_service')


def test_real_sdk_save_kernel_code_submit_and_limits_request_fields(setup):
    K=native_types();C=pytest.importorskip('kagglesdk.competitions.types.competition_api_service');calls=[]
    def save(req):
        calls.append(req);r=K.ApiSaveKernelResponse();r.ref='/code/'+S.KERNEL;r.version_number=1;r.kernel_id=513;return r
    def submit(req):calls.append(req);r=C.ApiCreateCodeSubmissionResponse();r.ref=777;return r
    def limits(req):calls.append(req);return SimpleNamespace(num_allowed_now=3)
    @contextmanager
    def client():yield SimpleNamespace(kernels=SimpleNamespace(kernels_api_client=SimpleNamespace(save_kernel=save)),
        competitions=SimpleNamespace(competition_api_client=SimpleNamespace(create_code_submission=submit,get_submission_limits=limits)))
    backend=S.OfficialBackend(setup.work,api=SimpleNamespace(get_config_value=lambda k:S.OWNER,build_kaggle_client=client))
    result=backend.push(setup.control.notebook,kernel_ref=S.KERNEL,dataset_ref=S.DATASET,dataset_version=1,timeout=7200)
    assert result=={'ref':S.KERNEL,'version':1,'kernel_id':513}
    assert backend.submit(S.KERNEL,1,'unique fixture message')['ref']==777 and backend.limits()['allowed_now']==3
    req=calls[0];assert isinstance(req,K.ApiSaveKernelRequest) and req.is_private and req.enable_gpu and not req.enable_internet
    assert req.dataset_data_sources==[S.DATASET+'/1'] and req.machine_shape=='NvidiaTeslaT4'
    assert req.session_timeout_seconds==7200 and req.competition_data_sources==[S.COMPETITION]
    req=calls[1];assert isinstance(req,C.ApiCreateCodeSubmissionRequest)
    assert req.kernel_owner==S.OWNER and req.kernel_slug==S.KERNEL.split('/')[1] and req.kernel_version==1 and req.file_name=='submission.csv'
    assert req.to_dict()['competitionName']==S.COMPETITION


def test_native_find_submission_requires_one_exact_marker_and_handles_pagination(setup):
    native_types();requests=[];pages=[]
    def listing(req):requests.append(req);return pages.pop(0)
    @contextmanager
    def client():yield SimpleNamespace(competitions=SimpleNamespace(competition_api_client=SimpleNamespace(list_submissions=listing)))
    api=SimpleNamespace(get_config_value=lambda k:S.OWNER,build_kaggle_client=client);backend=S.OfficialBackend(setup.work,api)
    row=SimpleNamespace(description='marker',file_name='submission.csv',ref='777')
    pages[:]=[SimpleNamespace(submissions=[],next_page_token='next'),SimpleNamespace(submissions=[row],next_page_token='')]
    assert backend.find_submission('marker')==777 and requests[1].page_token=='next'
    pages[:]=[SimpleNamespace(submissions=[row,row],next_page_token='')]
    with pytest.raises(S.SubmitError,match='duplicate_submission'):backend.find_submission('marker')


def native_kernel_api(setup,*,internet_field=True):
    K=native_types();calls=[]
    metadata={'id':'513','ref':S.KERNEL,'currentVersionNumber':'1','isPrivate':True,'enableGpu':True,
        'datasetDataSources':[S.DATASET+'/1'],'competitionDataSources':[S.COMPETITION]}
    if internet_field:metadata['enableInternet']=False
    response=K.ApiGetKernelResponse.from_dict({'metadata':metadata,'blob':{'source':json.dumps(setup.control.notebook)}})
    def get(req):calls.append(req);return response
    def status(req):
        calls.append(req);value=K.ApiGetKernelSessionStatusResponse();value.status=K.KernelWorkerStatus.CANCEL_REQUESTED;return value
    @contextmanager
    def client():yield SimpleNamespace(kernels=SimpleNamespace(kernels_api_client=SimpleNamespace(get_kernel=get,get_kernel_session_status=status)))
    api=SimpleNamespace(get_config_value=lambda k:S.OWNER,build_kaggle_client=client)
    return S.OfficialBackend(setup.work,api),calls


def test_real_sdk_get_kernel_retains_explicit_flags_native_id_and_exact_version_labels(setup):
    backend,calls=native_kernel_api(setup)
    info=backend.kernel_info(S.KERNEL,1)
    setup.control._kernel_matches(info,1,1,513)
    assert calls[0].version_label=='v1' and info['kernel_id']==513 and info['enable_internet'] is False
    assert backend.kernel_status(S.KERNEL,1)['status']=='CANCEL_REQUESTED' and calls[1].version_label=='v1'


def test_missing_native_internet_flag_is_unknown_not_proven_false(setup):
    backend,_=native_kernel_api(setup,internet_field=False)
    info=backend.kernel_info(S.KERNEL,1)
    assert info['enable_internet'] is None
    with pytest.raises(S.SubmitError,match='kernel_version_mismatch'):setup.control._kernel_matches(info,1,1,513)


def test_deleted_and_recreated_same_slug_v1_cannot_reuse_verified_kernel_identity(setup):
    s=setup;pushed(s);s.backend.current['kernel_id']=999
    with pytest.raises(S.SubmitError):s.control.verify()
    assert not s.backend.downloads


def test_native_output_listing_handles_logs_pagination_and_only_downloads_both_exact_files(setup,monkeypatch):
    K=native_types();calls=[];downloads=[]
    pages=[K.ApiListKernelSessionOutputResponse.from_dict({'files':[{'fileName':'submission.csv','url':URL}],
        'nextPageToken':'next','log':TOKEN}),K.ApiListKernelSessionOutputResponse.from_dict({'files':[
            {'fileName':S.REPORT,'url':URL+'-report'},{'fileName':'irrelevant.npy','url':URL+'-cache'}],'log':TOKEN})]
    def listing(req):calls.append(req);return pages.pop(0)
    @contextmanager
    def client():yield SimpleNamespace(kernels=SimpleNamespace(kernels_api_client=SimpleNamespace(list_kernel_session_output=listing)))
    backend=S.OfficialBackend(setup.work,api=SimpleNamespace(build_kaggle_client=client))
    monkeypatch.setattr(backend,'_download_output',lambda url,path:(downloads.append((url,path.name)),path.write_bytes(b'fixture')))
    destination=setup.work.parent/'fresh-output'
    result=backend.download_outputs(S.KERNEL,1,destination)
    assert result['files']==sorted(('submission.csv',S.REPORT)) and {p.name for p in destination.iterdir()}==set(result['files'])
    assert len(downloads)==2 and all(req.version_label=='v1' for req in calls) and calls[1].page_token=='next'
    assert TOKEN in (setup.work/'actual_output_listing_private.json').read_text()


def test_missing_current_download_cannot_be_filled_by_stale_output_directory(setup):
    s=setup;pushed(s)
    stale=S.P.private_dir(s.work/'output-v1');(stale/'submission.csv').write_text('old csv');private_json(stale/S.REPORT,{'old':'report'})
    original=s.backend.download_outputs
    def missing(ref,version,destination):
        result=original(ref,version,destination);(destination/S.REPORT).unlink();return result
    s.backend.download_outputs=missing
    with pytest.raises(S.SubmitError,match='only_exact_stage4_output'):s.control.verify()
    assert 'verification' not in S.P.read_json(s.control.journal)


@pytest.mark.parametrize('filename',['submission.csv',S.REPORT])
def test_verify_refuses_bytes_changed_during_post_validation_remote_check(setup,filename):
    s=setup;pushed(s);original=s.control._complete;calls=[]
    def change(state):
        version=original(state);calls.append(1)
        if len(calls)==2:
            path=next((s.work/'download-attempts').glob('*/'+filename));path.write_text('changed after independent validation')
        return version
    s.control._complete=change
    with pytest.raises(S.SubmitError,match='snapshot_changed'):s.control.verify()
    assert 'verification' not in S.P.read_json(s.control.journal)


@pytest.mark.parametrize('field,value',[('kernel_id',999),('kernel_version',2),('dataset_version',2)])
def test_submit_receipt_must_match_confirmed_numeric_identity_and_versions(setup,field,value):
    s=setup;verified(s);state=S.P.read_json(s.control.journal);state['verification'][field]=value;S.P.write_json(s.control.journal,state)
    with pytest.raises(S.SubmitError,match='receipt_version_identity_changed'):s.control.submit()
    assert not s.backend.submit_calls


def test_ambiguous_submission_candidate_is_not_durable_before_get_identity_matches(setup):
    s=setup;verified(s);s.backend.failure='lost_submit'
    with pytest.raises(S.SubmitError):s.control.submit()
    original=s.backend.submission_info
    def wrong(ref):value=original(ref);value['description']='different receipt';return value
    s.backend.submission_info=wrong
    with pytest.raises(S.SubmitError,match='read_identity_mismatch'):s.control.submit()
    state=S.P.read_json(s.control.journal)
    assert state['submission']['status']=='SUBMIT_STARTED' and 'submission_ref' not in state['submission']
    s.backend.submission_info=original
    assert s.control.submit()['submission_ref']==777 and len(s.backend.submit_calls)==1


@pytest.mark.parametrize('status,error',[('PENDING',False),('ERROR',True),('COMPLETE',True)])
def test_pending_or_error_score_is_never_reported_as_real_completed_lb(setup,status,error):
    s=setup;verified(s);s.control.submit();original=s.backend.submission_info
    def stale_score(ref):
        value=original(ref);value.update(status=status,public_score='0.999',has_error_description=error);return value
    s.backend.submission_info=stale_score
    result=s.control.ledger();assert result['public_score'] is None and result['submission_status']==status


def test_signed_output_download_is_no_auth_no_redirect_and_checks_actual_decoded_bytes(setup,monkeypatch):
    import requests
    calls=[]
    class Response:
        status_code=200
        headers={'Content-Length':'3'}
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def iter_content(self,chunk_size):return iter((b'a',b'bc'))
    class Session:
        def __init__(self):self.auth=None;self.headers={'Authorization':TOKEN}
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def get(self,url,**kwargs):calls.append({'url':url,'auth':self.auth,'session_headers':dict(self.headers),**kwargs});return Response()
    monkeypatch.setattr(requests,'Session',Session)
    url='https://storage.googleapis.com/bucket/object?signature=synthetic-private'
    path=setup.work.parent/'downloaded.csv';S.OfficialBackend._download_output(url,path)
    assert path.read_bytes()==b'abc' and not path.stat().st_mode&0o077
    assert isinstance(calls[0]['auth'],S.P._NoForwardedAuth) and not calls[0]['session_headers']
    assert calls[0]['allow_redirects'] is False and calls[0]['headers']=={'Accept-Encoding':'identity'}
    Response.headers={'Content-Length':'2','Content-Encoding':'gzip'}
    S.OfficialBackend._download_output(url,setup.work.parent/'decoded.csv')
    Response.headers={'Content-Length':'4'}
    with pytest.raises(S.SubmitError,match='length_mismatch'):S.OfficialBackend._download_output(url,setup.work.parent/'truncated.csv')
    Response.status_code=302
    with pytest.raises(S.SubmitError,match='redirect_not_permitted'):S.OfficialBackend._download_output(url,setup.work.parent/'redirect.csv')
    assert not (setup.work.parent/'redirect.csv').exists()
    before=len(calls)
    with pytest.raises(S.SubmitError,match='host_not_permitted'):S.OfficialBackend._download_output(URL,setup.work.parent/'foreign.csv')
    assert len(calls)==before


def test_submit_hashes_verified_outputs_after_last_remote_limit_read(setup):
    s=setup;verified(s)
    def mutate():
        (s.work/'output-v1'/'submission.csv').write_text('modified during quota read')
        return {'allowed_now':5}
    s.backend.limits=mutate
    with pytest.raises(S.SubmitError,match='outputs_changed'):s.control.submit()
    assert not s.backend.submit_calls and 'submission' not in S.P.read_json(s.control.journal)


def test_operation_lock_prevents_competing_writes(setup):
    import fcntl
    s=setup;S.P.private_dir(s.work)
    with (s.work/'operation.lock').open('a') as file:
        fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(S.SubmitError,match='already_running'):s.control.push()
    assert not s.backend.push_calls


@pytest.mark.parametrize('status',['PENDING','ERROR'])
def test_native_pending_placeholder_scores_do_not_block_readonly_ledger(setup,status):
    native_types();C=pytest.importorskip('kagglesdk.competitions.types.competition_api_service')
    row=C.ApiSubmission.from_dict({'ref':'777','status':status,'publicScore':'-','description':'marker','fileName':'submission.csv'})
    @contextmanager
    def client():yield SimpleNamespace(competitions=SimpleNamespace(competition_api_client=SimpleNamespace(get_submission=lambda req:row)))
    backend=S.OfficialBackend(setup.work,api=SimpleNamespace(build_kaggle_client=client))
    info=backend.submission_info(777)
    assert info['status']==status and info['public_score'] is None


@pytest.mark.parametrize('value',['0.171','1.71e-1','0','1.0000'])
def test_real_numeric_score_strings_preserve_actual_api_representation(value):assert S.public_score(value)==value


@pytest.mark.parametrize('value',[TOKEN,URL,'NaN','1.01','-0.1',True,0.171])
def test_nonnumeric_or_invalid_score_cannot_leak_through_public_projection(value):
    with pytest.raises(S.SubmitError):S.public_score(value)


def test_output_redirects_are_explicit_bounded_and_validate_each_anonymous_host(setup,monkeypatch):
    import requests
    calls=[];responses=[]
    class Response:
        def __init__(self,status,headers):self.status_code=status;self.headers=headers
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def iter_content(self,chunk_size):return iter((b'abc',))
    class Session:
        def __init__(self):self.headers={};self.auth=None
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def get(self,url,**kwargs):calls.append((url,kwargs,self.auth));return responses.pop(0)
    monkeypatch.setattr(requests,'Session',Session)
    url='https://storage.googleapis.com/fixture-initial'
    responses[:]=[Response(302,{'Location':'https://storage.googleapis.com/fixture-target'}),Response(200,{'Content-Length':'3'})]
    S.OfficialBackend._download_output(url,setup.work.parent/'bounded-success')
    assert len(calls)==2 and all(c[1]['allow_redirects'] is False and isinstance(c[2],S.P._NoForwardedAuth) for c in calls)
    calls.clear();responses[:]=[Response(302,{'Location':'https://evil.invalid/private-target'})]
    with pytest.raises(S.SubmitError,match='host_not_permitted'):S.OfficialBackend._download_output(url,setup.work.parent/'bad-redirect')
    assert len(calls)==1 and not (setup.work.parent/'bad-redirect').exists()
    calls.clear();responses[:]=[Response(302,{'Location':'/loop'}) for _ in range(3)]
    with pytest.raises(S.SubmitError,match='redirect_not_permitted'):S.OfficialBackend._download_output(url,setup.work.parent/'loop')
    assert len(calls)==3


def test_native_output_host_allowlist_is_exact_evidence_not_arbitrary_https(monkeypatch):
    host='fixture-output.example'
    monkeypatch.setattr(S,'OBSERVED_OUTPUT_HOST_SHA256',frozenset((hashlib.sha256(host.encode()).hexdigest(),)))
    assert S.output_url('https://'+host+'/fixture?synthetic=private').startswith('https://')
    for url in ('https://prefix.'+host+'/fixture','https://@'+host+'/fixture','http://'+host+'/fixture','https://'+host+':444/fixture'):
        with pytest.raises(S.SubmitError):S.output_url(url)


def test_actual_private_native_host_evidence_is_bound_by_digest_without_printing_hosts():
    path=Path('/workspace/private-autodl/stage4_output_host_evidence_private.json')
    if not path.exists():pytest.skip('optional controller-owned authenticated host evidence unavailable')
    value=json.loads(path.read_text())
    assert value['source_private_response_sha256']=='e87b89ff7c1dbf377bb69ca8afd36ece1731ca35d9b7970d13a423f9bc69064b'
    assert value['url_count']==100 and value['https_only'] and value['no_output_bytes_downloaded']
    assert set(value['host_sha256_allowlist'])==S.OBSERVED_OUTPUT_HOST_SHA256


def test_repair_requires_explicit_stage4_base_version_new_journal_and_preserves_kernel_identity(setup):
    s=setup;pushed(s)
    repair=S.Controller(s.work.parent/'explicit-repair',publisher=s.publisher,manifest_path=s.manifest_path,
        notebook_path=s.notebook_path,backend=s.backend,project=PROJECT,test_path=s.test,
        expected_test_sha256=S.sha(s.test),validator=independent_proof,expected_base_version=1)
    result=repair.push()
    assert result['kernel_version']==2 and result['kernel_id']==513 and len(s.backend.push_calls)==2
    repair.push();assert len(s.backend.push_calls)==2 # confirmed/ambiguous state never repushes
    old=S.P.read_json(s.control.journal);assert old['push']['kernel_version']==1


def test_explicit_append_base_mismatch_cannot_overwrite_another_version(setup):
    s=setup;pushed(s)
    repair=S.Controller(s.work.parent/'wrong-base',publisher=s.publisher,manifest_path=s.manifest_path,
        notebook_path=s.notebook_path,backend=s.backend,project=PROJECT,test_path=s.test,
        expected_test_sha256=S.sha(s.test),validator=independent_proof,expected_base_version=2)
    with pytest.raises(S.SubmitError,match='append_base_changed'):repair.push()
    assert len(s.backend.push_calls)==1
