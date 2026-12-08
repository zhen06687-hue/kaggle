"""Authored tiny fixtures and fake API only; no real Kaggle state/results."""
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import socket
import sys
from types import SimpleNamespace

import pytest

SCRIPT=Path(__file__).resolve().parents[1]/'scripts/stage5_kaggle_code_control_v3.py'
spec=importlib.util.spec_from_file_location('stage5_code_control_test',SCRIPT)
M=importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
PROJECT=Path(__file__).resolve().parents[1]


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value)); return path


def fixture(tmp_path,monkeypatch):
    project=tmp_path/'sealed_fixture'; project.mkdir()
    files=[]
    for name in ('stage5_smoke_notebook.py','stage5_runtime.py','stage5_bundle.py'):
        path=project/'src/inference'/name; path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text('# Authored unit fixture only; not real inference.\n')
        files.append({'path':path.relative_to(project).as_posix(),'role':'source','size_bytes':path.stat().st_size,'sha256':M.sha(path)})
    manifest={'format':'casmi26-stage5-loose-offline-v1','release_stage':'formal','formal_release_evidence_verified':True,
        'model_scope':'5fold_ensemble','python_target':'3.13','rdkit_version':'2026.03.3','torch_provider':'system_cuda',
        'candidate_count':M.COUNT,'full_sha256_per_asset_performed_at_build':True,'runtime_full_large_asset_sha256_required':False,
        'files':files,'authored_unit_fixture_not_actual_formal_evidence':True}
    path=dump(tmp_path/'manifest.json',manifest)
    inventory={'format':'casmi26-stage5-stream-publisher-v2','dataset_ref':M.DATASET,'public':False,'license_name':'other',
        'title':'Stage5 authored fixture','bundle_manifest_sha256':M.sha(path),'assets':[
            {key:row[key] for key in ('path','size_bytes','sha256')} for row in files]+[
                {'path':'stage5_bundle_manifest.json','size_bytes':path.stat().st_size,'sha256':M.sha(path)}]}
    inv=dump(tmp_path/'inventory.json',inventory)
    ready={'format':'casmi26-stage5-private-dataset-ready-receipt-v2','status':'DATASET_READY_INVENTORY_VERIFIED',
        'dataset_ref':M.DATASET,'dataset_version':2,'expected_base_version':1,'private':True,
        'old_token_reuse_acceptance_proven_by_actual_version2_READY':True,'delete_old_versions':False,
        'original_v1_failure_and_journal_preserved':True,'files':len(inventory['assets']),
        'total_bytes':sum(r['size_bytes'] for r in inventory['assets']),'bundle_manifest_sha256':M.sha(path),
        'inventory_raw_sha256':M.sha(inv),'inventory_binding_sha256':M.digest(inventory),'server_file_sizes_verified':True,
        'server_sha256_verified':False,'local_manifest_asset_sha256_verified':True,
        'source_local_full_sha256_verified_for_all_leaves':True,'independent_gcs_size_md5_verified_for_all_leaves':True,
        'fresh_dataset_metadata_reconciliation_performed':True}
    ready_path=dump(tmp_path/'ready.json',ready)
    public=tmp_path/'test.parquet'; public.write_bytes(b'authored placeholder bytes; no real public input')
    monkeypatch.setattr(M,'PUBLIC_SHA',M.sha(public))
    validator=tmp_path/'validator_fixture.py'; validator.write_text('# authored fixture, not actual validation\n')
    def generate(project,target,manifest_sha):
        result={'cells':[{'cell_type':'code','source':[f'BUNDLE={manifest_sha!r}\n']}], 'metadata':{'gpu':True}}
        dump(target,result); return result
    monkeypatch.setattr(M,'_generate',generate)
    options=dict(work=tmp_path/'stage5-new-controller',ready_path=ready_path,ready_sha256=M.sha(ready_path),
        inventory_path=inv,inventory_sha256=M.sha(inv),formal_manifest_path=path,formal_manifest_sha256=M.sha(path),
        project_root=project,public_test_path=public,validator_python=Path(sys.executable),validator_source=validator)
    return options


class FakeBackend:
    def __init__(self,options):
        self.options=options; self.work=options['work']; self.inventory=M.read(options['inventory_path'])
        self.code=M.read(self.work/'prepared.json')['code_sha256']; self.live=False; self.saves=0; self.submits=0
        self.fail_readback=False; self.save_timeout=False; self.accept_response=True; self.status='RUNNING'
        self.ref='zgs6666/casmi26-stage5-clean-gpu-ensemble-canonical'; self.kid=987654321
        self.subref=None; self.submit_timeout=False; self.score=None; self.substatus='PENDING'; self.allowed=1; self.downloads=0
    def dataset_info(self,ref):
        assert ref==M.DATASET
        return {'ref':ref,'version':2,'is_private':True,'status':'READY',
            'files':[{'name':r['path'],'bytes':r['size_bytes']} for r in self.inventory['assets']]}
    def latest_kernel(self,ref): return self.kernel_info(ref) if self.live and ref==self.ref else None
    def kernel_info(self,ref,version=None):
        if self.fail_readback: raise RuntimeError('authored readback error')
        if not self.live: return None
        return {'ref':self.ref,'version':1,'kernel_id':self.kid,'is_private':True,'enable_gpu':True,'enable_internet':False,
            'datasets':[M.DATASET],'competitions':[M.COMPETITION],'kernels':[],'models':[],'code_sha256':self.code}
    def find_kernel(self,code_sha256,expected_id=None):
        assert code_sha256==self.code
        return self.kernel_info(self.ref) if self.live else None
    def save_once(self,notebook,request,intent):
        self.saves+=1
        state=M.read(self.work/'controller.json'); assert state['push']['status']=='SAVE_STARTED'
        assert M.read(intent/'request.json')==request and request['dataset_data_sources']==[M.DATASET+'/2']
        assert request['enable_gpu'] is True and request['enable_internet'] is False and request['is_private'] is True
        assert request['kernel_execution_type']=='SAVE_AND_RUN_ALL'
        fields={'slug':'slug','new_title':'newTitle','language':'language','kernel_type':'kernelType','is_private':'isPrivate',
            'enable_gpu':'enableGpu','enable_tpu':'enableTpu','enable_internet':'enableInternet',
            'dataset_data_sources':'datasetDataSources','competition_data_sources':'competitionDataSources',
            'kernel_data_sources':'kernelDataSources','model_data_sources':'modelDataSources',
            'machine_shape':'machineShape','session_timeout_seconds':'sessionTimeoutSeconds','kernel_execution_type':'kernelExecutionType'}
        wire={native:request[key] for key,native in fields.items()}; wire['text']=json.dumps(notebook)
        M.write(intent/'actual_native_request_private.json',{'request':wire,'kernel_execution_type_numeric':1,
            'native_call_retried':False,'code_sha256':self.code})
        self.live=True
        if self.accept_response:
            M.write(intent/'actual_response_private.json',{'ref':self.ref,'versionNumber':1,'kernelId':self.kid,'error':None,
                'invalidDatasetSources':[],'invalidCompetitionSources':[],'invalidKernelSources':[],'invalidModelSources':[],'invalidTags':[]})
        if self.save_timeout: raise TimeoutError('authored ambiguous timeout')
    def kernel_status(self,ref,version): return {'status':self.status,'has_failure_message':False}
    def download_outputs(self,ref,version,destination):
        self.downloads+=1
        assert ref==self.ref and version==1
        for name in M.WANTED:
            target=destination/name; target.parent.mkdir(parents=True,exist_ok=True); target.write_text('authored fixture\n')
        return {'required_files':sorted(M.WANTED),'log_files':[]}
    def limits(self): return {'allowed_now':self.allowed}
    def code_submit_once(self,request,intent):
        self.submits+=1
        assert M.read(self.work/'controller.json')['submission']['status']=='SUBMIT_STARTED'
        assert request['kernel_slug']==self.ref.split('/')[1] and request['kernel_version']==1
        assert request['competition_name']==M.COMPETITION and request['file_name']=='submission.csv'
        fields={'competition_name':'competitionName','kernel_owner':'kernelOwner','kernel_slug':'kernelSlug',
            'kernel_version':'kernelVersion','file_name':'fileName','submission_description':'submissionDescription'}
        M.write(intent/'actual_native_request_private.json',{native:request[key] for key,native in fields.items()})
        self.message=request['submission_description']; self.subref=123456789
        if not self.submit_timeout: M.write(intent/'actual_response_private.json',{'ref':self.subref})
        if self.submit_timeout: raise TimeoutError('authored code submit timeout')
    def find_submission(self,message): return self.subref if getattr(self,'message',None)==message else None
    def submission_info(self,ref):
        assert ref==self.subref
        return {'submission_ref':ref,'description':self.message,'file_name':'submission.csv','status':self.substatus,
            'public_score':self.score,'has_error_description':False}


def controller(tmp_path,monkeypatch):
    options=fixture(tmp_path,monkeypatch); M.prepare(**options); backend=FakeBackend(options)
    control=M.Controller(options['work'],backend=backend)
    return control,backend,options


def test_default_plan_and_missing_api_cannot_authenticate(monkeypatch,capsys,tmp_path):
    monkeypatch.setattr(socket,'create_connection',lambda *a,**kw:pytest.fail('network'))
    assert M.main(['plan'])==0
    value=json.loads(capsys.readouterr().out)
    assert value['resources_exist_claimed'] is False and value['default_authentication_or_api_performed'] is False
    with pytest.raises(M.ControlError,match='explicit_root_authenticated_api'):
        M.explicit_api_controller(tmp_path/'stage5-work',api=None,publisher_source=PROJECT/'scripts/publish_stage4_kaggle.py')


def test_no_notebook_before_real_ready_and_formal_actual_count(tmp_path,monkeypatch):
    options=fixture(tmp_path,monkeypatch)
    ready=M.read(options['ready_path']); ready['status']='PROCESSING'; dump(options['ready_path'],ready)
    options['ready_sha256']=M.sha(options['ready_path'])
    with pytest.raises(M.ControlError,match='actual_ready'): M.prepare(**options)
    assert not options['work'].exists()


def test_exact_ready_inventory_missing_path_wrong_size_and_old_scope_refused(tmp_path,monkeypatch):
    control,backend,options=controller(tmp_path,monkeypatch)
    original=backend.dataset_info
    for change in ('name','bytes'):
        def bad(ref,change=change):
            value=original(ref); value['files'][0][change]='wrong.txt' if change=='name' else 1; return value
        backend.dataset_info=bad
        with pytest.raises(M.ControlError,match='exact_all_paths'): control.operate('readiness')
    with pytest.raises(M.ControlError,match='isolated'): M.Controller(tmp_path/'stage4-old-state')
    assert backend.saves==backend.submits==0


def test_prepare_idempotent_new_scope_metadata_and_source_change_blocks(tmp_path,monkeypatch):
    control,backend,options=controller(tmp_path,monkeypatch)
    assert M.prepare(**options)==control.prepared
    metadata=M.read(options['work']/'kernel-metadata.json')
    assert metadata['enable_gpu'] is True and metadata['enable_internet'] is False and metadata['dataset_sources']==[M.DATASET+'/2']
    path=options['project_root']/'src/inference/stage5_runtime.py'; path.write_text('changed source')
    with pytest.raises(M.ControlError,match='sealed_scientific_source'): control.operate('save-once')
    assert backend.saves==0


def test_save_once_accepts_actual_canonical_rename_and_honest_unversioned_get(tmp_path,monkeypatch):
    control,backend,_=controller(tmp_path,monkeypatch)
    first=control.operate('save-once'); second=control.operate('save-once')
    assert first['kernel_ref']==backend.ref and first['kernel_version']==1 and first==second
    assert backend.saves==1 and backend.submits==0
    state=M.read(control.journal)
    assert state['push']['get_dataset_sources_retained']==[M.DATASET]
    assert state['push']['get_version_pin_claimed'] is False


def test_save_accepted_postcheck_error_never_repushes(tmp_path,monkeypatch):
    control,backend,_=controller(tmp_path,monkeypatch)
    original=backend.save_once
    def save(*a,**k): original(*a,**k); backend.fail_readback=True
    backend.save_once=save
    with pytest.raises(M.ControlError,match='details_private'): control.operate('save-once')
    state=M.read(control.journal)
    assert state['push']['status']=='SAVE_ACCEPTED_NEEDS_READBACK' and (control.work/'save-intent/actual_response_private.json').is_file()
    backend.fail_readback=False
    assert control.operate('save-once')['status']=='KERNEL_SAVED' and backend.saves==1


def test_timeout_without_response_only_readonly_reconciles(tmp_path,monkeypatch):
    control,backend,_=controller(tmp_path,monkeypatch); backend.accept_response=False; backend.save_timeout=True
    with pytest.raises(M.ControlError,match='details_private'): control.operate('save-once')
    assert control.operate('save-once')['status']=='KERNEL_SAVED' and backend.saves==1
    backend.live=False
    # Even if the resource later disappears, never retry native Save.
    assert control.operate('save-once')['status']=='SAVE_AMBIGUOUS_READONLY_RECONCILE' and backend.saves==1


def test_existing_requested_or_same_code_resource_blocks_new_save(tmp_path,monkeypatch):
    control,backend,_=controller(tmp_path,monkeypatch); backend.live=True
    with pytest.raises(M.ControlError,match='already_owned'): control.operate('save-once')
    assert backend.saves==0 and not control.journal.exists()


def test_running_cannot_download_or_submit(tmp_path,monkeypatch):
    control,backend,_=controller(tmp_path,monkeypatch); control.operate('save-once')
    with pytest.raises(M.ControlError,match='real_complete'): control.operate('verify-complete')
    with pytest.raises(M.ControlError,match='output_verification'): control.operate('submit-once')
    assert backend.downloads==backend.submits==0


def verified_fixture(control,backend,monkeypatch,**changes):
    control.operate('save-once'); backend.status='COMPLETE'
    receipt={'validated':True,'actual_inference_molecules':3,'fallback_molecules':397,'whole_notebook_elapsed_seconds':120,
        'projected_400_seconds':200000,**changes}
    original=M.load_module
    monkeypatch.setattr(M,'load_module',lambda path,name,pin=None: SimpleNamespace(validate_public3_outputs=lambda *a,**k:receipt)
        if name=='_stage5_public3_validator' else original(path,name,pin))
    control.operate('verify-complete')


def test_complete_and_independent_gate_projection_is_not_fake_deadline(tmp_path,monkeypatch):
    control,backend,_=controller(tmp_path,monkeypatch); verified_fixture(control,backend,monkeypatch)
    state=control.operate('status')
    assert state['status']=='PUBLIC3_OUTPUT_VERIFIED' and state['actual_inference_molecules']==3
    assert state['hidden400_execution_claimed'] is False and state['projected_400_seconds']==200000
    assert backend.downloads==1


def test_validator_cannot_replace_three_with_fake400_success(tmp_path,monkeypatch):
    control,backend,_=controller(tmp_path,monkeypatch)
    with pytest.raises(M.ControlError,match='real_three'): verified_fixture(control,backend,monkeypatch,actual_inference_molecules=400,fallback_molecules=0)
    assert 'verification' not in M.read(control.journal) and backend.submits==0


def test_tampered_verified_csv_blocks_code_submit(tmp_path,monkeypatch):
    control,backend,_=controller(tmp_path,monkeypatch); verified_fixture(control,backend,monkeypatch)
    (control.work/'verified-output/submission.csv').write_text('tampered')
    with pytest.raises(M.ControlError,match='verified_output_changed'): control.operate('submit-once')
    assert backend.submits==0


def test_verification_rename_crash_recovers_actual_bound_files_without_redownload(tmp_path,monkeypatch):
    control,backend,_=controller(tmp_path,monkeypatch)
    original=control._save
    def simulated_crash(state):
        if state.get('verification'): raise OSError('authored journal fsync interruption')
        return original(state)
    monkeypatch.setattr(control,'_save',simulated_crash)
    with pytest.raises(M.ControlError,match='details_private'): verified_fixture(control,backend,monkeypatch)
    assert (control.work/'verified-output/verification-binding.json').is_file()
    assert 'verification' not in M.read(control.journal) and backend.downloads==1
    recovered=M.Controller(control.work,backend=backend)
    assert recovered.operate('verify-complete')['status']=='PUBLIC3_OUTPUT_VERIFIED'
    assert backend.downloads==1 and backend.saves==1 and backend.submits==0


def test_actual_code_submit_version_once_and_complete_score_only(tmp_path,monkeypatch):
    control,backend,_=controller(tmp_path,monkeypatch); verified_fixture(control,backend,monkeypatch)
    submitted=control.operate('submit-once')
    assert submitted['submission_ref']==backend.subref and submitted['submission_status']=='PENDING' and submitted['public_score'] is None
    backend.substatus='COMPLETE'; backend.score='0.314159'
    result=control.operate('submit-once')
    assert backend.submits==1 and result['public_score']=='0.314159' and result['ordinary_csv_upload_performed'] is False
    request=M.read(control.work/'submit-intent/request.json')
    assert request['kernel_version']==1 and request['kernel_slug']==backend.ref.split('/')[1]


def test_ambiguous_code_submit_only_reconciles_unique_marker(tmp_path,monkeypatch):
    control,backend,_=controller(tmp_path,monkeypatch); verified_fixture(control,backend,monkeypatch)
    backend.submit_timeout=True
    with pytest.raises(M.ControlError,match='details_private'): control.operate('submit-once')
    result=control.operate('submit-once')
    assert result['submission_ref']==backend.subref and backend.submits==1


def test_no_daily_slot_does_not_create_submit_intent(tmp_path,monkeypatch):
    control,backend,_=controller(tmp_path,monkeypatch); verified_fixture(control,backend,monkeypatch); backend.allowed=0
    with pytest.raises(M.ControlError,match='daily_code_submit_slot'): control.operate('submit-once')
    assert backend.submits==0 and not (control.work/'submit-intent').exists()


def test_real_native_sdk_dtos_save_execution_type_and_code_submit(tmp_path,monkeypatch):
    monkeypatch.setattr(socket,'create_connection',lambda *a,**kw:pytest.fail('network'))
    sdk='/workspace/kaggle-api-venv/lib/python3.12/site-packages'
    if sdk not in sys.path: sys.path.append(sdk)
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelResponse
    from kagglesdk.competitions.types.competition_api_service import ApiCreateCodeSubmissionResponse
    requests=[]
    class Api:
        args=[]
        def get_config_value(self,key): return M.OWNER
        @contextmanager
        def build_kaggle_client(self):
            def save(req):
                requests.append(('save',req.to_dict(ignore_defaults=False)))
                response=ApiSaveKernelResponse(); response.ref=M.KERNEL; response.version_number=1; response.kernel_id=987654321
                return response
            def submit(req):
                requests.append(('code',req.to_dict(ignore_defaults=False)))
                response=ApiCreateCodeSubmissionResponse(); response.ref=123456789; return response
            yield SimpleNamespace(http_client=None,kernels=SimpleNamespace(kernels_api_client=SimpleNamespace(save_kernel=save)),
                competitions=SimpleNamespace(competition_api_client=SimpleNamespace(create_code_submission=submit)))
    native=M.NativeBackend(tmp_path/'stage5-native',api=Api(),publisher_source=PROJECT/'scripts/publish_stage4_kaggle.py')
    req={'slug':M.KERNEL,'new_title':M.TITLE,'language':'python','kernel_type':'notebook','is_private':True,
        'enable_gpu':True,'enable_tpu':False,'enable_internet':False,'dataset_data_sources':[M.DATASET+'/2'],
        'competition_data_sources':[M.COMPETITION],'kernel_data_sources':[],'model_data_sources':[],
        'machine_shape':'NvidiaTeslaT4','session_timeout_seconds':32400,'kernel_execution_type':'SAVE_AND_RUN_ALL'}
    native.save_once({'cells':[{'cell_type':'code','source':['print(1)\n']}]},req,tmp_path/'stage5-intent')
    native.code_submit_once({'competition_name':M.COMPETITION,'kernel_owner':M.OWNER,'kernel_slug':M.KERNEL.split('/')[1],
        'kernel_version':1,'file_name':'submission.csv','submission_description':'authored unit fake API'},tmp_path/'stage5-submit')
    # Native enum serializes by name; the durable companion preserves value=1.
    assert requests[0][1]['kernelExecutionType']=='SAVE_AND_RUN_ALL' and requests[0][1]['enableGpu'] is True
    assert M.read(tmp_path/'stage5-intent/actual_native_request_private.json')['kernel_execution_type_numeric']==1
    assert requests[0][1]['datasetDataSources']==[M.DATASET+'/2']
    assert requests[1][1]['kernelVersion']==1 and requests[1][1]['fileName']=='submission.csv'
    assert not any(k in requests[1][1] for k in ('blobToken','fileToken','uploadedFile'))


def test_native_output_inline_log_is_preserved_without_file_log_entry(tmp_path,monkeypatch):
    monkeypatch.setattr(socket,'create_connection',lambda *a,**kw:pytest.fail('network'))
    sdk='/workspace/kaggle-api-venv/lib/python3.12/site-packages'
    if sdk not in sys.path: sys.path.append(sdk)
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputResponse,ApiKernelSessionOutputFile
    log=json.dumps([{'time':1,'stream_name':'stdout','data':'{"event":"authored_fixture"}\n'}])
    class Api:
        args=[]
        def get_config_value(self,key): return M.OWNER
        @contextmanager
        def build_kaggle_client(self):
            def listing(req):
                assert req.version_label=='v1'
                response=ApiListKernelSessionOutputResponse(); response.log=log
                for name in sorted(M.WANTED):
                    row=ApiKernelSessionOutputFile(); row.file_name=name; row.url='https://storage.googleapis.com/authored-fixture'
                    response.files.append(row)
                return response
            yield SimpleNamespace(http_client=None,kernels=SimpleNamespace(kernels_api_client=SimpleNamespace(list_kernel_session_output=listing)))
    native=M.NativeBackend(tmp_path/'stage5-native',api=Api(),publisher_source=PROJECT/'scripts/publish_stage4_kaggle.py')
    def no_network_download(url,target):
        target.parent.mkdir(parents=True,exist_ok=True); target.write_text('authored downloaded fixture')
    monkeypatch.setattr(native,'_download',no_network_download)
    destination=tmp_path/'stage5-outputs'; result=native.download_outputs(M.KERNEL,1,destination)
    assert result['log_files']==['stage5-kernel-native.log']
    assert (destination/'stage5-kernel-native.log').read_text()==log
    assert set(result['required_files'])==M.WANTED


def test_paced_advance_step_never_restarts_or_double_submits(tmp_path,monkeypatch):
    control,backend,_=controller(tmp_path,monkeypatch)
    assert control.advance_one()['status']=='KERNEL_SAVED'
    assert control.advance_one()['kernel_status']=='RUNNING'
    assert backend.saves==1 and backend.submits==0
    backend.status='ERROR'
    assert control.advance_one()['kernel_status']=='ERROR'
    assert backend.saves==1 and backend.submits==0


def test_wire_version_pin_tamper_after_accepted_save_does_not_repush(tmp_path,monkeypatch):
    control,backend,_=controller(tmp_path,monkeypatch); control.operate('save-once')
    path=control.work/'save-intent/actual_native_request_private.json'; raw=M.read(path)
    raw['request']['datasetDataSources']=[M.DATASET]
    dump(path,raw)
    with pytest.raises(M.ControlError,match='native_save_request'): control.operate('save-once')
    assert backend.saves==1 and backend.submits==0
