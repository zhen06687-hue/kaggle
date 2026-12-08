"""Dataset2 versus initial Kernel1: small fixtures/fake API, no live writes."""
import ast
import importlib.util
import json
from pathlib import Path
import pytest

HERE=Path(__file__).parent
s=importlib.util.spec_from_file_location('v3_dataset2_fixtures',HERE/'test_stage5_kaggle_code_control_v3_inherited.py')
t=importlib.util.module_from_spec(s);s.loader.exec_module(t);M=t.M


def test_dataset_version_two_is_separate_from_initial_kernel_version_one(tmp_path,monkeypatch,capsys):
    assert M.DATASET_VERSION==2 and M.DATASET_BASE_VERSION==1
    assert M.DATASET_SOURCE==M.DATASET+'/2'
    assert M.main(['plan'])==0
    out=json.loads(capsys.readouterr().out)
    assert out['new_dataset_version_expected']==2 and out['initial_new_kernel_version_expected']==1
    control,backend,options=t.controller(tmp_path,monkeypatch)
    assert control.inputs['dataset_version']==2
    metadata=M.read(options['work']/'kernel-metadata.json')
    assert metadata['dataset_sources']==[M.DATASET+'/2']
    assert control._request()['dataset_data_sources']==[M.DATASET+'/2']
    result=control.operate('save-once')
    assert result['dataset_version']==2 and result['dataset_base_version']==1 and result['kernel_version']==1
    assert backend.saves==1
    assert M.read(control.journal)['push']['accepted']['version']==1


@pytest.mark.parametrize('change',[
    {'format':'casmi26-stage5-private-dataset-ready-receipt-v1'},
    {'dataset_version':1},{'expected_base_version':2},{'expected_base_version':True},
    {'old_token_reuse_acceptance_proven_by_actual_version2_READY':False},
    {'delete_old_versions':True},{'original_v1_failure_and_journal_preserved':False},
])
def test_old_or_incomplete_dataset2_READY_is_not_notebook_ready(tmp_path,monkeypatch,change):
    options=t.fixture(tmp_path,monkeypatch)
    ready=M.read(options['ready_path']);ready.update(change);t.dump(options['ready_path'],ready)
    options['ready_sha256']=M.sha(options['ready_path'])
    with pytest.raises(M.ControlError,match='actual_ready_v2'):M.prepare(**options)
    assert not options['work'].exists()


def test_inventory_v1_cannot_masquerade_as_new_delivery_even_if_rehashed(tmp_path,monkeypatch):
    options=t.fixture(tmp_path,monkeypatch)
    inv=M.read(options['inventory_path']);inv['format']='casmi26-stage5-stream-publisher-v1';t.dump(options['inventory_path'],inv)
    options['inventory_sha256']=M.sha(options['inventory_path'])
    ready=M.read(options['ready_path']);ready.update(inventory_raw_sha256=M.sha(options['inventory_path']),inventory_binding_sha256=M.digest(inv))
    t.dump(options['ready_path'],ready);options['ready_sha256']=M.sha(options['ready_path'])
    with pytest.raises(M.ControlError,match='isolated_private_stage5_inventory'):M.prepare(**options)
    assert not options['work'].exists()


@pytest.mark.parametrize('version',[1,3])
def test_fresh_live_dataset_must_be_exactly_version2_before_save(tmp_path,monkeypatch,version):
    control,backend,_=t.controller(tmp_path,monkeypatch)
    original=backend.dataset_info
    def wrong(ref):
        out=original(ref);out['version']=version;return out
    backend.dataset_info=wrong
    with pytest.raises(M.ControlError,match='fresh_private_dataset_v2'):control.operate('save-once')
    assert backend.saves==backend.submits==0
    assert not (control.work/'save-intent').exists()


def test_initial_kernel_version2_response_is_refused_without_second_save(tmp_path,monkeypatch):
    control,backend,_=t.controller(tmp_path,monkeypatch);original=backend.save_once
    def wrong(*args):
        original(*args)
        path=control.work/'save-intent/actual_response_private.json';out=M.read(path);out['versionNumber']=2;t.dump(path,out)
    backend.save_once=wrong
    with pytest.raises(M.ControlError,match='kernel_version1'):control.operate('save-once')
    with pytest.raises(M.ControlError,match='kernel_version1'):control.operate('save-once')
    assert backend.saves==1 and backend.submits==0


@pytest.mark.parametrize('datasets,allowed',[(None,True),('v2',True),('v1',False),('v3',False),('mixed',False)])
def test_readback_attachment_version_requires_wire_pin_and_exact_v2(tmp_path,monkeypatch,datasets,allowed):
    control,backend,_=t.controller(tmp_path,monkeypatch);original=backend.kernel_info
    def response(ref,version=None):
        result=original(ref,version)
        if result is None:return None
        if datasets=='v2':result['datasets']=[M.DATASET+'/2']
        elif datasets=='v1':result['datasets']=[M.DATASET+'/1']
        elif datasets=='v3':result['datasets']=[M.DATASET+'/3']
        elif datasets=='mixed':result['datasets']=[M.DATASET+'/1',M.DATASET+'/2']
        return result
    backend.kernel_info=response
    if allowed:
        out=control.operate('save-once');assert out['kernel_version']==1 and out['dataset_version']==2
        state=M.read(control.journal);assert state['push']['get_version_pin_claimed'] is (datasets=='v2')
        assert M.read(control.work/'save-intent/request.json')['dataset_data_sources']==[M.DATASET+'/2']
    else:
        with pytest.raises(M.ControlError,match='actual_dataset_attachment'):control.operate('save-once')
        with pytest.raises(M.ControlError,match='actual_dataset_attachment'):control.operate('save-once')
    assert backend.saves==1 and backend.submits==0


def test_durable_native_save_wire_pinned_to_v1_is_rejected_after_acceptance(tmp_path,monkeypatch):
    control,backend,_=t.controller(tmp_path,monkeypatch);control.operate('save-once')
    path=control.work/'save-intent/actual_native_request_private.json';doc=M.read(path)
    doc['request']['datasetDataSources']=[M.DATASET+'/1'];t.dump(path,doc)
    with pytest.raises(M.ControlError,match='native_save_request'):control.operate('save-once')
    assert backend.saves==1


def test_prepare_refuses_old_intents_in_new_work_before_generating_notebook(tmp_path,monkeypatch):
    options=t.fixture(tmp_path,monkeypatch);intent=options['work']/'save-intent';intent.mkdir(parents=True)
    path=t.dump(intent/'request.json',{'authored_old_intent':True});before=path.read_bytes()
    with pytest.raises(M.ControlError,match='fresh_dataset_v2_controller_work'):M.prepare(**options)
    assert path.read_bytes()==before and not (options['work']/'stage5-bound.ipynb').exists()


def test_prepared_Dataset_v1_binding_is_not_silently_reinterpreted(tmp_path,monkeypatch):
    options=t.fixture(tmp_path,monkeypatch);M.prepare(**options)
    path=options['work']/'prepared.json';doc=M.read(path);doc['inputs']['dataset_version']=1;t.dump(path,doc)
    with pytest.raises(M.ControlError,match='prepared_Dataset_v2'):M.Controller(options['work'])


def test_public3_writer_and_validator_original_bytes_and_no_dataset_binding_in_validator():
    assert M.WRITER_SHA=='cae7ffad997751673a7e6478cd9d597d33d164dfde9e5142af366d4db652cf7c'
    validator=HERE.parent/'scripts/stage5_kaggle_public3_validate.py'
    assert M.sha(validator)=='616f741debb4c1f7ae527fd6d088f396517cf5b1cb163d38cdeb278d5816636b'
    tree=ast.parse(validator.read_text())
    # Its contract validates actual outputs and formal manifest, not Dataset v1.
    assert not any(isinstance(x,ast.Constant) and isinstance(x.value,str)
        and ('private-dataset-ready-receipt-v1' in x.value or x.value.endswith('casmi26-stage5-clean-gpu-assets/1')) for x in ast.walk(tree))


def test_generation_and_native_API_mutations_retain_original_3ca_code():
    old=ast.parse((HERE.parent/'scripts/stage5_kaggle_code_control_v2.py').read_text());new=ast.parse(Path(M.__file__).read_text())
    def nodes(tree):return {n.name:n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    a,b=nodes(old),nodes(new)
    for name in ('_generate','NativeBackend','explicit_api_controller','notebook_writer_binding','source_manifest_check'):
        assert ast.dump(a[name],include_attributes=False)==ast.dump(b[name],include_attributes=False)
    ca,cb=nodes(a['Controller']),nodes(b['Controller'])
    changed={'_unchanged','public','_readiness','_request','_kernel_matches'}
    assert set(ca)==set(cb)
    for name in set(ca)-changed:assert ast.dump(ca[name],include_attributes=False)==ast.dump(cb[name],include_attributes=False)
    assert M.sha(HERE.parent/'scripts/stage5_kaggle_code_control_v2.py')=='3ca5dd5cc9309f977b30b38c9ca0afef01d321bd8dfb4e7c048e68247fd04780'
