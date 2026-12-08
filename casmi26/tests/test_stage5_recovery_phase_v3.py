"""Fresh release identities retain science/dependency guards; no remote run."""
import importlib.util
from pathlib import Path
import types
import pytest

S=Path(__file__).resolve().parents[1]/'scripts'
spec=importlib.util.spec_from_file_location('public_recovery_dag_v3',S/'stage5_recovery_dag_builder_v3.py')
b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
INV='99ec141b7f5a88eeca12fb70a5d29e8fc33237fe39e5c29cbcc40f1e1d163935'
HELPER='d3f70b9d8fd4d9548f4829b160cb9c9662b4b1b64474c48b06238d82ec6ed4af'
FRAGMENT='f712010f9b021e6b569e0770f92d686b401033a379c6f4bffc23f9d82408d070'
NAME='compliance_evidence_assets_r8_actual.json'

def descriptor(path,digest='a'*64):return {'path':str(path),'sha256':digest}

def test_fresh_runtime_plan_uses_new_work_and_existing_successful_evaluation(tmp_path):
    c=b.runtime_config({'root':str(tmp_path/'compute')},'a'*64,INV,
        descriptor(tmp_path/'fragment.json',FRAGMENT),HELPER)
    assert c['phase_id']==b.RUNTIME_PHASE and c['work'].endswith('/'+b.RUNTIME_PHASE)
    assert c['evaluation_work'].endswith('/stage5-r8-eval-v3')
    assert c['source_inventory_sha256']==INV and c['release_helper']['sha256']==HELPER

def test_formal_machine_gate_depends_on_actual_new_runtime_scope(tmp_path):
    text=b.build_formal(S/'stage5_formal_close_dag_remote.py',INV,'a'*64,'b'*64,FRAGMENT,26,NAME,HELPER)
    m=types.ModuleType('fixture_formal_scope_v3');m.__file__='<fixture>'
    exec(compile(text,'<formal-scope-contract>','exec'),m.__dict__)
    assert b.RUNTIME_PHASE+'-native400' in m.EXTERNAL
    assert b.OLD_RUNTIME_PHASE+'-native400' not in m.EXTERNAL
    root=tmp_path/'compute';plan_path=root/'stage5/runtime/release-plans'/(b.RUNTIME_PHASE+'.json')
    c=b.formal_config({'root':str(root),'gate':descriptor(tmp_path/'gate.py'),
        'review_builder':descriptor(tmp_path/'review-builder.py')},'c'*64,INV,'a'*64,descriptor(plan_path,'b'*64),
        descriptor(tmp_path/'finalizer.py'),descriptor(tmp_path/'context.json'),
        descriptor(tmp_path/'fragment.json',FRAGMENT),HELPER)
    local_plan=tmp_path/'formal-plan.json';m.make_plan(c,local_plan);plan=m.load_plan(local_plan)
    job=m.job_spec(plan,'machine-gate',local_plan,m.sha(local_plan),tmp_path/'binding.json','d'*64)
    assert job['job_id']==b.FORMAL_PHASE+'-machine-gate'
    assert any(x['exit_path'].endswith(b.RUNTIME_PHASE+'-native400.exit.json') for x in job['deps'])
    assert all(b.OLD_RUNTIME_PHASE not in x['exit_path'] for x in job['deps'])

def test_old_failed_runtime_plan_cannot_be_renamed_into_the_new_formal_dependency(tmp_path):
    root=tmp_path/'compute'
    with pytest.raises(ValueError,match='new_runtime_v3'):
        b.formal_config({'root':str(root)},'a'*64,INV,'b'*64,
            descriptor(root/'stage5/runtime/release-plans'/(b.OLD_RUNTIME_PHASE+'.json')),
            descriptor(tmp_path/'finalizer.py'),descriptor(tmp_path/'context.json'),
            descriptor(tmp_path/'fragment.json',FRAGMENT),HELPER)

def test_license_reference_is_an_immutable_descriptor_not_an_installation_claim(tmp_path):
    receipt=descriptor(tmp_path/'actual-license-receipt.json')
    c=b.attach_license_receipt({},receipt);receipt['sha256']='b'*64
    assert c['license_supplement_receipt']['sha256']=='a'*64
    assert not Path(c['license_supplement_receipt']['path']).exists()
    with pytest.raises(ValueError,match='supplement'):
        b.attach_license_receipt({},descriptor('relative.json'))
