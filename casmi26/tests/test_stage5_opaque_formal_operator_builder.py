"""Pure final-DAG delta and actual-spec command binding tests; no launch."""
import ast
import hashlib
import importlib.util
from pathlib import Path

import pytest

HERE=Path(__file__).resolve().parents[1]/'scripts'
SPEC=importlib.util.spec_from_file_location('opaque_formal_operator_builder',HERE/'stage5_opaque_formal_operator_builder.py')
M=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(M)
TEMPLATE=HERE/'stage5_recovery_formal_close_dag_remote_v3.py'


def pins():
    return {'runtime_wrapper_sha256':'1'*64,'runtime_plan_sha256':'2'*64,
            'release_helper_sha256':'3'*64,'formal_phase_id':'stage5-r8-formal-close-v6'}


def generated():
    namespace={'__name__':'opaque_formal_operator_contract_fixture','__file__':str(TEMPLATE)}
    exec(compile(M.build(TEMPLATE.read_text(),pins()),str(TEMPLATE),'exec'),namespace)
    return namespace


def test_only_exact_deployment_pins_phase_and_formal_cli_changed():
    before=TEMPLATE.read_bytes();old=before.decode();new=M.build(old,pins());ast.parse(new)
    assert TEMPLATE.read_bytes()==before
    for value in (M.OLD_RUNTIME_WRAPPER,M.OLD_RUNTIME_PLAN,M.OLD_HELPER,'stage5-r8-release-runtime-v3'):
        assert value not in new
    assert new.count('stage5-r8-release-runtime-v4')==4
    for name in ('machine_commands','verify_machine','verify_formal','validate_files','supervision','dependencies'):
        assert M.function_source(new,name)==M.function_source(old,name)
    assert 'absolute_zero_indirect_nist_claim' in new
    assert 'preserve_prior_close_phase_choose_new_scope_after_failure' in new


def test_new_formal_cli_uses_real_new_dev_spec_SHA_and_same_runtime_native_proofs(tmp_path):
    g=generated();dev_spec=tmp_path/'dev-release-spec.json';dev_spec.write_text('{"fixture":"actual-file-hash-only"}\n')
    p={'dev_spec':dev_spec,**{name:tmp_path/name for name in ('dev','native','native_proof','compliance',
        'formal_spec','formal_bundle','formal_notebook')}}
    plan={'python':'/actual/python','source':'/actual/sealed-r8',
          'release_helper':{'path':'/actual/NEW-helper.py'}}
    command=g['formal_command'](plan,p)
    expected={'--source':plan['source'],'--release-stage':'formal','--previous-dev-spec':str(dev_spec),
        '--previous-dev-spec-sha256':hashlib.sha256(dev_spec.read_bytes()).hexdigest(),
        '--development-bundle':str(p['dev']),'--offline400-root':str(p['native']),
        '--native400-proof':str(p['native_proof']),'--compliance':str(p['compliance']),
        '--output':str(p['formal_spec']),'--build-output':str(p['formal_bundle']),
        '--notebook':str(p['formal_notebook']),'--python':plan['python']}
    assert command[:2]==[plan['python'],plan['release_helper']['path']]
    assert dict(zip(command[2::2],command[3::2]))==expected
    assert '--root' not in command and '--evaluation-spec' not in command


@pytest.mark.parametrize('key,old', [('runtime_wrapper_sha256',M.OLD_RUNTIME_WRAPPER),
    ('runtime_plan_sha256',M.OLD_RUNTIME_PLAN),('release_helper_sha256',M.OLD_HELPER)])
def test_missing_zero_or_old_dependency_pins_cannot_relabel_previous_execution(key,old):
    for value in (None,'0'*64,old):
        p=pins();p[key]=value
        with pytest.raises(ValueError,match='actual_new_opaque_formal'):
            M.build(TEMPLATE.read_text(),p)


def test_original_template_and_fresh_formal_phase_are_exact():
    with pytest.raises(ValueError,match='immutable_00ad'):
        M.build(TEMPLATE.read_text()+'\n',pins())
    p=pins();p['formal_phase_id']='stage5-r8-formal-close-v5'
    with pytest.raises(ValueError,match='formal_v6'):
        M.build(TEMPLATE.read_text(),p)


def test_existing_operator_or_receipt_preserved(tmp_path):
    p=tmp_path/'old.py';p.write_bytes(b'original')
    with pytest.raises(ValueError,match='preserve_previous'):
        M.write_new(p,b'changed')
    assert p.read_bytes()==b'original'
