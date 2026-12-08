"""Pure source and exact opaque-credit byte boundary tests, not audit proofs."""
import ast
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE=Path(__file__).resolve().parents[1]/'scripts'
SPEC=importlib.util.spec_from_file_location('opaque_finalizer_builder',HERE/'stage5_opaque_finalizer_builder.py')
M=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(M)
TEMPLATE=HERE/'complete_stage5_r8_actual_dev_source_context_for_release_v3.py'


def pins():
    return {'runtime_wrapper_sha256':'1'*64,'runtime_plan_sha256':'2'*64,
            'dev_builder_sha256':'3'*64,'runtime_phase_id':'stage5-r8-release-runtime-v4'}


def generated():
    body=M.build(TEMPLATE.read_text(),pins())
    namespace={'__name__':'opaque_finalizer_contract_fixture','__file__':str(TEMPLATE)}
    exec(compile(body,str(TEMPLATE),'exec'),namespace)
    return SimpleNamespace(**namespace)


def function(source,name):
    node=next(x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef) and x.name==name)
    return ast.dump(node,include_attributes=False)


def test_only_deployment_pins_and_massbank_method_change_science_guards_preserved():
    before=TEMPLATE.read_bytes();original=before.decode();new=M.build(original,pins());ast.parse(new)
    assert TEMPLATE.read_bytes()==before
    for old in (M.OLD_RUNTIME_WRAPPER_SHA256,M.OLD_RUNTIME_PLAN_SHA256,M.OLD_DEV_BUILDER_SHA256,
                'stage5-r8-release-runtime-v3-native400'):
        assert old not in new
    for name in ('project_inventory','checked_eval_execution','verified_forward_components','production_trees',
                 'verify_r8_recovery','r8_probe_checks','validate_recovery_scope'):
        if any(isinstance(x,ast.FunctionDef) and x.name==name for x in ast.parse(original).body):
            assert function(original,name)==function(new,name)
    assert 'unknown_actual_dev_asset_lineage' in new
    assert "'native_network_isolation_verified') is True" in new
    assert "'assertions_count')==10" in new


def test_exact_one_ledger_alias_and_declared_source_read_are_explicit():
    new=M.build(TEMPLATE.read_text(),pins())
    assert repr(M.NEW_LEDGER) in new and repr(M.OLD_LEDGER) in new
    assert 'file=exact_source(a,row,declared,source)' in new
    assert 'opaque_dev_cannot_ship_duplicate_ledger_alias' in new
    assert 'massbank_credit_descriptors(a,context,rows,known,declared)' in new


@pytest.mark.parametrize('key,old', [('runtime_wrapper_sha256',M.OLD_RUNTIME_WRAPPER_SHA256),
    ('runtime_plan_sha256',M.OLD_RUNTIME_PLAN_SHA256),('dev_builder_sha256',M.OLD_DEV_BUILDER_SHA256)])
def test_missing_or_historical_deployment_pin_cannot_relabel_prior_execution(key,old):
    for invalid in (None,'0'*64,old):
        p=pins();p[key]=invalid
        with pytest.raises(ValueError,match='actual_new_opaque'):
            M.build(TEMPLATE.read_text(),p)


def test_template_and_runtime_scope_are_exact():
    with pytest.raises(ValueError,match='immutable_4eed'):
        M.build(TEMPLATE.read_text()+'\n',pins())
    p=pins();p['runtime_phase_id']='stage5-r8-release-runtime-v3'
    with pytest.raises(ValueError,match='runtime_v4'):
        M.build(TEMPLATE.read_text(),p)


@pytest.mark.parametrize('mapping', [{}, {'ledger':M.OLD_LEDGER}, {'ledger':M.NEW_LEDGER+'.other'}])
def test_massbank_invalid_alias_review_refused_before_original_receipts_read(tmp_path,mapping):
    g=generated()
    with pytest.raises(ValueError,match='exact_one_opaque'):
        g.massbank_credit_descriptors(SimpleNamespace(dev_bundle=tmp_path),{'massbank':mapping},{},set(),{})


def test_exact_source_accepts_same_gzip_bytes_under_opaque_name_and_rejects_changed_payload(tmp_path):
    g=generated();source=tmp_path/'original.jsonl.gz'
    with source.open('wb') as stream:
        with gzip.GzipFile(filename='',mode='wb',fileobj=stream,mtime=0) as zipped:
            zipped.write(b'{"fixture":"byte-contract-only"}\n')
    bundle=tmp_path/'bundle';dest=bundle/M.NEW_LEDGER;dest.parent.mkdir(parents=True)
    dest.write_bytes(source.read_bytes())
    row={'path':M.NEW_LEDGER,'role':'license','sha256':g.sha(source),'size_bytes':source.stat().st_size}
    declared={M.NEW_LEDGER:{**row,'source':str(source)}}
    assert g.exact_source(SimpleNamespace(dev_bundle=bundle),row,declared,source)==source
    assert gzip.open(dest,'rb').read()==b'{"fixture":"byte-contract-only"}\n'
    dest.write_bytes(b'not original compressed bytes')
    with pytest.raises(ValueError,match='actual_source_or_dev_bytes_changed'):
        g.exact_source(SimpleNamespace(dev_bundle=bundle),row,declared,source)


def test_existing_generated_finalizer_is_never_overwritten(tmp_path):
    p=tmp_path/'prior.py';p.write_bytes(b'original frozen source')
    with pytest.raises(ValueError,match='preserve_prior'):
        M.write_new(p,b'changed')
    assert p.read_bytes()==b'original frozen source'


def test_actual_original_dev_spec_has_exact_eleven_gzip_assets_and_five_fixed_metadata_origins():
    p=HERE/'r8_actual_v3_dev_spec_for_opaque_recovery_r1/stage5/release/stage5-r8-release-runtime-v3/dev-release-spec.json'
    if not p.is_file():
        pytest.skip('control-only original actual dev-spec evidence not present')
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='3e1022361fbdc203afb3e474183500b978d03703124d69acd647bb5cfd7eca79'
    value=json.loads(p.read_text());rows={r['path']:r for r in value['assets']}
    gzip_names={name for name in rows if name.endswith('.gz')}
    expected={M.OLD_LEDGER}|{f'membership_ancestry/fold_{fold}/{kind}_pool.json.gz'
        for fold in range(5) for kind in ('parent','child')}
    assert gzip_names==expected and len(rows)==313
    names={'model_provenance.json','runtime_config.json','feature_contract.json','forward_config.json',
           'proofs/smoke24_actual_adapter.json'}
    for name in names:
        assert Path(rows[name]['source']).parent.name=='dev-release-spec-metadata'
        assert rows[name]['role'] in {'config','proof'}
    assert rows[M.OLD_LEDGER]['role']=='license'
    assert value['layout']['training_membership_ancestry']['manifest_sha256']=='e707ca58222936b1498c7e7ecb5dcd3de693551546bcc485b46f8656d8b0830c'
