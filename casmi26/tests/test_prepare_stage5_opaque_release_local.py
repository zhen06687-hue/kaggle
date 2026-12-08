"""Delivery derivation contracts on real small immutable metadata; no science."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

HERE=Path(__file__).resolve().parents[1]/'scripts'
spec=importlib.util.spec_from_file_location('opaque_release',HERE/'prepare_stage5_opaque_release_remote.py');M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)
spec2=importlib.util.spec_from_file_location('opaque_ancestry',HERE/'prepare_stage5_opaque_ancestry_layout.py');A=importlib.util.module_from_spec(spec2);spec2.loader.exec_module(A)
OLD=HERE/'r8_actual_v3_dev_spec_for_opaque_recovery_r1/stage5/release/stage5-r8-release-runtime-v3/dev-release-spec.json'
ANCESTRY=HERE/'r8_actual_v3_metadata_for_opaque_recovery_r1/stage5/provenance/membership-ancestry/manifest.json'

def inputs():
    if not OLD.is_file() or not ANCESTRY.is_file():pytest.skip('actual control-only deployment metadata is not distributed')
    old=json.loads(OLD.read_text());manifest=json.loads(ANCESTRY.read_text());derived,mapping=A.transform(manifest)
    body=(json.dumps(derived,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    receipt={'original_manifest':{'sha256':M.OLD_ANCESTRY_SHA},'status':'ACTUAL_OPAQUE_ANCESTRY_LAYOUT_BYTES_VERIFIED','renames':mapping,'serializer_source_sha256':M.ANCESTRY_HELPER_SHA,'all_declared_files':31,'source_full_SHA_and_size_verified_files':31,'delivery_full_SHA_and_size_verified_files':31,'compressed_pool_bytes_changed':False,'derived_manifest':{'sha256':hashlib.sha256(body).hexdigest(),'size_bytes':len(body)}}
    return old,receipt

def test_actual_spec_digest_and_every_scientific_byte_role_stays_same():
    if not OLD.is_file():pytest.skip('actual control-only deployment metadata is not distributed')
    assert M.sha(OLD)==M.OLD_SPEC_SHA
    old,r=inputs();before=copy.deepcopy(old);new,changes=M.derive_development(old,r,ancestry_root=Path('/new/opaque-ancestry'),metadata_root=Path('/new/dev-release-spec-metadata'))
    assert old==before and len(new['assets'])==313 and new['include_project_source'] is True
    by={x['path']:x for x in new['assets']};assert not any(x.endswith('.gz') for x in by)
    assert len([x for x in by if x.endswith('.gz.bin')])==11
    for x in old['assets']:
        n=x['path']+'.bin' if x['path'].endswith('.gz') else x['path'];y=by[n]
        if n!='membership_ancestry/manifest.json':assert M.row(y)=={**M.row(x),'path':n}
    for k in set(old)-{'assets','layout'}:assert new[k]==old[k]
    assert new['layout']=={**old['layout'],'training_membership_ancestry':{'root':'membership_ancestry','manifest_sha256':r['derived_manifest']['sha256']}}
    for n in M.OWN_METADATA:assert by[n]['source']=='/new/dev-release-spec-metadata/'+Path(n).name
    assert by[M.OLD_LEDGER+'.bin']['source']==next(x['source'] for x in old['assets'] if x['path']==M.OLD_LEDGER)
    assert len(changes)==38 # 32 ancestry entries + 5 canonical metadata copies + ledger path.

@pytest.mark.parametrize('mutation', ['extra','missing','scientific','wrongproducer','wrongreceipt','partialhash'])
def test_invalid_derivation_inputs_are_rejected(mutation):
    old,r=inputs()
    if mutation=='extra':old['assets'].append(copy.deepcopy(old['assets'][0]))
    elif mutation=='missing':old['assets'].pop()
    elif mutation=='scientific':old['candidate_count']=4230315
    elif mutation=='wrongproducer':r['serializer_source_sha256']='a'*64
    elif mutation=='wrongreceipt':r['status']='PLANNED'
    elif mutation=='partialhash':r['delivery_full_SHA_and_size_verified_files']=30
    with pytest.raises(ValueError):M.derive_development(old,r,ancestry_root=Path('/new'),metadata_root=Path('/meta'))

def test_unchanged_model_and_runtime_actual_metadata_have_no_hidden_ancestry_pin():
    root=HERE/'r8_actual_v3_metadata_for_opaque_recovery_r1/stage5/release/stage5-r8-release-runtime-v3/dev-release-spec-metadata'
    old,_=inputs();rows={x['path']:x for x in old['assets']}
    for name in ('model_provenance.json','runtime_config.json'):
        assert M.sha(root/name)==rows[name]['sha256']
        assert M.OLD_ANCESTRY_SHA not in (root/name).read_text()

def test_writer_refuses_history_overwrite(tmp_path):
    p=tmp_path/'receipt';p.write_bytes(b'historical');
    with pytest.raises(ValueError,match='fresh_output'):M.write_new(p,b'new')
    assert p.read_bytes()==b'historical'

def test_formal_refuses_old_or_missing_new_subject_before_assembling_any_bundle(tmp_path):
    dev=tmp_path/'dev';dev.mkdir();M.write_json(dev/'stage5_bundle_manifest.json',{'release_stage':'development_rehearsal','files':[{'path':str(i)} for i in range(385)]})
    native=tmp_path/'native';native.mkdir();M.write_json(native/'stage5_offline_inference_report.json',{'actual_inference_molecules':400,'fallback_molecules':0,'bundle_verification':{'manifest_sha256':'1'*64}})
    M.write_json(native/'proof.json',{'status':'STAGE5_ACTUAL_400_NATIVE_OFFLINE_INFERENCE_VERIFIED','actual_400_assertions_passed':True,'child_exit_code':0,'inference_report_sha256':M.sha(native/'stage5_offline_inference_report.json'),'bundle_manifest_sha256':'1'*64})
    M.write_json(tmp_path/'gate.json',{'subject_dev_manifest_sha256':'1'*64})
    with pytest.raises(ValueError,match='new_subject_native400'):
        M.formal_spec({'release_stage':'development_rehearsal','assets':[{}]*313},M.read(dev/'stage5_bundle_manifest.json'),source=tmp_path,development_bundle=dev,offline400_root=native,native400_proof=native/'proof.json',compliance=tmp_path/'gate.json')

def test_unchanged_generic_builder_automatic_72_source_roster_matches_actual_dev385():
    source=HERE/'sealed-r8-control/casmi26'
    manifest=HERE/'r8_v3_dev_manifest_actual_return_r1/stage5/release/stage5-r8-release-runtime-v3/dev-bundle/stage5_bundle_manifest.json'
    if not manifest.is_file():pytest.skip('actual control-only development manifest is not distributed')
    assert M.sha(source/'scripts/build_stage5_bundle.py')==M.BUILDER_SHA
    assert M.sha(source/'src/inference/stage5_bundle.py')==M.CORE_SHA
    original,_=inputs();explicit={x['path'] for x in original['assets']}
    measured=json.loads(manifest.read_text())
    expected={x['path']:M.row(x) for x in measured['files'] if x['path'] not in explicit}
    actual={x['path']:M.row(x) for x in M.automatic_source_rows(source)}
    assert len(expected)==72 and actual==expected

def test_frozen_membership_reader_really_decodes_unchanged_opaque_gzip(tmp_path):
    path=HERE/'sealed-r8-control/casmi26/src/inference/stage5_membership_ancestry.py'
    if not path.is_file():path=HERE.parent/'src/inference/stage5_membership_ancestry.py'
    spec=importlib.util.spec_from_file_location('frozen_ancestry_reader',path);reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    assert M.sha(path)=='4d3e4c14aed44270e82de53fe0e21227acffd61b9aaaa3bc9c98ca26de78e215'
    rows=[{'key':'A'*14,'smiles':'C','formula':'CH4','exact_mass':16.0,'row_ids':[0],'domain_row_ids':[0],'natural_row_ids':[]}]
    original=tmp_path/'pool.json.gz';reader.write_pool(original,rows);opaque=tmp_path/'pool.json.gz.bin';opaque.write_bytes(original.read_bytes())
    assert M.sha(opaque)==M.sha(original) and reader.read_pool(opaque)==rows
    canonical=reader.canonical_pool(rows);digest=reader.pool_digest(canonical)
    assert reader.verify_subset(reader.read_pool(opaque),reader.read_pool(opaque),parent_digest=digest,child_digest=digest)['child_molecules']==1
