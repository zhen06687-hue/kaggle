#!/usr/bin/env python3
"""Append exact opaque-delivery lineage to the passed, unexpanded template.

No old data producer is reattributed: only the derived ancestry manifest is a
new serialized output. Existing compressed pools and MassBank ledger retain
their original SHA provenance. New native400 and the independent gate remain
mandatory. This helper performs no training, inference, network/API or Git.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re

TEMPLATE_SHA='6b8f9d9c1a0b55cfbdbc015b5535226355156d4f6a058b9fa495630b9cf78b85'
OLD_MANIFEST_SHA='e707ca58222936b1498c7e7ecb5dcd3de693551546bcc485b46f8656d8b0830c'
ORIGINAL_DATA_PRODUCER_SHA='4d3e4c14aed44270e82de53fe0e21227acffd61b9aaaa3bc9c98ca26de78e215'
SERIALIZER_SHA='d703c994d23026e5e0dd54c45604191104c3cb88b19e50ca79c69dcd46d5fe66'
MAIN_HELPER_SHA='37ef423e3a362410c3c0e44305b0b221358e87d06a1ca6b80ee5eea70431ba4f'
OLD_SPEC_SHA='3e1022361fbdc203afb3e474183500b978d03703124d69acd647bb5cfd7eca79'
OLD_MASSBANK={
 'handoff':'provenance/massbank-attributions/massbank_attribution_actual_handoff.json',
 'ledger':'provenance/massbank-attributions/massbank_attribution_accepted_pool.jsonl.gz',
 'notice':'provenance/massbank-attributions/MASSBANK_ATTRIBUTION_NOTICE.md',
 'receipt':'provenance/massbank-attributions/massbank_attribution_receipt.json'}
HEX=re.compile('[0-9a-f]{64}')

def need(v,reason):
    if not v:raise ValueError(reason)

def raw_json(d):return (json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
def digest(raw):return hashlib.sha256(raw).hexdigest()
def read(p):
    value=json.loads(Path(p).read_bytes());need(isinstance(value,dict),'actual_JSON_object_required');return value

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def descriptor(row):
    need(isinstance(row,dict) and Path(row.get('path','')).is_absolute()
        and '..' not in Path(row['path']).parts and HEX.fullmatch(row.get('sha256',''))
        and type(row.get('size_bytes')) is int and row['size_bytes']>=0,'actual_complete_artifact_descriptor_required')
    return copy.deepcopy(row)

def checked(p,expected):
    p=Path(p);need(p.is_file() and not p.is_symlink() and sha(p)==expected,'actual_regular_artifact_SHA_mismatch')
    return {'path':str(p.resolve()),'sha256':expected,'size_bytes':p.stat().st_size}

def expected_mapping():
    return {f'fold_{fold}/{kind}_pool.json.gz':f'fold_{fold}/{kind}_pool.json.gz.bin'
        for fold in range(5) for kind in ('parent','child')}

def validate_relocation(receipts,code):
    relocation=receipts['relocation']['document'];artifact=descriptor(receipts['relocation']['artifact'])
    need(artifact['sha256']==digest(raw_json(relocation)) and artifact['size_bytes']==len(raw_json(relocation)),
        'actual_canonical_relocation_receipt_document_binding_required')
    original=receipts['original_manifest'];derived=receipts['derived_manifest'];mapping=expected_mapping()
    need(digest(raw_json(original))==OLD_MANIFEST_SHA,'exact_original_e707_manifest_document_required')
    need(relocation.get('format')=='casmi26-stage5-opaque-ancestry-delivery-relocation-v1'
        and relocation.get('status')=='ACTUAL_OPAQUE_ANCESTRY_LAYOUT_BYTES_VERIFIED'
        and relocation.get('original_manifest',{}).get('sha256')==OLD_MANIFEST_SHA
        and relocation.get('serializer_source_sha256')==SERIALIZER_SHA
        and relocation.get('original_data_producer_source_sha256_preserved')==ORIGINAL_DATA_PRODUCER_SHA,
        'actual_original_ancestry_and_new_serializer_identity_required')
    need(relocation.get('renames')==mapping and relocation.get('renamed_pool_files')==10
        and relocation.get('unchanged_named_files')==21 and relocation.get('all_declared_files')==31
        and relocation.get('source_full_SHA_and_size_verified_files')==31
        and relocation.get('delivery_full_SHA_and_size_verified_files')==31,
        'actual_exact_ten_pool_and_all31_byte_verifications_required')
    for key in ('compressed_pool_bytes_changed','pool_payloads_decoded','pool_semantic_digests_recomputed',
        'training_models_CV_or_runtime_execution_performed','Kaggle_auto_extraction_or_new_deployment_tested_here'):
        need(relocation.get(key) is False,'opaque_delivery_must_not_claim_scientific_or_platform_execution:'+key)
    for key in ('original_manifest_bytes_unchanged','only_manifest_file_keys_and_fold_pool_paths_changed',
        'original_reports_audits_reference_and_scientific_fields_preserved','requires_actual_exit0_and_no_failure_marker'):
        need(relocation.get(key) is True,'actual_byte_preservation_scope_required:'+key)
    need(original.get('format')==derived.get('format')=='casmi26-stage5-historical-membership-ancestry-v1'
        and original.get('producer_source_sha256')==derived.get('producer_source_sha256')==ORIGINAL_DATA_PRODUCER_SHA,
        'original_data_producer_field_is_preserved_loader_guard')
    need(isinstance(original.get('files'),dict) and len(original['files'])==31
        and set(mapping)<=set(original['files']) and len(original.get('folds',[]))==5,
        'actual_original_31_asset_manifest_required')
    predicted=copy.deepcopy(original)
    predicted['files']={mapping.get(name,name):row for name,row in predicted['files'].items()}
    for row in predicted['folds']:
        for kind in ('parent','child'):
            name=f"fold_{row['fold']}/{kind}_pool.json.gz"
            need(row.get(kind+'_pool')==name,'actual_original_fold_pool_binding_required')
            row[kind+'_pool']=mapping[name]
    need(predicted==derived,'derived_manifest_changed_science_beyond_exact_pool_paths')
    rows=relocation.get('files',[]);need(isinstance(rows,list) and len(rows)==31
        and len({r.get('original_path') for r in rows})==31,'actual_all31_relocation_file_rows_required')
    for row in rows:
        name=row['original_path'];need(name in original['files'],'relocation_introduced_unknown_asset')
        old=original['files'][name]
        need(row.get('delivery_path')==mapping.get(name,name) and row.get('sha256')==old['sha256']
            and row.get('size_bytes')==old['size_bytes'] and row.get('path_changed') is (name in mapping),
            'actual_original_asset_SHA_size_and_path_mapping_must_match')
    target=descriptor(relocation.get('derived_manifest'))
    need(target['sha256']!=OLD_MANIFEST_SHA and target['sha256']==digest(raw_json(derived))
        and target['size_bytes']==len(raw_json(derived)),
        'actual_new_derived_manifest_serializer_bytes_required')
    need(descriptor(code['serializer'])['sha256']==SERIALIZER_SHA,'literal_d703_serializer_source_required')
    return relocation,artifact,target

def validate_preparation(receipts,code,relocation_artifact):
    prep=receipts['preparation']['document'];artifact=descriptor(receipts['preparation']['artifact'])
    need(artifact['sha256']==digest(raw_json(prep)) and artifact['size_bytes']==len(raw_json(prep)),
        'actual_canonical_preparation_receipt_document_binding_required')
    helper=descriptor(code['release_helper']);execution=prep.get('ancestry_serializer_execution',{})
    need(helper['sha256']==MAIN_HELPER_SHA,'literal_peer_reviewed_main_helper_source_required')
    need(prep.get('status')=='ACTUAL_STAGE5_RELEASE_SPEC_PREPARED'
        and prep.get('release_stage')=='development_rehearsal'
        and prep.get('wrapper_sha256')==helper['sha256']
        and prep.get('original_actual_dev_spec',{}).get('sha256')==OLD_SPEC_SHA
        and prep.get('explicit_assets')==313 and prep.get('actual_candidate_count')==4236694,
        'actual_new_main_helper_preparation_receipt_required')
    need(type(execution.get('actual_exit_code')) is int and execution.get('actual_exit_code')==0
        and execution.get('serializer',{}).get('sha256')==SERIALIZER_SHA
        and execution.get('receipt',{}).get('sha256')==relocation_artifact['sha256']
        and execution.get('receipt',{}).get('path')==relocation_artifact['path'],
        'actual_serializer_exit0_and_same_relocation_receipt_binding_required')
    need(prep.get('canonical_metadata_copies')==5 and prep.get('renamed_compressed_files')==11,
        'exact_five_canonical_metadata_copies_and_eleven_delivery_names_required')
    for key in ('original_data_producer_receipts_mutated','compressed_payload_bytes_changed',
        'actual_release_build_executed','native400_or_cv_executed_by_this_helper','training_or_embedding_or_CV_repeated'):
        need(prep.get(key) is False,'actual_preparation_must_preserve_old_producers_and_science:'+key)
    return prep,artifact,helper

def build(template,actual_receipts,actual_sourcecode):
    """Pure build -> (new context, literal code inventory, change summary).

    receipts supplies relocation/preparation {document,artifact} pairs and actual
    original_manifest/derived_manifest documents. sourcecode supplies serializer
    and release_helper descriptors plus the explicit future inventory_path.
    The caller must validate actual files/exit before treating these as evidence.
    """
    need(digest(raw_json(template))==TEMPLATE_SHA,'exact_passed_unexpanded_template_document_required')
    need(template.get('massbank')==OLD_MASSBANK,'exact_original_four_MassBank_paths_required')
    need('stage5_opaque_delivery_lineage' not in template,'fresh_template_not_previous_opaque_extension_required')
    relocation,relocation_artifact,target=validate_relocation(actual_receipts,actual_sourcecode)
    prep,prep_artifact,main_helper=validate_preparation(actual_receipts,actual_sourcecode,relocation_artifact)
    inventory_path=Path(actual_sourcecode['inventory_path'])
    need(inventory_path.is_absolute() and '..' not in inventory_path.parts,'absolute_new_code_inventory_path_required')
    members=[]
    for role,name in (('serializer','prepare_stage5_opaque_ancestry_layout.py'),
                      ('release_helper','prepare_stage5_opaque_release_remote.py')):
        row=descriptor(actual_sourcecode[role])
        members.append({'path':'scripts/'+name,'sha256':row['sha256'],'size_bytes':row['size_bytes'],
            'actual_source_origin':row['path'],'historical_execution_claimed':False})
    inventory={'format':'casmi26-stage5-opaque-delivery-current-code-inventory-v1',
        'scope':'actual current delivery serializer/orchestrator bytes, not historical training code',
        'members':members,'model_or_data_authorship_claimed':False}
    raw=raw_json(inventory);inv={'path':str(inventory_path),'sha256':digest(raw),'size_bytes':len(raw)}
    producer={'kind':'self_produced','receipt':relocation_artifact,
        'output_sha_patterns':['/derived_manifest/sha256'],
        'inputs':[{'sha_pattern':'/original_manifest/sha256','category':'data'},
                  {'sha_pattern':'/serializer_source_sha256','category':'code'}],
        'source_evidence_scope':'new manifest serialization by the exact opaque-layout helper; original e707 ancestry data and all compressed payload byte identities remain under their original producers; retained producer_source_sha256 is a loader guard, not a claim the historical producer serialized this derivative; new native400 and the stock gate are still required'}
    new=copy.deepcopy(template)
    new['inventories'].append({'artifact':inv,'author':'project_authored',
        'member_sha_pattern':'/members/*/sha256','path_field':'path'})
    new['producers'].append(producer);new['massbank']['ledger']=OLD_MASSBANK['ledger']+'.bin'
    summary={'base_template_sha256':TEMPLATE_SHA,'relocation_receipt':relocation_artifact,
        'main_preparation_receipt':prep_artifact,'code_inventory':inv,'derived_ancestry_manifest':target,
        'original_ancestry_manifest_sha256':OLD_MANIFEST_SHA,'retained_data_producer_source_sha256':ORIGINAL_DATA_PRODUCER_SHA,
        'new_manifest_serializer_source_sha256':SERIALIZER_SHA,'main_helper_source_sha256':main_helper['sha256'],
        'old_ledger_path':OLD_MASSBANK['ledger'],'new_ledger_path':new['massbank']['ledger'],
        'original_pool_and_ledger_byte_producers_preserved':True,'new_derived_manifest_producer_count':1,
        'old_native400_proof_reused_or_relabelled':False,'new_native400_and_independent_gate_still_required':True}
    new['stage5_opaque_delivery_lineage']=summary
    for key,value in template.items():
        if key not in ('inventories','producers','massbank'):need(new[key]==value,'original_context_field_changed')
    need(new['inventories'][:-1]==template['inventories'] and new['producers'][:-1]==template['producers'],
        'original_inventory_and_producer_prefix_must_remain_exact')
    need({k:v for k,v in new['massbank'].items() if k!='ledger'}=={k:v for k,v in template['massbank'].items() if k!='ledger'},
        'original_three_other_MassBank_paths_changed')
    return new,inventory,summary

def write_new(p,raw):
    p=Path(p);need(not p.exists() and not p.is_symlink(),'fresh_output_leaf_required')
    with p.open('xb') as f:os.chmod(p,0o600);f.write(raw);f.flush();os.fsync(f.fileno())
    fd=os.open(p.parent,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    return {'path':str(p),'sha256':sha(p),'size_bytes':p.stat().st_size}

def prepare(a):
    template_desc=checked(a.base_context,TEMPLATE_SHA)
    relocation_desc=checked(a.relocation_receipt,a.relocation_receipt_sha256)
    prep_desc=checked(a.preparation_receipt,a.preparation_receipt_sha256)
    relocation=read(a.relocation_receipt);prep=read(a.preparation_receipt)
    original_desc=descriptor(relocation['original_manifest']);target=descriptor(relocation['derived_manifest'])
    need(checked(original_desc['path'],OLD_MANIFEST_SHA)==original_desc
        and checked(target['path'],target['sha256'])==target,'actual_manifest_descriptor_SHA_size_or_path_changed')
    failure=Path(a.relocation_receipt).parent/'relocation_failed.json'
    need(not failure.exists() and not failure.is_symlink(),'failed_relocation_candidate_cannot_authorize_context')
    serializer=checked(a.serializer_source,SERIALIZER_SHA);main=checked(a.release_helper_source,a.release_helper_sha256)
    need(HEX.fullmatch(a.release_helper_sha256 or '') and a.release_helper_sha256!='0'*64,'actual_main_helper_SHA_required')
    out=Path(a.output);need(out.is_absolute() and not out.exists() and not out.is_symlink(),'fresh_absolute_output_required')
    receipts={'relocation':{'document':relocation,'artifact':relocation_desc},
        'preparation':{'document':prep,'artifact':prep_desc},
        'original_manifest':read(original_desc['path']),'derived_manifest':read(target['path'])}
    sources={'serializer':serializer,'release_helper':main,'inventory_path':str(out/'opaque_delivery_code_inventory.json')}
    context,inventory,summary=build(read(a.base_context),receipts,sources)
    out.mkdir(mode=0o700,parents=True)
    try:
        inv=write_new(out/'opaque_delivery_code_inventory.json',raw_json(inventory))
        need(inv==summary['code_inventory'],'actual_code_inventory_serialization_changed')
        ctx=write_new(out/'source_context_opaque_delivery_actual.json',raw_json(context))
        receipt={'format':'casmi26-stage5-opaque-delivery-context-extension-v1',
            'status':'OPAQUE_DELIVERY_LINEAGE_REGISTERED_PENDING_NEW_RUNTIME_AND_FULL_GATE',
            'base_context':template_desc,'new_context':ctx,'change_summary':summary,
            'original_registry_and_science_disclosures_preserved':True,
            'old_data_license_producers_preserved':True,'new_data_or_model_payloads_computed':False,
            'new_native400_or_gate_executed_here':False,'generator_source_sha256':sha(__file__)}
        proof=write_new(out/'opaque_delivery_context_extension_receipt.json',raw_json(receipt))
        return {'status':receipt['status'],'new_context':ctx,'extension_receipt':proof,
            'new_native400_and_stock_gate_still_required':True,'science_executed':False}
    except BaseException as error:
        marker=out/'extension_failed.json'
        try:
            if not marker.exists():write_new(marker,raw_json({'status':'OPAQUE_CONTEXT_EXTENSION_FAILED',
                'error_class':type(error).__name__,'partial_output_preserved':True}))
        except BaseException:pass
        raise

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('base-context','relocation-receipt','preparation-receipt','serializer-source','release-helper-source','output'):
        p.add_argument('--'+name,type=Path,required=True)
    for name in ('relocation-receipt-sha256','preparation-receipt-sha256','release-helper-sha256'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--execute',action='store_true');a=p.parse_args(argv);os.umask(0o077)
    try:
        need(a.execute,'explicit_execute_required');print(json.dumps(prepare(a),sort_keys=True));return 0
    except BaseException as error:
        print(json.dumps({'status':'OPAQUE_CONTEXT_EXTENSION_REJECTED_OR_FAILED','error_class':type(error).__name__,
            'success_claimed':False},sort_keys=True));return 1

if __name__=='__main__':raise SystemExit(main())
