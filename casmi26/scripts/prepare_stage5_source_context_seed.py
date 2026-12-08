#!/usr/bin/env python3
"""Assemble a partial, controller-only source context from actual pinned proofs.

No actual development bundle is assumed. This is neither a complete origin
review nor a compliance receipt. Unspecified scientific outputs stay unresolved.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

PINS = {
    'inherited': ('inherited-source-registry-seed-control-r1/inherited_source_registry_seed.json',
        '369d95dc4f8976596eaedc0d9f7ee3878ea262a479543c3488802f290b471043'),
    'forward': ('forward-official-source-seed-control-r1/official_forward_acquisition_verified.json',
        '6a1faf3c4edf063d3d443fb0a910f277b3aead288d14d691be8de0b01890bdcb'),
    'author_inventory': ('forward-official-source-seed-control-r1/author_inventory.json',
        'e43049bb43879d518b97b66e807d8e57e024d96ce33d7219e9c5299521eff6d5'),
    'historical': ('known-stage3-training-source-review-control-r1/known_stage3_training_source_review.json',
        '16dd3cdbf1df0da0f77dc16e8668eded2c7b6137d3d434c2e3dec8c9815ef14f'),
    'train_bridge': ('official-train-byte-bridge-control-r1/official_zip_train_member_readonly_identity_bridge.json',
        '5280e790d9f76ef2a61ca44b43ae3ff15fcb5251d3deee13f896848e8fd744ae'),
    'r3_evidence': ('compliance_evidence_assets_controller_r3.json',
        'c159a4fcd10baa35fdf80153c0828f44bef3577b0b3268712505dd6b1863f142'),
}
COMPETITION = 'https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra'
HOST_IDS = ('742991','744338','748882','761105','764288')
OWN_HELPERS = ('prepare_forward_official_source_seed.py', 'prepare_known_stage3_training_source_review.py')
FORMAT = 'stage5-actual-asset-review-context-seed-v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def actual(path, expected=None, size=None):
    path=Path(path)
    require(path.is_file() and not path.is_symlink(), 'Actual regular context evidence is absent')
    before=path.stat()
    require(size is None or before.st_size==size,'Actual context evidence size differs')
    digest=sha(path)
    require(expected is None or digest==expected,'Actual context evidence SHA differs')
    after=path.stat()
    require((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==
            (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns),'Context evidence changed during hashing')
    return {'path':str(path.resolve()),'sha256':digest,'size_bytes':before.st_size}


def verify_artifact(spec):
    return actual(spec['path'],spec['sha256'],spec.get('size_bytes',spec.get('bytes')))


def read(spec):
    return json.loads(Path(spec['path']).read_text())


def write_new(path,document):
    with Path(path).open('x') as stream:
        os.fchmod(stream.fileno(),0o600)
        json.dump(document,stream,indent=2,sort_keys=True,allow_nan=False)
        stream.write('\n');stream.flush();os.fsync(stream.fileno())


def inventory_descriptor(artifact,author='project_authored',archive_sha_pointer=None):
    result={'artifact':verify_artifact(artifact),'author':author,'member_sha_pattern':'/members/*/sha256','path_field':'path'}
    if author=='coleygroup_pinned_author':
        require(archive_sha_pointer is not None,'Original-author inventory needs the original archive pointer')
        result['archive_sha_pointer']=archive_sha_pointer
    return result


def verify_inventory(spec,source_root=None):
    artifact=verify_artifact(spec);document=read(artifact)
    require(isinstance(document.get('members'),list) and document['members'],'Actual inventoried members required')
    for member in document['members']:
        path=Path(member['path'])
        if not path.is_absolute():
            require(source_root is not None,'Relative inventoried source needs its explicit source root')
            path=Path(source_root)/path
        actual(path,member['sha256'],member.get('size_bytes',member.get('bytes')))
    return artifact


def historical_descriptor(spec):
    artifact=verify_artifact(spec);document=read(artifact)
    require(document.get('status')=='KNOWN_TEN_OWN_STAGE3_HISTORICAL_TRAINING_SOURCE_RECORDS_REVIEWED'
            and document.get('actual_checkpoint_records')==10
            and document.get('original_per_checkpoint_execution_code_digest_available') is False,
            'Exact scoped historical own-training review required')
    checkpoints=document['checkpoints']
    require(set(checkpoints)=={f'fold_{fold}_{kind}' for fold in range(5) for kind in ('retriever','formula')}
            and {name:row['checkpoint_sha256'] for name,row in checkpoints.items()}==document['exact_known_checkpoint_sha256_allowlist'],
            'Historical descriptor is outside its ten explicit reviewed weights')
    wrappers={name:verify_artifact(row['wrapper_report']) for name,row in checkpoints.items()}
    archive={name:verify_artifact(value) for name,value in document['archived_public_evidence'].items()}
    reproduction=verify_artifact(document['preserved_reproduction_source_inventory'])
    reproduction_doc=read(reproduction)
    verify_inventory(reproduction,reproduction_doc['source_root'])
    return {'review':artifact,'reproduction_inventory':reproduction,'wrapper_reports':wrappers,'archive_evidence':archive}


def readonly_bridge_descriptor(artifact,output_pointer,data_input_pointer,code_input_pointer):
    document=read(verify_artifact(artifact))
    require(document.get('legacy_pipeline_reexecuted') is False
            and document.get('historical_execution_code_sha_claimed') is False,
            'Read-only identity bridge must retain its present-time scope')
    return {'kind':'self_produced','receipt':verify_artifact(artifact),'output_sha_patterns':[output_pointer],
        'inputs':[{'sha_pattern':data_input_pointer,'category':'data'},
                  {'sha_pattern':code_input_pointer,'category':'code'}],
        'descriptor_scope':'current read-only byte identity bridge; not a historical pipeline execution'}


def prepare(args):
    operator=Path(args.operator_root)
    inputs={name:actual(operator/relative,digest) for name,(relative,digest) in PINS.items()}
    inherited=read(inputs['inherited']);forward=read(inputs['forward']);author=read(inputs['author_inventory'])
    r3=read(inputs['r3_evidence']);train_bridge=read(inputs['train_bridge'])
    require(inherited.get('format')=='stage5-inherited-primary-source-registry-seed-v1'
            and inherited.get('meta',{}).get('remote_mapping_executed') is False,
            'Actual controller-only inherited source seed required')
    registry=dict(inherited['source_registry'])
    require(set(registry)=={'coconut','lotus','npatlas','chebi','massspecgym','official_competition'},
            'Inherited source root set differs')
    require(forward.get('cached_bytes_verified_now_not_redownloaded') is True
            and set(forward['checkpoints'])=={'iceberg_generator','iceberg_intensity','glacier'},
            'Actual three-weight author cache verification required')
    require(forward['author_inventory']['sha256']==inputs['author_inventory']['sha256']
            and author.get('runtime_source_files')==118 and len(author.get('members',[]))==122,
            'Pinned author inventory/source set differs')
    verify_inventory(inputs['author_inventory'],author['author_source_root'])
    require(r3.get('format')=='stage5-compliance-evidence-assets-v1'
            and len(r3.get('assets',[]))==19 and r3.get('remote_mapping_executed') is False,
            'The frozen nineteen-file controller r3 evidence fragment is required')
    r3_assets={row['path']:row for row in r3['assets']}
    require(len(r3_assets)==19,'Duplicate frozen evidence paths')
    for row in r3_assets.values():actual(row['source'],row['sha256'],row['size_bytes'])
    inherited_inventory=verify_inventory(inherited['current_verifier_source_inventory'])
    coconut_bridge=verify_artifact(inherited['coconut_readonly_member_identity_bridge'])
    train_inventory=verify_inventory(train_bridge['current_verifier_inventory'])
    historical=historical_descriptor(inputs['historical'])
    inventories=[inventory_descriptor(inherited_inventory),inventory_descriptor(train_inventory),
        inventory_descriptor(inputs['author_inventory'],'coleygroup_pinned_author','/author_archive_sha256'),
        inventory_descriptor(historical['reproduction_inventory'])]
    responses={};root_plans=[]
    for topic in HOST_IDS:
        row=r3_assets['provenance/host/topic-'+topic+'.json']
        artifact=actual(row['source'],row['sha256'],row['size_bytes']);document=read(artifact)
        expected_relative='/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/'+topic
        require(str(document.get('topic',{}).get('id'))==topic and document['topic']['url']==expected_relative,
                'Original host topic response URL/id differs')
        key='host_topic_'+topic
        responses[key]={'sha256':artifact['sha256'],'size_bytes':artifact['size_bytes'],
            'primary_url':COMPETITION+'/discussion/'+topic,'cached_artifact':artifact,
            'origin_evidence':'original pinned public topic response id/url and its recorded checksum'}
        root_plans.append((key,'official_competition',responses[key]['primary_url'],artifact,
                           'official_competition_rules',[artifact]))
    acquisition=verify_artifact(inherited['acquisition_manifest']);acquisition_doc=read(acquisition)
    for source_index in range(1,6):
        item=acquisition_doc['sources'][source_index]
        family=item['source']
        for sidecar_index,sidecar in enumerate(item['license_sidecars']):
            candidates=[row for row in r3_assets.values() if row['sha256']==sidecar['sha256']]
            require(candidates,'The acquired original-license sidecar is absent from frozen r3')
            selected=next((row for row in candidates if row['path'].startswith('provenance/structure-sources/')),candidates[0])
            artifact=actual(selected['source'],sidecar['sha256'],sidecar['size_bytes'])
            key=family+'_license_response_'+str(sidecar_index)
            responses[key]={'sha256':artifact['sha256'],'size_bytes':artifact['size_bytes'],
                'primary_url':sidecar['provenance_url'],'cached_artifact':artifact,
                'origin_acquisition_manifest_sha256':acquisition['sha256'],
                'origin_record_pointer':f'/sources/{source_index}/license_sidecars/{sidecar_index}',
                'origin_evidence':'original pinned actual acquisition manifest sidecar URL and checksum'}
            root_plans.append((key,family,sidecar['provenance_url'],artifact,'permissive_source_license',[artifact]))
    require(len(responses)==11,'Exactly five host responses and six actual sidecars required')
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False,mode=0o700)
    cached_receipt={'status':'CURRENT_CACHED_PRIMARY_RESPONSE_BYTES_CHECKSUM_VERIFIED',
        'cached_primary_responses':responses,'original_acquisition_manifest':acquisition,
        'input_r3_fragment':inputs['r3_evidence'],'fresh_download_or_api_call_performed':False,
        'original_http_response_status_reconstructed':False,'controller_absolute_paths_only':True,
        'remote_mapping_executed':False,'verification_helper_sha256':sha(__file__)}
    cached_path=output/'cached_primary_response_checksums.json';write_new(cached_path,cached_receipt)
    cached_artifact=actual(cached_path)
    for key,family,url,artifact,basis,permission in root_plans:
        registry[key]={'family':family,'primary_url':url,'sha256':artifact['sha256'],'receipt':cached_artifact,
            'receipt_payload_sha_pointer':'/cached_primary_responses/'+key+'/sha256',
            'permission_basis':basis,'license_evidence':permission,
            'receipt_scope':'present cached response bytes checksum; no new download or independent legal certification'}
    # Only these four actual metadata documents are inventoried as current own
    # records. Their hashes are never inserted as old execution-code evidence.
    metadata_paths=['provenance/COMPLIANCE_AUDIT.md',
        'provenance/structure-sources/STRUCTURE_SOURCE_CREDITS.md',
        'provenance/structure-sources/stage3_original_acquisition_manifest.json',
        'provenance/forward/msg_primary_actual_acquisition.json']
    metadata_members=[]
    for name in metadata_paths:
        row=r3_assets[name]
        artifact=actual(row['source'],row['sha256'],row['size_bytes'])
        metadata_members.append({**artifact,'member_scope':'current project-authored source/metadata document; not original model execution code'})
    for path in [*(operator/name for name in OWN_HELPERS),Path(__file__)]:
        metadata_members.append({**actual(path),'member_scope':'current own source verification/helper code; not historical checkpoint execution code'})
    metadata_inventory={'status':'CURRENT_PROJECT_SOURCE_METADATA_DOCUMENTS_INVENTORIED',
        'members':metadata_members,'historical_pipeline_execution_attested':False,'remote_mapping_executed':False}
    metadata_path=output/'current_project_metadata_and_helper_source_inventory.json'
    write_new(metadata_path,metadata_inventory)
    inventories.append(inventory_descriptor(actual(metadata_path)))
    official=[{'receipt':inputs['forward'],'output_sha_pointer':'/checkpoints/'+component+'/sha256'}
              for component in sorted(forward['checkpoints'])]
    producers=[readonly_bridge_descriptor(coconut_bridge,'/actual_member/sha256',
        '/inputs/acquired_archive_sha256','/inputs/current_verifier_source_sha256'),
        readonly_bridge_descriptor(inputs['train_bridge'],'/actual_member/sha256',
        '/inputs/primary_zip_sha256','/inputs/current_verifier_source_sha256')]
    seed={'format':FORMAT,'status':'PARTIAL_ACTUAL_SOURCE_CONTEXT_SEED_PREPARED_NOT_FORMAL_REVIEW',
        'source_registry':registry,'inventories':inventories,'official_forward_weights':official,
        'historical_own_training':historical,'producers':producers,'packages':[],
        'input_evidence':inputs,'cached_primary_response_receipt':cached_artifact,
        'controller_author_source_root':author['author_source_root'],
        'known_r3_metadata_document_paths':metadata_paths,
        'pending_explicit_origin_r3_paths':[name for name in r3_assets if '/original-native-fingerprints/' in name],
        'requires_actual_runtime_scientific_descriptors_before_full_review':[
            'actual development manifest and complete roster','new five NN training lineage',
            'new merged catalogue and numeric graph/fingerprint/cache derivations',
            'new fivefold embeddings and indices','current spectral library producers',
            'current CV and production tree models','actual package source receipts',
            'completed smoke/native400/scientific proof producers'],
        'meta':{'inherited_source_roots':6,'cached_primary_response_roots':len(root_plans),
            'total_source_roots':len(registry),'inventory_descriptors':len(inventories),
            'inventoried_member_records':sum(len(read(item['artifact'])['members']) for item in inventories),
            'official_forward_weights':len(official),'historical_own_weights':len(historical['wrapper_reports']),
            'actual_readonly_identity_bridges':len(producers),'r3_evidence_files':19,
            'r3_files_with_seed_origin':17,'r3_native_fp_documents_pending_explicit_producer':2,
            'controller_absolute_artifact_paths':True,'remote_mapping_executed':False,
            'actual_dev_bundle_considered':False,'formal_review_or_compliance_receipt_created':False,
            'created_at_utc':datetime.now(timezone.utc).isoformat(), 'assembler_sha256':sha(__file__)}}
    target=output/'stage5_source_context_seed.json';write_new(target,seed)
    return {'status':seed['status'],'seed':actual(target),'counts':seed['meta'],
            'formal_review_or_compliance_receipt_created':False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--operator-root',type=Path,default=Path('/workspace/private-autodl/stage5-operator'))
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    try:result=prepare(args)
    except (ValueError,KeyError,OSError) as exc:
        print(json.dumps({'status':'BLOCKED_PARTIAL_SOURCE_CONTEXT_SEED','reason':str(exc),
                          'formal_review_or_compliance_receipt_created':False},sort_keys=True));return 78
    print(json.dumps(result,sort_keys=True));return 0


if __name__=='__main__':raise SystemExit(main())
