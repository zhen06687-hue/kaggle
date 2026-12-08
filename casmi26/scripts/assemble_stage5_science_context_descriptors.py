#!/usr/bin/env python3
"""Assemble bounded ACTUAL metadata descriptors; never issue release approval.

This reads returned JSON metadata, existing public-source evidence and original
own-training records. Missing new scientific receipts stay blocked. It never
reads query/GT rows, model binaries, the network, or an AutoDL process.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text())


def require(condition,message):
    if not condition:raise ValueError(message)


def artifact(path):
    p=Path(path);require(p.is_file() and not p.is_symlink(),'Required actual metadata is absent')
    return {'path':str(p.resolve()),'sha256':sha(p),'size_bytes':p.stat().st_size}


def write(path,doc):
    with Path(path).open('x') as stream:
        os.fchmod(stream.fileno(),0o600);json.dump(doc,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n')


def assemble(args):
    p=Path(args.operator).resolve();project=Path(args.project).resolve();out=Path(args.output).resolve()
    source_seed=read(p/'stage5-source-context-seed-control-r1/stage5_source_context_seed.json')
    nn=read(p/'stage5-nn-producer-descriptors-control-r1/stage5_nn_producer_descriptors.json')
    out.mkdir(parents=True,exist_ok=False)
    context={k:source_seed[k] for k in ('source_registry','inventories','packages','official_forward_weights','historical_own_training','producers')}
    context['inventories']=[*context['inventories'],*nn['inventories']]
    context['producers']=[*context['producers'],*nn['producers']]
    def inv(path,pattern='/*/sha256',**extra):
        context['inventories'].append({'artifact':artifact(path),'author':'project_authored',
            'member_sha_pattern':pattern,'path_from_mapping_key':True,**extra})
    inv(p/'stage5-source-r2.inventory.json');inv(p/'stage5-source-r6.inventory.json')
    def producer(path,outputs,inputs,*,kind='self_produced',links=None,self_bytes=False,**extra):
        d={'receipt':artifact(path),'kind':kind,'output_sha_patterns':outputs,'inputs':inputs,**extra}
        d.setdefault('priority',25 if kind=='producer_metadata' else 40)
        if links:d['receipt_links']=links
        if self_bytes:d['output_is_receipt_bytes']=True
        context['producers'].append(d)
    def parent(pattern,category,secondary=None,optional=False):
        d={'sha_pattern':pattern,'category':category}
        if secondary:d['input_receipt_sha256']=secondary['sha256']
        if optional:d['optional']=True
        return d
    cf=p/'original-cf-source-reconciliation-control-r1'
    for fold in range(5):
        receipt=cf/f'fold_{fold}_cf_original_source_reconciliation.json';doc=read(receipt)
        require(doc['original_exit_code']==0 and doc['formal_schedule_verified_separately_from_supervisor_exit'] is True,
            'Original CF process/source/formal-report reconciliation is incomplete')
        inv(receipt,'/original_guarded_source_pins/*',mapping_values_are_digests=True)
        producer(receipt,['/checkpoint_sha256'],[parent('/raw_train_sha256','data'),parent('/parent_checkpoint_sha256','model'),
            parent('/original_guarded_source_pins/*','code')],source_evidence_scope=doc['source_binding_scope'])
    old=p.parent/'returned-stage4-v10/private_copies/stage4/release/bundle-v9'
    old_cat=old/'catalog/manifest.json';old_index=old/'stage2_index/manifest.json'
    old_doc=read(old_cat);old_release=old/'stage4_bundle_manifest.json'
    # Original release inventory is code provenance, not a blanket data origin.
    context['inventories'].append({'artifact':artifact(old_release),'author':'project_authored',
        'member_sha_pattern':'/files/*/sha256','path_field':'path',
        'member_path_regex':r'(?:src|scripts)/.*\.py|(?:LICENSE|NOTICE\.md)'})
    reproduction=[sha(project/'scripts/prepare_stage3_catalog.py'),sha(project/'src/retrieval/candidate_db.py')]
    producer(old_cat,['/files/*/sha256'],[parent('/sources/*/sha256','data')],kind='legacy_catalogue_derivation',
        self_bytes=True,preserved_reproduction_code_sha256=reproduction)
    index_art=artifact(old_index)
    producer(old_cat,['/sources/5/sha256'],[parent('/inputs/raw_train/sha256','data',index_art)],
        kind='legacy_catalogue_derivation',legacy_scope='official_clean_structure_projection',
        links=[{'artifact':index_art,'digest_kind':'shared_recorded_sha256',
            'primary_pointer':'/sources/5/snapshot_metadata/clean_meta_sha256','link_pointer':'/inputs/clean_meta/sha256'}],
        preserved_reproduction_code_sha256=reproduction)
    # Current catalogue merging actually consumes this previously verified
    # physical-property wrapper. Preserve its original summary/producer chain;
    # do not rerun the multi-million-row audit or invent execution fields.
    overlay_root=old/'catalog_properties_overlay';overlay=overlay_root/'canonical_catalogue_properties_overlay_v1.json'
    overlay_summary=p.parent/'catalog_mass_audit_v1_return/summary_private.json'
    overlay_proof=overlay_root/'producer_proof.json';overlay_runtime=overlay_root/'runtime_properties_overlay.json'
    summary=read(overlay_summary);require(sha(overlay_summary)==read(overlay)['audit_summary_sha256'],
        'Original property overlay summary differs')
    producer_code=p.parent/'canonical_native_model_proof_v2_private.py'
    audit_code=p.parent/'frozen-stage4-source12/casmi26/scripts/audit_catalogue_properties.py'
    require(sha(producer_code)==read(overlay_proof)['producer_source_sha256'],
        'Preserved original native-proof producer source bytes differ')
    inventory_path=out/'original_property_producers_inventory.json'
    write(inventory_path,{'status':'ORIGINAL_RECORDED_PROPERTY_PRODUCER_SOURCES_VERIFIED',
        'members':[{'path':producer_code.name,'sha256':sha(producer_code)},
                   {'path':'scripts/audit_catalogue_properties.py','sha256':sha(audit_code)}]})
    context['inventories'].append({'artifact':artifact(inventory_path),'author':'project_authored',
        'member_sha_pattern':'/members/*/sha256','path_field':'path'})
    summary_art=artifact(overlay_summary)
    context['historical_catalogue_properties']=[{'receipt':artifact(overlay),'audit_summary':summary_art,
        'preserved_reproduction_code_sha256':[sha(audit_code)],
        'source_evidence_scope':'exact original own physical-property overlay and original audit summary; preserved reproduction code, original execution-code field absent'}]
    proof_art=artifact(overlay_proof)
    producer(overlay_proof,[],[parent('/base_catalog_manifest_sha256','data'),
        parent('/property_audit_overlay_sha256','data'),parent('/producer_source_sha256','code')],kind='producer_metadata',self_bytes=True)
    producer(overlay_runtime,[],[parent('/properties/sha256','data'),parent('/producer_source_sha256','code',proof_art)],
        kind='producer_metadata',self_bytes=True,links=[{'artifact':proof_art,'link_pointer':'/producer_proof/sha256','digest_kind':'raw_sha256'}])
    original=p/'legacy_native_fp_remote_audit_r1';binding=original/'ensemble_binding.json';final=original/'fold_embeddings_manifest.json'
    binding_art=artifact(binding)
    original_inputs=[parent('/candidate_db_cv_manifest_sha256','data'),parent('/implementation_sha256','code'),
        parent('/folds/*/checkpoint_sha256','model')]
    producer(binding,[],original_inputs,kind='producer_metadata',self_bytes=True)
    links=[{'artifact':binding_art,'link_pointer':'/binding_sha256','digest_kind':'canonical_json_sha256'}]
    inputs=[parent('/candidate_db_cv_manifest_sha256','data'),parent('/implementation_sha256','code',binding_art)]
    producer(final,['/mechanical_fingerprints/sha256'],inputs,links=links)
    producer(final,[],inputs,kind='producer_metadata',self_bytes=True,links=links)
    # Same original shipped source snapshot + official raw dataset prove the
    # old reference index's origin; no newly observed code is inserted in it.
    stage2_bundle=project/'reports/stage2-20261204-full/production_bundle_manifest.json';s2=read(stage2_bundle)
    # The remote inherited manifest records different input paths from the
    # original control release, so its JSON bytes differ. All eight data arrays
    # must independently match original release hashes; do not pretend the two
    # manifest representations have the same SHA.
    index_rows=read(old_index)['files']
    original_hashes={row['sha256'] for row in s2['files']}
    require(len(index_rows)==8 and all(row['sha256'] in original_hashes for row in index_rows),
        'Inherited reference arrays differ from the original Stage2 release')
    context['inventories'].append({'artifact':artifact(stage2_bundle),'author':'project_authored',
        'member_sha_pattern':'/files/*/sha256','path_field':'path','member_path_regex':r'(?:src|scripts)/.*\.py'})
    code=[i for i,r in enumerate(s2['files']) if r['path']=='src/retrieval/index.py']
    require(len(code)==1,'Original Stage2 source snapshot lacks the index implementation')
    reference_reconciliation=out/'original_reference_index_array_identity_reconciliation.json'
    write(reference_reconciliation,{'status':'ORIGINAL_REFERENCE_RELEASE_ARRAY_IDENTITIES_RECONCILED',
        'reconciliation_created_now_not_original_execution_receipt':True,
        'raw_train_sha256':read(old_index)['inputs']['raw_train']['sha256'],
        'current_manifest_sha256':sha(old_index),'original_release':artifact(stage2_bundle),
        'inherited_manifest':artifact(old_index),'source_pins':{row['path']:row['sha256'] for row in s2['files']
            if row['path'].startswith(('src/','scripts/')) and row['path'].endswith('.py')},
        'outputs':{row.get('name',row.get('path')):row['sha256'] for row in index_rows},
        'data_array_hashes_matching_original_release':len(index_rows),'manifest_bytes_identical':False,
        'array_payload_rehashed_by_this_helper':False,
        'source_evidence_scope':'same data-array SHA in original release and inherited manifest; original shipped code snapshot, not a new per-execution field'})
    inv(reference_reconciliation,'/source_pins/*',mapping_values_are_digests=True)
    s2_inputs=[parent('/raw_train_sha256','data'),parent('/source_pins/*','code')]
    producer(reference_reconciliation,['/outputs/*','/current_manifest_sha256'],s2_inputs,
        source_evidence_scope='current original-array/release-code evidence join; current helper did not generate the historical arrays')
    r1=p/'actual_scientific_json_return_r1/stage5';r2=p/'actual_scientific_json_return_r2/stage5'
    r4=p/'actual_scientific_json_return_r4/stage5';r5=p/'actual_scientific_json_return_r5/stage5';r8=p/'actual_scientific_json_return_r8/stage5'
    new_cat=r1/'candidate_db/manifest.json';merge=r2/'candidate_db/merge_binding.json';merge_art=artifact(merge)
    merge_inputs=[parent('/base_manifest_sha256','data'),parent('/pubchem_structures_sha256','data'),
        parent('/pmid_prior_sha256','data'),parent('/base_properties_overlay_sha256','data'),parent('/builder_sha256','code')]
    producer(merge,[],merge_inputs,kind='producer_metadata',self_bytes=True)
    new_inputs=[{**item,'input_receipt_sha256':merge_art['sha256']} for item in merge_inputs]
    new_links=[{'artifact':merge_art,'link_pointer':'/files/merge_binding.json/sha256','digest_kind':'raw_sha256'}]
    producer(new_cat,['/files/*/sha256'],new_inputs,links=new_links)
    producer(new_cat,[],new_inputs,kind='producer_metadata',self_bytes=True,links=new_links)
    mech=r8/'mechanical_fingerprints/mechanical_fingerprints_manifest.json'
    mech_inputs=[parent('/input_binding/candidate_db_cv_manifest_sha256','data'),parent('/input_binding/old_catalogue_manifest_sha256','data'),
        parent('/input_binding/old_mechanical_fingerprint_sha256','data'),parent('/input_binding/producer_sha256','code')]
    producer(mech,['/mechanical_fingerprints/sha256'],mech_inputs)
    producer(mech,[],mech_inputs,kind='producer_metadata',self_bytes=True)
    numeric=r4/'numeric_graph_cache/numeric_graph_cache_manifest.json'
    numeric_inputs=[parent('/source_binding/candidate_db_manifest_sha256','data'),parent('/source_binding/mechanical_manifest_sha256','data'),
        parent('/source_binding/source/numeric_cache_implementation_sha256','code')]
    producer(numeric,[],numeric_inputs,kind='producer_metadata',self_bytes=True)
    em=r4/'fold_embeddings/fold_embeddings_manifest.json';ep=r5/'fold_embeddings/producer_manifest.json';ep_art=artifact(ep)
    embedding_inputs=[parent('/candidate_db_cv_manifest_sha256','data'),parent('/mechanical_fingerprints_sha256','data'),
        parent('/numeric_graph_cache_manifest_sha256','data',optional=True),parent('/implementation_sha256','code'),
        parent('/mechanical_producer_sha256','code'),parent('/folds/*/checkpoint_sha256','model')]
    producer(ep,[],embedding_inputs,kind='producer_metadata',self_bytes=True)
    em_inputs=[{**item,'input_receipt_sha256':ep_art['sha256']} for item in embedding_inputs]
    em_links=[{'artifact':ep_art,'link_pointer':'/binding_sha256','digest_kind':'canonical_json_sha256'}]
    producer(em,['/folds/*/sha256'],em_inputs,links=em_links)
    producer(em,[],em_inputs,kind='producer_metadata',self_bytes=True,links=em_links)
    # New native bytes are the actual recorded same-byte hardlink, not newly
    # generated vectors; prefer the actual native producer above for their SHA.
    # External materialization steps all bind one actual original input/code
    # manifest. The acquisition metadata roots are added by a separate explicit
    # current-source review, never guessed from output filenames.
    integration=r2/'external/integration-r2';ib=integration/'input_binding.json';ib_art=artifact(ib)
    ib_inputs=[parent('/downloads/*/file/sha256','data'),parent('/selection/sha256','data'),parent('/cids/sha256','data'),
        parent('/properties_progress/sha256','data'),parent('/source_files/*','code')]
    producer(ib,[],ib_inputs,kind='producer_metadata',self_bytes=True)
    step_links=[{'artifact':ib_art,'link_pointer':'/input_binding_sha256','digest_kind':'raw_sha256'}]
    step_inputs=[parent('/input_binding_sha256','data'),parent('/source_files/*','code',ib_art)]
    for name in ('pubchem-chemistry','pubchem-priors','massbank-records','massbank-chemistry','massbank-index'):
        step=integration/f'steps/{name}/success.json';d=read(step)
        require(d.get('status')=='ACTUAL_SUCCESS' and d.get('actual_exit_code')==0,'Actual external step has not succeeded')
        producer(step,['/artifacts/*/sha256'],step_inputs,links=step_links,
            priority={'pubchem-chemistry':35,'pubchem-priors':36,'massbank-records':35,'massbank-chemistry':36,'massbank-index':45}[name])
        producer(step,[],step_inputs,kind='producer_metadata',self_bytes=True,links=step_links)
    context.update(format='stage5-actual-science-context-fragment-v1',
        status='ACTUAL_METADATA_DESCRIPTOR_FRAGMENT_PREPARED_NOT_FORMAL_REVIEW',
        meta={'actual_dev_bundle_reviewed':False,'formal_compliance_created':False,'remote_mapping_executed':False,
            'query_or_GT_rows_or_model_binary_read':False,'producer_descriptors':len(context['producers']),
            'unresolved_sources_must_block':True,'assembler_sha256':sha(__file__)},
        pending_explicit_current_source_roots=['PubChem acquired property-batch manifest and exact qualified selection/CID list',
            'actual PMID source receipt and filtered MassBank source receipt',
            'materialized historical mass/property overlay',
            'actual current membership ancestry output receipts',
            'actual completed CV/production ranker outputs and dev-generated config/proof provenance'])
    target=out/'stage5_science_context_fragment.json';write(target,context)
    return {'status':context['status'],'fragment':artifact(target),'producer_descriptors':len(context['producers']),
            'formal_compliance_created':False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--operator',type=Path,default=Path(__file__).parent);p.add_argument('--project',type=Path,default=Path('/workspace/kaggle/casmi26'))
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    try:r=assemble(a);print(json.dumps(r,sort_keys=True));return 0
    except (ValueError,KeyError,OSError) as e:
        print(json.dumps({'status':'BLOCKED_ACTUAL_SCIENCE_DESCRIPTOR_PREPARATION','reason':str(e),'formal_compliance_created':False}));return 78


if __name__=='__main__':raise SystemExit(main())
