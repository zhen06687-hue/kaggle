#!/usr/bin/env python3
"""Prepare current ancillary origin descriptors using existing JSON proofs only.

No NumPy array, pool, query row, checkpoint or raw spectrum is read. This joins
the real completed R7 ancestry proof and preserves original historical gaps.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path

RAW='9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
META='d8f6fc105a7159f4bd956e9852d2ad4d6d8cd495dfa13543e5d785d37fd46c40'
PINS={
 'handoff':('actual_scientific_json_return_r4/stage5/runtime/membership-jobs/stage5-r7-membership-v1/membership_ancestry_actual_handoff.json','041ad60a5bb92a5be67656ff0a06b85339a8f6a961d2c5223109aed642bd66fa'),
 'ancestry':('actual_scientific_json_return_r5/stage5/provenance/membership-ancestry/manifest.json','e707ca58222936b1498c7e7ecb5dcd3de693551546bcc485b46f8656d8b0830c'),
 'nn_fragment':('stage5-nn-producer-descriptors-control-r1/stage5_nn_producer_descriptors.json','36fd1d297c3435b12f53bfc902a4af58c0b537a9f16479aed23c8d701ad5fccf')}
OLD_PINS={
 'release':('stage4_bundle_manifest.json','79fb63cd0cfd99add99af9e4623b9a60b4f5471ef7506b6b4032fa25f68c87ab'),
 'membership':('public_train_membership/manifest.json','0c6ed72e5eee2977a34e597ec6ea3d66e9e8017dccccad0d86e279b4d3758ded'),
 'ppm':('ppm_model.json','7f748d857976a416caccc92929a0448b40b49f75eea3730b6c6768bffc71ac52'),
 'reference_index':('stage2_index/manifest.json','e1d201f3952eafe29ed9f61e19d8eb90ad4dfb2149669e320373a01d61bef49c')}
PPM_CODE={
 'fit_script_sha256':'scripts/fit_stage4_ppm.py',
 'calibrator_source_sha256':'src/reranker/metfrag_shield.py',
 'official_identity_source_sha256':'src/chemistry/official_identity.py',
 'cache_implementation_sha256':'src/data/stage3_identity_cache.py'}


def require(condition,message):
 if not condition:raise ValueError(message)


def sha(path):
 with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def actual(path,expected=None):
 p=Path(path);require(p.is_file() and not p.is_symlink(),'Actual regular ancillary JSON/source is absent')
 require(p.suffix in {'.json','.py'},'Only bounded JSON/source inputs are allowed; no arrays, pools or model binaries')
 a=p.stat();digest=sha(p);require(expected is None or digest==expected,'Actual ancillary JSON/source SHA differs')
 b=p.stat();require((a.st_dev,a.st_ino,a.st_size,a.st_mtime_ns)==(b.st_dev,b.st_ino,b.st_size,b.st_mtime_ns),'Ancillary evidence changed while hashing')
 return {'path':str(p.resolve()),'sha256':digest,'size_bytes':a.st_size}


def read(spec):return json.loads(Path(spec['path']).read_text())
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def write(path,value):
 with Path(path).open('x') as stream:
  os.fchmod(stream.fileno(),0o600);json.dump(value,stream,indent=2,sort_keys=True,allow_nan=False)
  stream.write('\n');stream.flush();os.fsync(stream.fileno())


def validate_old_membership(old,release,artifact,index,nn):
 desc=release['layout']['public_train_membership'];rows={r['path']:r for r in release['files']}
 reference_files=index['files'] if isinstance(index['files'],dict) else {r.get('name',r.get('path')):r for r in index['files']}
 require(old.get('format')=='casmi26-stage4-public-training-membership-v2'
   and old.get('metadata_sha256')==META and old.get('query_labels_used') is False
   and old.get('learned_features') is False,'Original public membership scope differs')
 require(desc['manifest_sha256']==artifact['sha256']==rows['public_train_membership/manifest.json']['sha256']
   and desc['keys_sha256']==old['keys_sha256']==rows['public_train_membership/keys.npy']['sha256']
   and old['keys_size_bytes']==rows['public_train_membership/keys.npy']['size_bytes'],
   'Old release does not bind exact membership metadata/key bytes')
 require(index['inputs']['raw_train']['sha256']==RAW and index['inputs']['clean_meta']['sha256']==META
   and old['reference_index_manifest_sha256']==OLD_PINS['reference_index'][1]
   and old['reference_metadata_sha256']==reference_files['metadata.parquet']['sha256'],
   'Known raw/clean/reference input origin differs')
 require(len(old['nn_training_sources'])==5 and {r['fold'] for r in old['nn_training_sources']}==set(range(5)),
   'Original public membership needs exact five NN source records')
 sources=[]
 for row in sorted(old['nn_training_sources'],key=lambda r:r['fold']):
  expected=next(r for r in nn['actual_nn_reports'] if r['stage']==4 and r['fold']==row['fold'])
  require(row['checkpoint_sha256']==expected['checkpoint_sha256']
    and row['training_report_sha256']==expected['original_report_sha256']
    and row.get('actual_pool_digest_recomputed') is True,'Old membership source differs from actual same-fold NN report')
  sources.append({k:row[k] for k in ('fold','checkpoint_sha256','training_report_sha256','training_audit_sha256','train_indices_sha256')})
 current={'metadata_sha256':old['metadata_sha256'],'identity_cache_manifest_sha256':old['identity_cache_manifest_sha256'],
   'nn_sources':sources,'reference_index_manifest_sha256':old['reference_index_manifest_sha256'],
   'reference_metadata_sha256':old['reference_metadata_sha256']}
 require(digest(current)==old['source_inputs_sha256'],'Original membership canonical input digest differs')
 return current


def validate_ancestry(a,h,artifact,old,nn):
 require(h.get('status')=='STAGE5_HISTORICAL_MEMBERSHIP_ANCESTRY_ACTUAL_COMPLETE'
   and h.get('actual_producer_exit_code')==0 and h.get('actual_parent_child_pools_materialized_and_sha_verified') is True
   and h['manifest']['sha256']==artifact['sha256'],'Completed real R7 ancestry handoff is required')
 require(a.get('format')=='casmi26-stage5-historical-membership-ancestry-v1'
   and a.get('query_labels_or_ground_truth_read') is False and a.get('old_membership_files_modified') is False
   and a.get('old_nn_source_rows_relabelled') is False and a.get('metadata_sha256')==META,
   'Actual R7 ancestry scope differs')
 require(a['old_membership_manifest_sha256']==OLD_PINS['membership'][1] and a['old_membership_keys_sha256']==old['keys_sha256']
   and a['identity_cache_manifest_sha256']==old['identity_cache_manifest_sha256']
   and a['identity_records_sha256']==old['identity_records_sha256']
   and a['baseline_reference_manifest_sha256']==old['reference_index_manifest_sha256']
   and a['baseline_reference_metadata_sha256']==old['reference_metadata_sha256'],'Ancestry old/reference input reconciliation differs')
 root=Path(h['output_root']);materialized={Path(r['path']).relative_to(root).as_posix():r for r in h['materialized_assets']}
 require(set(materialized)==set(a['files']) and len(a['files'])==31,'Actual R7 materialized file roster differs')
 require(all(materialized[n]['sha256']==r['sha256'] and materialized[n]['size_bytes']==r['size_bytes'] for n,r in a['files'].items()),
   'Actual R7 producer file SHA/size claims differ between its independent handoff and manifest')
 require(h['reference_keys']['sha256']==a['files'][a['reference_official_keys']]['sha256'], 'Actual reference-key output differs')
 for row in a['folds']:
  require(row.get('parent_checkpoint_actual_sha_verified_by_producer') is True,'R7 parent checkpoint verification is incomplete')
  for key,stage in [('parent',4),('child',5)]:
   expected=next(r for r in nn['actual_nn_reports'] if r['stage']==stage and r['fold']==row['fold'])
   require(row[key+'_checkpoint_sha256']==expected['checkpoint_sha256']
     and a['files'][row[key+'_report']]['sha256']==expected['original_report_sha256'],
     'R7 same-fold parent/child original NN report binding differs')


def validate_ppm(ppm,release,artifact):
 rows={r['path']:r for r in release['files']};desc=release['layout']['ppm_model']
 audit=ppm['diagnostics']['fit_audit'];bindings=audit['source_bindings']
 require(rows[desc['path']]['sha256']==artifact['sha256'] and desc['training_manifest_sha256']==ppm['training_manifest_sha256']
   and desc['purpose']==ppm['purpose']=='production_all_clean' and ppm['excluded_folds']==[]
   and ppm['molecules']==desc['molecules']==250,'Exact old all-clean production PPM descriptor/file binding differs')
 require(bindings['raw_train_sha256']==RAW and bindings['metadata_sha256']==META
   and audit.get('production_auxiliary_only_not_cv_model') is True
   and audit.get('held_out_or_test_truth_used_to_fit') is False and audit.get('ground_truth_tables_read') is False,
   'Original PPM production-only source scope differs')
 return bindings


def prepare(args):
 op=Path(args.operator_root);old_root=Path(args.old_bundle)
 artifacts={name:actual(op/rel,pin) for name,(rel,pin) in PINS.items()}
 artifacts.update({name:actual(old_root/rel,pin) for name,(rel,pin) in OLD_PINS.items()})
 h,a,nn,release,old,ppm,index=(read(artifacts[n]) for n in ('handoff','ancestry','nn_fragment','release','membership','ppm','reference_index'))
 reconstructed=validate_old_membership(old,release,artifacts['membership'],index,nn)
 validate_ancestry(a,h,artifacts['ancestry'],old,nn);ppm_bindings=validate_ppm(ppm,release,artifacts['ppm'])
 code=[]
 for field,name in PPM_CODE.items():
  artifact=actual(Path(args.project_root)/name,ppm_bindings[field]);code.append({**artifact,'path':name,'binding_kind':'preexisting_original_ppm_fit_source_binding'})
 ancestry_code=actual(Path(args.project_root)/'src/inference/stage5_membership_ancestry.py',a['producer_source_sha256'])
 require(h['source_proof']['critical_source_sha256']['src/inference/stage5_membership_ancestry.py']==ancestry_code['sha256'],
   'Original R7 producer code proof differs')
 code.append({**ancestry_code,'path':'src/inference/stage5_membership_ancestry.py','binding_kind':'original_completed_r7_producer_source_binding'})
 verifier=actual(__file__);code.append({**verifier,'binding_kind':'current_json_metadata_reconciliation_only_not_original_execution'})
 out=Path(args.output);out.mkdir(parents=True,exist_ok=False,mode=0o700)
 reconciliation={'status':'CURRENT_READ_ONLY_ANCILLARY_JSON_PROOFS_RECONCILED',
   'verified_original_artifacts':artifacts,'old_public_membership_canonical_input':reconstructed,
   'old_public_membership_source_inputs_sha256_verified':old['source_inputs_sha256'],
   'old_public_membership_original_execution_code_sha_recorded':False,
   'current_metadata_verifier_source_sha256':verifier['sha256'],
   'r7_producer_actual_exit_code_recorded':h['actual_producer_exit_code'],
   'old_union_recomputation_performed_by_this_helper':False,
   'old_union_equivalence_scope':'only the actual completed R7 producer checks, not a fresh local array recomputation',
   'npy_pool_query_gt_or_model_bytes_read':False,'remote_mapping_executed':False,
   'original_execution_receipts_or_fields_rewritten':False}
 rec_path=out/'current_ancillary_json_reconciliation.json';write(rec_path,reconciliation);rec=actual(rec_path)
 inventory={'status':'CURRENT_PRESERVED_ANCILLARY_SOURCE_BINDINGS_INVENTORIED','members':code,
   'current_verifier_is_not_old_membership_execution_code':True,'remote_mapping_executed':False}
 inv_path=out/'ancillary_source_inventory.json';write(inv_path,inventory);inv=actual(inv_path)
 common_data=[{'sha_pattern':ptr,'category':'data'} for ptr in ('/metadata_sha256','/identity_cache_manifest_sha256',
   '/identity_records_sha256','/baseline_reference_manifest_sha256','/baseline_reference_metadata_sha256',
   '/old_membership_manifest_sha256','/np_selector_catalog_manifest_sha256')]
 r7_code={'sha_pattern':'/producer_source_sha256','category':'code'}
 r7_models=[{'sha_pattern':'/folds/*/'+kind+'_checkpoint_sha256','category':'model'} for kind in ('parent','child')]
 r7_producer={'kind':'self_produced','receipt':artifacts['ancestry'],'output_sha_patterns':['/files/*/sha256'],
   'inputs':[*common_data,{'sha_pattern':'/old_membership_keys_sha256','category':'data'},*r7_models,r7_code]}
 old_union={'kind':'self_produced','receipt':artifacts['ancestry'],'output_sha_patterns':['/old_membership_keys_sha256'],
   'inputs':[*common_data,{'sha_pattern':'/folds/*/parent_checkpoint_sha256','category':'model'},r7_code],
   'scope':'current actual R7 union-equivalence verification; no fresh local recomputation or relabelling'}
 link={'artifact':rec,'digest_kind':'raw_sha256','direction':'secondary_binds_primary',
   'link_pointer':'/verified_original_artifacts/membership/sha256'}
 old_meta={'kind':'producer_metadata','receipt':artifacts['membership'],'output_is_receipt_bytes':True,
   'receipt_links':[link], 'inputs':[
     *[{'sha_pattern':ptr,'category':'data'} for ptr in ('/metadata_sha256','/identity_cache_manifest_sha256','/identity_records_sha256',
       '/reference_index_manifest_sha256','/reference_metadata_sha256')],
     {'sha_pattern':'/nn_training_sources/*/checkpoint_sha256','category':'model'},
     {'sha_pattern':'/current_metadata_verifier_source_sha256','category':'code','input_receipt_sha256':rec['sha256']}],
   'scope':'current read-only original JSON checksum/source-input reconciliation; original execution code digest absent'}
 r7_meta={'kind':'producer_metadata','receipt':artifacts['ancestry'],'output_is_receipt_bytes':True,'inputs':r7_producer['inputs']}
 ppm_desc={'kind':'producer_metadata','receipt':artifacts['ppm'],'output_is_receipt_bytes':True,'inputs':[
   *[{'sha_pattern':'/diagnostics/fit_audit/source_bindings/'+field,'category':'data'} for field in
     ('raw_train_sha256','metadata_sha256','identity_cache_manifest_sha256','identities_sha256')],
   *[{'sha_pattern':'/diagnostics/fit_audit/source_bindings/'+field,'category':'code'} for field in PPM_CODE]]}
 fragment={'format':'stage5-membership-ppm-origin-descriptors-fragment-v1',
   'status':'ACTUAL_ANCILLARY_METADATA_RECONCILIATION_DESCRIPTORS_PREPARED',
   'inventories':[{'artifact':inv,'author':'project_authored','member_sha_pattern':'/members/*/sha256','path_field':'path'}],
   'producers':[old_meta,old_union,r7_producer,r7_meta,ppm_desc],
   'input_evidence':artifacts,'current_json_reconciliation':rec,
   'required_upstream_data_shas_not_recreated_here':sorted({META,old['identity_cache_manifest_sha256'],
       old['identity_records_sha256'],old['reference_metadata_sha256'],old['reference_index_manifest_sha256'],a['np_selector_catalog_manifest_sha256']}),
   'output_digest_scope':{'old_membership_manifest':artifacts['membership']['sha256'],'old_union_keys':old['keys_sha256'],
       'r7_ancestry_manifest':artifacts['ancestry']['sha256'],'r7_output_records':len(a['files']),
       'reference_official_keys':a['files'][a['reference_official_keys']]['sha256'],'production_ppm':artifacts['ppm']['sha256']},
   'meta':{'producers':5,'inventories':1,'source_members':len(code),'actual_ancestor_files_recorded':31,
       'npy_pool_query_gt_or_model_bytes_read':False,'old_union_recomputed_locally':False,
       'old_membership_original_execution_code_sha_recorded':False,
       'original_ppm_code_fields_preexisting':True,'remote_mapping_executed':False,
       'actual_dev_bundle_considered':False,'formal_review_or_compliance_receipt_created':False,
       'helper_sha256':sha(__file__),'created_at_utc':datetime.now(timezone.utc).isoformat()}}
 target=out/'stage5_membership_ppm_descriptors.json';write(target,fragment)
 return {'status':fragment['status'],'fragment':actual(target),'counts':fragment['meta']}


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--operator-root',type=Path,default=Path('/workspace/private-autodl/stage5-operator'))
 p.add_argument('--old-bundle',type=Path,default=Path('/workspace/private-autodl/returned-stage4-v10/private_copies/stage4/release/bundle-v9'))
 p.add_argument('--project-root',type=Path,default=Path('/workspace/kaggle/casmi26'))
 p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 try:r=prepare(a)
 except (ValueError,KeyError,TypeError,OSError) as exc:
  print(json.dumps({'status':'BLOCKED_ANCILLARY_MEMBERSHIP_PPM_DESCRIPTORS','reason':str(exc)},sort_keys=True));return 78
 print(json.dumps(r,sort_keys=True));return 0


if __name__=='__main__':raise SystemExit(main())
