#!/usr/bin/env python3
"""Register three exact existing metadata assets in a NEW source context.

No science, asset mutation, API, job control, Git or power operation. Root runs
this against actual pinned files. It adds two foreign author members, one real
historical producer source, and one receipt-metadata producer. Independent
finalizer/gate approval is still required; all original context is preserved.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys

PINS={
 'context':'85105d664f5cbef7745bad0ece4107ebc1f081f4e4aff02fbcf5c83798ac3bcd',
 'dev_manifest':'e7cd77c570b379fd0ae00ec03049d9069a243daacf75a6fd886575b36663d59e',
 'blocked':'7dd98be0412e9dcbef26464be1aa797951a736e5a956ddf2f316b5395d4a84df',
 'author_inventory':'e43049bb43879d518b97b66e807d8e57e024d96ce33d7219e9c5299521eff6d5',
 'author_archive':'d67752e5b8b6314d665921afa03e3e22023161cb2fb7e1accc9e2fc442d4ebf5',
 'author_license':'611892e1b74471385c70d627fbc8466ba143ff6e92a17e32e9d937da67c62d0c',
 'producer_code':'d0067d815153da8fc02fce14c76f8a8047fe4fd1d770939d79be12a6dd2838ee',
 'reference_receipt':'be737bf52607b649df69108427fbc66b3d54f01e3af0f7115f221794269cb11a',
 'reference_array':'641f7768ce491b914e2c7fcd6906f2e918e4319bd6e0a9212e334095bd5bebf5',
 'review_builder':'a3a95a9c5f142d7b511a6a67c64defc16b36f47adb9ca8703bf30a82716a52ff',
 'gate':'573d4fa45d56dbe42ee10d239ce2cb211723b77bfa398af64c278d6a63c7df10',
 'stage1_receipt':'5f5e6a0997ec2c165d653fb883a4b3eecfd330fe1e5548f6beed678535dea16f',
}
AUTHOR_COMMIT='e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6'
ASSETS={
 'external/ms-pred/pyproject.toml':{'role':'source','size_bytes':3716,'sha256':'237027bbbc2fac33466bfedb7df9802938ba07bec763c93d728f2c6eaa332434'},
 'external/ms-pred/requirements.txt':{'role':'source','size_bytes':111,'sha256':'a7db26b687eb5ec3d0ada000b5f73feccac5c021d02783424b49981fd3946cc6'},
 'provenance/reference_official_keys.actual_receipt.json':{'role':'proof','size_bytes':2544,'sha256':PINS['reference_receipt']},
}
REFERENCE_INPUTS={
 'sha256':('data',PINS['reference_array']),
 'base_index_manifest_sha256':('data','e1d201f3952eafe29ed9f61e19d8eb90ad4dfb2149669e320373a01d61bef49c'),
 'base_index_metadata_sha256':('data','7211507182e842ff8bb80c29fc08eab90b3b5e6cb4e47b615a573de6bf5d3b15'),
 'base_raw_row_to_index_sha256':('data','527928ea097115fc1bc8c934036c1f1e03360da896b71bd01097ca98c7efc3a4'),
 'processed_metadata_sha256':('data','d8f6fc105a7159f4bd956e9852d2ad4d6d8cd495dfa13543e5d785d37fd46c40'),
 'identity_cache_manifest_sha256':('data','27915df28469243ee80ecc71eada148d0a5eded448538ffcd13a1ae2cad19aa7'),
 'identity_cache_records_sha256':('data','72321ee140e99336451581720f0b82bef19e6a0df369460c7fe113f5ca298b93'),
 'wrapper_sha256':('code',PINS['producer_code']),
 'collector_source_sha256':('code','a44315dfeedea6639c53db712345438b4656dea36707ad436d1a04dcfa638379'),
 'official_identity_source_sha256':('code','43737fa657222b9bc05ba881ac01780f238a008a94e2c6af6e13cf6c80922c7b'),
}
STAGE1_AUXILIARY={
 'casmi26/configs/stage1.json':'4301301c50d7bf09e89ad08e12ae29b6a1856407f344a137de1f88118cd30f6f',
 'casmi26/requirements_lock.txt':'68a428c13bd4f5af216b49c494fb83e8befc2dd4af26f51f05a3b931320f34d1',
}

def need(value,reason):
 if not value:raise ValueError(reason)

def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(path):return json.loads(Path(path).read_bytes())

def artifact(path,expected,size=None):
 p=Path(path);need(p.is_absolute() and p.is_file() and not p.is_symlink(),'actual_absolute_regular_input_required')
 before=p.stat();h=sha(p);after=p.stat()
 need((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==
      (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns),'input_changed_during_SHA')
 need(h==expected and (size is None or before.st_size==size),'exact_existing_input_SHA_or_size_changed')
 return {'path':str(p),'sha256':h,'size_bytes':before.st_size}

def write_new(path,value):
 p=Path(path);need(not p.exists() and not p.is_symlink(),'preserve_existing_metadata_output_choose_new_scope')
 p.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
 raw=(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
 fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
 with os.fdopen(fd,'wb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
 fd=os.open(p.parent,os.O_DIRECTORY)
 try:os.fsync(fd)
 finally:os.close(fd)
 return artifact(p,hashlib.sha256(raw).hexdigest(),len(raw))

def validate_manifest_and_blocked(manifest,blocked):
 need(manifest.get('release_stage')=='development_rehearsal' and manifest.get('candidate_count')==4236694,
      'exact_current_measured_development_bundle_required')
 rows=manifest.get('files',[]);need(len(rows)==385 and len({x['path'] for x in rows})==385,'original_exact_385_unique_assets_required')
 by_path={x['path']:x for x in rows}
 for path,pin in ASSETS.items():
  need(path in by_path and all(by_path[path].get(k)==v for k,v in pin.items()),'one_of_exact_three_measured_assets_changed')
 need(blocked.get('status')=='BLOCKED_UNKNOWN_ACTUAL_DEV_LINEAGE' and blocked.get('compliance_approved') is False
      and blocked.get('actual_context_success_claimed') is False,'actual_failed_lineage_history_required')
 unknown=blocked.get('unknown',[])
 need(len(unknown)==3 and {x['path'] for x in unknown}==set(ASSETS),'only_actual_three_missing_lineages_may_be_registered')
 for row in unknown:
  need(all(row.get(k)==ASSETS[row['path']][k] for k in ('role','sha256')),'actual_blocked_metadata_identity_changed')
 return by_path

def validate_reference(receipt):
 need(receipt.get('format')=='casmi26-stage5-base-index-row-official-keys-v1'
      and receipt.get('status')=='ACTUAL_BASE_REFERENCE_OFFICIAL_KEYS_EXPORTED','original_actual_reference_export_receipt_required')
 for field,(_,h) in REFERENCE_INPUTS.items():need(receipt.get(field)==h,'original_reference_input_field_changed:'+field)
 need(receipt.get('actual_reference_rows')==2418827 and receipt.get('shape')==[2418827]
      and receipt.get('dtype')=='S14' and receipt.get('bytes')==33863706
      and receipt.get('identity_cache_misses')==0,'original_reference_shape_or_identity_changed')
 for field in ('raw_row_to_index_alignment_verified','row_id_join_one_to_one_verified','source_serialized_smiles_equal_for_every_index_row','does_not_claim_supervised_training_union'):
  need(receipt.get(field) is True,'original_reference_proof_missing:'+field)
 for field in ('fresh_rdkit_canonicalization_loop_executed','gpu_used','ground_truth_or_query_indices_read','original_source_or_cache_modified'):
  need(receipt.get(field) is False,'reference_scope_strengthened_or_changed:'+field)

def foreign_inventory(original_author,author_files):
 need(original_author.get('author_archive_sha256')==PINS['author_archive']
      and original_author.get('author_commit')==AUTHOR_COMMIT,'original_pinned_foreign_author_origin_changed')
 prior={x['path']:x for x in original_author.get('members',[])}
 need(prior.get('LICENSE',{}).get('sha256')==PINS['author_license']
      and 'pyproject.toml' not in prior and 'requirements.txt' not in prior,'original_exact_inventory_omission_changed')
 members=[]
 for name in ('pyproject.toml','requirements.txt'):
  row=ASSETS['external/ms-pred/'+name];desc=author_files[name]
  need(desc['sha256']==row['sha256'] and desc['size_bytes']==row['size_bytes'],'exact_author_root_metadata_bytes_changed')
  members.append({'path':name,'bytes':row['size_bytes'],'sha256':row['sha256']})
 return {'format':'casmi26-pinned-author-root-metadata-inventory-v1','author_archive_sha256':PINS['author_archive'],
  'author_commit':AUTHOR_COMMIT,'author_license_sha256':PINS['author_license'],'members':members,
  'scope':'Two original MIT author archive root metadata members; raw bytes preverified against the acquired exact commit archive; current run verifies selected source bytes, not a new archive download or numerical execution.'}

def reference_producer(receipt):
 return {'kind':'producer_metadata','receipt':receipt,'output_is_receipt_bytes':True,'output_sha_patterns':[],
  'inputs':[{'sha_pattern':'/'+key,'category':category} for key,(category,_) in REFERENCE_INPUTS.items()],
  'source_evidence_scope':'Original actual reference-key export receipt and original executed producer/source with already registered official row-aligned data; current metadata registration only, no array recomputation, no new array producer and no supervised-training union claim.'}

def commitment(value):
 return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def stage1_type_correction(original,context_path):
 candidates=[p for p in original['producers'] if p.get('kind')=='self_produced'
  and p.get('receipt',{}).get('sha256')==PINS['stage1_receipt'] and p.get('output_sha_patterns')==['/output_metadata_sha256']]
 need(len(candidates)==1,'one_exact_existing_Stage1_output_descriptor_required')
 old=copy.deepcopy(candidates[0]);old_inputs=[{'category':'data','sha_pattern':'/official_raw_train_sha256'},
  {'category':'code','sha_pattern':'/original_recorded_stage1_source_sha256/*'}]
 need(old.get('inputs')==old_inputs and old.get('priority',40)==40,'exact_original_Stage1_wildcard_classification_required')
 need(not any(p.get('priority',40)<40 and p.get('output_sha_patterns')==['/output_metadata_sha256']
  and p.get('receipt',{}).get('sha256')==PINS['stage1_receipt'] for p in original['producers']),
  'no_prior_competing_Stage1_typing_override_allowed')
 path=Path(old['receipt']['path']);path=path if path.is_absolute() else Path(context_path).parent/path
 desc=artifact(path,PINS['stage1_receipt'],3307);doc=read(path)
 need(doc.get('output_metadata_sha256')==REFERENCE_INPUTS['processed_metadata_sha256'][1]
  and doc.get('official_raw_train_sha256')=='9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
  and doc.get('original_per_output_code_digest_field_added') is False
  and doc.get('reconciliation_created_now_not_original_execution_receipt') is True,
  'original_Stage1_receipt_scope_or_output_changed')
 sources=doc.get('original_recorded_stage1_source_sha256',{})
 need(isinstance(sources,dict) and len(sources)==17 and all(sources.get(k)==v for k,v in STAGE1_AUXILIARY.items()),
  'all_17_original_Stage1_sources_and_exact_two_auxiliary_SHA_required')
 inputs=[old_inputs[0]];changes=[];code_count=0
 for name,h in sorted(sources.items()):
  pointer='/original_recorded_stage1_source_sha256/'+name.replace('~','~0').replace('/','~1')
  if Path(name).suffix in {'.py','.pyx','.sh'}:category='code';code_count+=1
  else:
   need(name in STAGE1_AUXILIARY and h==STAGE1_AUXILIARY[name],'no_generic_noncode_input_exemption_allowed')
   category='evidence';changes.append({'member_path':name,'sha256':h,'old_category':'code','new_category':'evidence','input_sha_pointer':pointer})
  inputs.append({'sha_pattern':pointer,'category':category})
 need(code_count==15 and len(changes)==2 and len(inputs)==18,'exact_15_code_two_evidence_and_raw_data_parents_required')
 new=copy.deepcopy(old);new.update(inputs=inputs,priority=39,
  source_evidence_scope=old.get('source_evidence_scope','')+'; current precise classification correction only: all 17 original source SHA parents retained, 15 executable sources remain code and the exact configuration/requirements records are evidence; no array regeneration and no historical per-output execution field added.')
 return {'original_spec':old,'original_spec_sha256':commitment(old),'corrected_spec':new,'corrected_spec_sha256':commitment(new),
  'original_receipt':desc,'reclassified_inputs':changes,'all_original_parent_SHA_preserved':True,
  'original_source_parent_count':17,'code_parent_count':15,'evidence_parent_count':2,'raw_data_parent_count':1,
  'selected_priority':39,'original_priority':40,'original_descriptor_preserved_in_context':True,
  'original_per_output_execution_code_digest_added':False}

def extend_context(original,author_desc,code_desc,producer,typed_correction):
 need(isinstance(original.get('inventories'),list) and isinstance(original.get('producers'),list)
      and 'stage5_metadata_lineage_recovery' not in original,'unmodified_base_context_with_preserved_lists_required')
 result=copy.deepcopy(original)
 result['inventories'].extend([
  {'artifact':author_desc,'author':'coleygroup_pinned_author','member_sha_pattern':'/members/*/sha256',
   'path_field':'path','archive_sha_pointer':'/author_archive_sha256','member_path_regex':r'(?:pyproject\.toml|requirements\.txt)'},
  {'artifact':code_desc,'author':'project_authored','member_sha_pattern':'/members/*/sha256','path_field':'path'}])
 result['producers'].extend([producer,copy.deepcopy(typed_correction['corrected_spec'])])
 result['stage5_metadata_lineage_recovery']={'base_context_sha256':PINS['context'],'measured_dev_manifest_sha256':PINS['dev_manifest'],
  'exact_existing_assets_registered':[{'path':p,**r} for p,r in sorted(ASSETS.items())],
  'foreign_author_code_relabelled_as_project_authored':False,'new_reference_array_producer_claimed':False,
  'numeric_or_model_assets_changed':False,'runtime_or_CV_or_native400_rerun':False,
  'typed_upstream_classification_correction':copy.deepcopy(typed_correction)}
 for key,value in original.items():
  if key not in ('inventories','producers'):need(result[key]==value,'original_context_metadata_changed')
 for key in ('inventories','producers'):need(result[key][:len(original[key])]==original[key],'original_context_list_prefix_changed')
 return result

def load_module(path,pin,name):
 artifact(path,pin);spec=importlib.util.spec_from_file_location(name,path)
 m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def validate_closure(context,context_path,rows,args,out):
 gate=load_module(args.gate_script,PINS['gate'],'metadata_lineage_original_gate')
 builder=load_module(args.review_builder,PINS['review_builder'],'metadata_lineage_original_review_builder')
 b=builder.ReviewBuilder(gate,context,Path(context_path).parent,rows)
 for name in ('sources','inventories','packages','official_weights','historical_models','historical_properties','producers'):getattr(b,name)()
 out.mkdir(mode=0o700);b.normalize_inventories(out)
 original_array_options=copy.deepcopy(b.candidates[PINS['reference_array']])
 need(all(option.get('receipt',{}).get('sha256')!=PINS['reference_receipt']
      for _,option in original_array_options),'original_receipt_must_not_become_a_new_array_producer')
 resolved={path:b.resolve(row['sha256']) for path,row in ASSETS.items()}
 need(b.candidates[PINS['reference_array']]==original_array_options,'existing_array_producer_candidates_changed')
 selected_rows={path:{'path':path,**row} for path,row in ASSETS.items()}
 review={'source_registry':b.registry,'nodes':list(b.nodes.values()),
  'assets':[{**selected_rows[path],'node':identifier} for path,identifier in resolved.items()]}
 lineage=gate.validate_lineage(review,selected_rows,{},Path(context_path).parent)
 correction=context['stage5_metadata_lineage_recovery']['typed_upstream_classification_correction']
 selected=b.nodes[REFERENCE_INPUTS['processed_metadata_sha256'][1]]
 need(selected.get('receipt',{}).get('sha256')==PINS['stage1_receipt']
  and selected.get('source_evidence_scope')==correction['corrected_spec']['source_evidence_scope']
  and {(p['input_sha_pointer'],p['category']) for p in selected['parents']}==
      {(p['sha_pattern'],p['category']) for p in correction['corrected_spec']['inputs']},
  'narrow_Stage1_priority39_correction_not_actually_selected')
 return {'exact_three_existing_asset_nodes_resolved':resolved,'resolved_parent_node_count':len(b.nodes),
  'original_lineage_gate_checked_for_exact_three_and_parents':lineage,
  'narrow_Stage1_priority39_correction_actually_selected':True,
  'all_385_asset_full_gate_run_here':False,'existing_reference_array_producer_preserved':True,
  'independent_formal_finalizer_and_machine_gate_still_required':True}

def prepare(args):
 base=artifact(args.base_context,PINS['context']);dev=artifact(args.dev_manifest,PINS['dev_manifest'])
 blocked=artifact(args.blocked,PINS['blocked']);author=artifact(args.author_inventory,PINS['author_inventory'])
 ref=artifact(args.reference_receipt,PINS['reference_receipt'],2544)
 producer=artifact(args.producer_source,PINS['producer_code'],28838)
 original=read(args.base_context);rows=validate_manifest_and_blocked(read(args.dev_manifest),read(args.blocked));validate_reference(read(args.reference_receipt))
 root=Path(args.author_source_root);need(root.is_absolute() and root.is_dir(),'actual_pinned_author_source_root_required')
 artifact(root/'LICENSE',PINS['author_license'],1071)
 members={name:artifact(root/name,ASSETS['external/ms-pred/'+name]['sha256'],ASSETS['external/ms-pred/'+name]['size_bytes']) for name in ('pyproject.toml','requirements.txt')}
 out=Path(args.output);need(out.is_absolute() and not out.exists() and not out.is_symlink(),'fresh_absolute_metadata_recovery_output_required')
 out.mkdir(mode=0o700,parents=True)
 inv=write_new(out/'extra_author_root_metadata_inventory_actual.json',foreign_inventory(read(args.author_inventory),members))
 code=write_new(out/'reference_key_producer_code_inventory_actual.json',{'format':'actual-executed-reference-key-producer-source-inventory-v1',
  'members':[{'path':'operator/prepare_stage5_runtime_inputs_remote.py','sha256':producer['sha256'],'size_bytes':producer['size_bytes']}],
  'actual_existing_producer_source':producer,'current_inventory_did_not_execute_or_recompute_the_original_array':True})
 registration=reference_producer(ref);correction=stage1_type_correction(original,args.base_context)
 context=extend_context(original,inv,code,registration,correction)
 closure=validate_closure(context,args.base_context,rows,args,out/'closure-validation')
 # The original manifest and all original input metadata remain unchanged.
 for descriptor in (base,dev,blocked,author,ref,producer):artifact(descriptor['path'],descriptor['sha256'],descriptor['size_bytes'])
 new=write_new(out/'source_context_actual.json',context)
 receipt={'format':'casmi26-stage5-metadata-lineage-recovery-v1','status':'ACTUAL_EXISTING_THREE_ASSET_LINEAGE_REGISTERED',
  'original_context':base,'new_context':new,'dev_manifest':dev,'blocked_lineage_history':blocked,
  'measured_asset_count':385,'original_roster_unchanged':True,'all_385_payload_bytes_rehashed':False,
  'added_registration_count':3,'added_registrations':[{'path':p,**r} for p,r in sorted(ASSETS.items())],
  'added_inventory_count':2,'added_receipt_producer_count':1,'added_upstream_type_correction_count':1,
  'typed_upstream_classification_correction':correction,'foreign_author_metadata_inventory':inv,
  'executed_reference_key_producer_code_inventory':code,'reference_receipt':ref,'reference_metadata_producer':registration,
  'original_author_inventory':author,'actual_author_source_members':members,'actual_three_asset_parent_closure':closure,
  'original_inventories_preserved_prefix':True,'original_producers_preserved_prefix':True,'source_registry_preserved_exactly':True,
  'numeric_or_model_assets_changed':False,'runtime_or_CV_or_native400_rerun':False,'old_failed_context_or_exit_modified':False,
  'independent_compliance_approved':False,'generator_source_sha256':sha(__file__)}
 receipt_desc=write_new(out/'metadata_lineage_recovery_actual.json',receipt)
 return {'status':receipt['status'],'new_context':new,'metadata_lineage_recovery_receipt':receipt_desc,
  'added_registration_count':3,'independent_finalizer_and_gate_still_required':True,'science_reexecuted':False}

def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__)
 for name in ('base-context','dev-manifest','blocked','author-inventory','author-source-root','reference-receipt','producer-source','review-builder','gate-script','output'):
  p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args(argv);os.umask(0o077)
 result=prepare(a);print(json.dumps(result,sort_keys=True));return 0

if __name__=='__main__':raise SystemExit(main())
