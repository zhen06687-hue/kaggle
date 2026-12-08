#!/usr/bin/env python3
"""Append five exact CF guarded-reference type corrections to template 853.

This performs metadata preparation only. It preserves the earlier three-asset
and Stage1 fixes, every original guarded SHA, all model/data parents and the
stock gates. The full expanded a1 context is diagnostic history, never the new
template. A separate actual full388 preflight is mandatory before formal5.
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

BASE_GENERATOR_SHA='7397b38c95fbe90342b32a23d3e7d8f5dfd58531ee49d398391c020eaa12948b'
TEMPLATE_SHA='853764ebf317be89877cb1ec403f836b0776cbe593aa2984b687a9589f7bcb3a'
EXPANDED_DIAGNOSTIC_CONTEXT_SHA='a1c1d427c11304a17ceb48572d9464b66ad3370ffea805e4f4e98ee377864070'
GUARD_MAP_SHA='72356bdbe4988a53a4f15ccd9f81bebfb8c0b10ff6eed90ddc27ac08cdb00afa'
AUX_MAP_SHA='4f6f41abd8c06ca31618d4d5db967ec1240074e885ce409a30abc8546ce82257'
CF_RECEIPTS=(
 '4e64d673f21e85560f7c53131777b05f39648155c35164f390847a960eeb134b',
 '2978e63b6944a5f5af6b6721823a27d8abf667926e403cfb2348cbe3b962fa4e',
 '5cab5e75cbbfd5110a3e3ae842bd4a614fc72bb0857f8148e86767b1d9b88832',
 '0034511b4a915bc15fe062ecd1f5fde9fc6a1433f7d4cad1a117baff5f358187',
 '48e7d43c4c456221080151944c3377865621ba934b342cee12b5416d554135dc')
GUARDED_REFERENCES=(
 'LICENSE','NOTICE.md','configs/stage1.json','configs/stage2.json',
 'configs/stage3_acquisition.json','configs/stage3_formula_10elements.json',
 'configs/stage3_formula_a40_chnops.json','configs/stage4_formula.json','configs/stage4_retriever.json',
 'notebooks/kernel-metadata.stage3.json.template','notebooks/stage3_offline_submission.ipynb',
 'pyproject.toml','reports/stage2-20261204-full/stage2_cv_results.json',
 'requirements_lock.txt','requirements_stage2_lock.txt','requirements_stage3_control.txt',
 'requirements_stage3_models.txt','requirements_stage4_models.txt')
HEX=re.compile('[0-9a-f]{64}')

def need(value,reason):
 if not value:raise ValueError(reason)

def base():
 p=Path(__file__).with_name('prepare_stage5_three_metadata_lineage.py')
 need(p.is_file() and not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest()==BASE_GENERATOR_SHA,
  'sealed_first_metadata_generator_SHA_required')
 s=importlib.util.spec_from_file_location('_sealed_three_metadata_generator_v1_for_v2',p)
 m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def pointer(name):return '/original_guarded_source_pins/'+name.replace('~','~0').replace('/','~1')

def corrections(context,context_path,diagnosis):
 m=base()
 need(diagnosis.get('status')=='DIAGNOSTIC_ONLY_NO_COMPLIANCE_APPROVAL'
  and diagnosis.get('original_context_sha256')==EXPANDED_DIAGNOSTIC_CONTEXT_SHA
  and diagnosis.get('actual_roster_count')==388 and diagnosis.get('resolved_nodes')==633
  and diagnosis.get('unresolved')==[] and diagnosis.get('source_or_model_or_asset_mutations') is False
  and diagnosis.get('original_gate_or_resolver_modified') is False,'actual_full388_633_diagnostic_history_required')
 edges=diagnosis.get('invalid_code_parent_edges',[])
 need(len(edges)==90,'exact_ninety_reported_CF_reference_edges_required')
 result=[]
 for fold,receipt_sha in enumerate(CF_RECEIPTS):
  candidates=[p for p in context['producers'] if p.get('kind')=='self_produced'
   and p.get('receipt',{}).get('sha256')==receipt_sha and p.get('output_sha_patterns')==['/checkpoint_sha256']]
  need(len(candidates)==1,'one_original_CF_descriptor_per_fold_required')
  old=copy.deepcopy(candidates[0]);original_inputs=[{'category':'data','sha_pattern':'/raw_train_sha256'},
   {'category':'model','sha_pattern':'/parent_checkpoint_sha256'},
   {'category':'code','sha_pattern':'/original_guarded_source_pins/*'}]
  need(old.get('inputs')==original_inputs and old.get('priority',40)==40,'original_CF_wildcard_descriptor_changed')
  need(not any(p.get('priority',40)<40 and p.get('receipt',{}).get('sha256')==receipt_sha
   and p.get('output_sha_patterns')==['/checkpoint_sha256'] for p in context['producers']),
   'prior_competing_CF_typing_override_not_allowed')
  p=Path(old['receipt']['path']);p=p if p.is_absolute() else Path(context_path).parent/p
  receipt=m.artifact(p,receipt_sha,20155);d=m.read(p)
  need(d.get('fold')==fold and d.get('status')=='ORIGINAL_CF_EXECUTION_SOURCE_AND_OUTPUT_EVIDENCE_RECONCILED'
   and d.get('original_exit_code')==0 and d.get('model_loaded_or_training_performed') is False
   and d.get('reconciliation_created_now_not_original_training_receipt') is True
   and d.get('original_training_report_implementation_binding_field_present') is False
   and d.get('checkpoint_binary_rehashed_by_this_helper') is False
   and d.get('original_deployment_asset',{}).get('sha256')==d.get('checkpoint_sha256'),
   'original_CF_receipt_identity_or_scope_changed')
  guards=d.get('original_guarded_source_pins',{})
  need(isinstance(guards,dict) and len(guards)==155 and m.commitment(guards)==GUARD_MAP_SHA,
   'exact_all155_original_guarded_source_SHA_required')
  refs={name:guards.get(name) for name in GUARDED_REFERENCES}
  need(len(refs)==18 and m.commitment(refs)==AUX_MAP_SHA,'exact_eighteen_guarded_reference_identities_required')
  inputs=copy.deepcopy(original_inputs[:2]);changed=[];code=[]
  for name,h in sorted(guards.items()):
   if name in refs:
    category='evidence';changed.append({'guarded_reference_path':name,'sha256':h,'input_sha_pointer':pointer(name),
     'original_category':'code','corrected_category':'evidence'})
   else:
    need(Path(name).suffix in {'.py','.pyx','.sh'},'no_generic_guarded_reference_exemption_allowed')
    category='code';code.append(name)
   inputs.append({'sha_pattern':pointer(name),'category':category})
  need(len(code)==137 and len(changed)==18 and len(inputs)==157,'exact_CF_parent_population_required')
  actual_edges=[e for e in edges if e.get('node_receipt',{}).get('sha256')==receipt_sha]
  need(len(actual_edges)==18 and len({e['edge']['input_sha_pointer'] for e in actual_edges})==18,
   'actual_CF_diagnostic_population_changed')
  by_pointer={pointer(name):h for name,h in refs.items()}
  for e in actual_edges:
   need(e.get('node_kind')=='self_produced' and e.get('node_sha256')==d['checkpoint_sha256']
    and e.get('code_parent_kind')=='authored_inventory_member'
    and e.get('edge',{}).get('category')=='code'
    and e['edge']['input_sha_pointer'] in by_pointer
    and e.get('code_parent_sha256')==by_pointer[e['edge']['input_sha_pointer']],
    'actual_CF_diagnostic_edge_not_equal_original_guarded_reference')
  new=copy.deepcopy(old);new.update(inputs=inputs,priority=39,
   source_evidence_scope=old.get('source_evidence_scope','')+'; current exact guarded-reference type correction: all 155 original source/config guard SHA parents and original data/model parents retained; 137 executable source guards remain code, the exact 18 docs/config/notebook/dependency guard references are evidence for this producer, without asserting notebooks inherently contain no code; no training, checkpoint rehash or missing historical execution field added.')
  result.append({'fold':fold,'original_receipt':receipt,'checkpoint_sha256':d['checkpoint_sha256'],
   'original_spec':old,'original_spec_sha256':m.commitment(old),'corrected_spec':new,'corrected_spec_sha256':m.commitment(new),
   'original_guarded_source_pins':guards,'original_guarded_source_pins_sha256':GUARD_MAP_SHA,
   'reclassified_guarded_references':changed,'executable_guard_paths_preserved':code,
   'original_data_and_model_inputs_preserved':True,'all_original_guarded_SHA_preserved':True,
   'original_guard_count':155,'code_guard_count':137,'evidence_guard_count':18,
   'original_priority':40,'corrected_priority':39,'original_descriptor_preserved':True})
 need({e['node_receipt']['sha256'] for e in edges}==set(CF_RECEIPTS),'unexpected_non_CF_diagnostic_origin')
 return result

def extend(context,items,diagnosis_desc):
 need(len(items)==5 and 'stage5_cf_guarded_reference_typing_recovery' not in context,
  'fresh_unexpanded_template_for_five_CF_overrides_required')
 new=copy.deepcopy(context);new['producers'].extend(copy.deepcopy(x['corrected_spec']) for x in items)
 new['stage5_cf_guarded_reference_typing_recovery']={
  'base_template_sha256':TEMPLATE_SHA,'full_failed_context_sha256':EXPANDED_DIAGNOSTIC_CONTEXT_SHA,
  'diagnosis':diagnosis_desc,'corrected_fold_count':5,'reclassified_guarded_reference_edges':90,
  'original_155_guarded_SHA_per_fold_preserved':True,'original_data_model_parents_preserved':True,
  'original_spec_commitments':[x['original_spec_sha256'] for x in items],
  'corrected_spec_commitments':[x['corrected_spec_sha256'] for x in items],
  'full388_gate_still_required':True,'models_or_numeric_assets_changed':False,'training_CV_native400_rerun':False}
 for key,value in context.items():
  if key!='producers':need(new[key]==value,'original_template_field_changed')
 need(new['producers'][:len(context['producers'])]==context['producers'],'original_template_producer_prefix_changed')
 return new

def prepare(args):
 m=base();template=m.artifact(args.base_context,TEMPLATE_SHA)
 expanded=m.artifact(args.expanded_diagnostic_context,EXPANDED_DIAGNOSTIC_CONTEXT_SHA)
 need(HEX.fullmatch(args.diagnosis_sha256 or '') and args.diagnosis_sha256!='0'*64,'actual_full_diagnostic_SHA_required')
 diagnosis_desc=m.artifact(args.diagnosis,args.diagnosis_sha256)
 dev=m.artifact(args.dev_manifest,m.PINS['dev_manifest']);d=m.read(args.dev_manifest)
 need(d.get('release_stage')=='development_rehearsal' and len(d.get('files',[]))==385,
  'unchanged_actual385_development_roster_required')
 original=m.read(args.base_context);items=corrections(original,args.base_context,m.read(args.diagnosis))
 new=extend(original,items,diagnosis_desc);out=Path(args.output)
 need(out.is_absolute() and not out.exists() and not out.is_symlink(),'fresh_absolute_CF_metadata_output_required')
 out.mkdir(mode=0o700,parents=True)
 context_desc=m.write_new(out/'source_context_actual.json',new)
 for desc in (template,expanded,diagnosis_desc,dev):m.artifact(desc['path'],desc['sha256'],desc['size_bytes'])
 receipt={'format':'casmi26-stage5-cf-guarded-reference-lineage-recovery-v1',
  'status':'ACTUAL_FIVE_CF_GUARDED_REFERENCE_TYPES_REGISTERED_PENDING_FULL_GATE',
  'original_context':template,'new_context':context_desc,'expanded_failed_context':expanded,'full_diagnosis':diagnosis_desc,
  'dev_manifest':dev,'measured_asset_count':385,'full_preflight_roster_count':388,
  'original_roster_unchanged':True,'all385_payload_bytes_rehashed_here':False,
  'cf_type_corrections':items,'added_CF_type_override_count':5,'reclassified_guarded_reference_edges':90,
  'executable_code_guard_edges_preserved':685,'all_original_guarded_SHA_preserved':True,
  'all_original_data_model_parents_preserved':True,'original_producers_preserved_prefix':True,
  'original_inventories_and_registry_preserved_exactly':True,'original_failed_states_modified':False,
  'models_or_numeric_assets_changed':False,'training_CV_native400_rerun':False,
  'independent_full388_preflight_passed_here':False,'full388_finalizer_reviewer_gate_still_required':True,
  'generator_source_sha256':m.sha(__file__)}
 receipt_desc=m.write_new(out/'cf_guarded_reference_typing_receipt_actual.json',receipt)
 return {'status':receipt['status'],'new_context':context_desc,'cf_guarded_reference_typing_receipt':receipt_desc,
  'full388_preflight_required':True,'jobs_launched':False,'science_reexecuted':False}

def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__)
 for name in ('base-context','expanded-diagnostic-context','diagnosis','dev-manifest','output'):
  p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--diagnosis-sha256',required=True)
 a=p.parse_args(argv);os.umask(0o077);print(json.dumps(prepare(a),sort_keys=True));return 0

if __name__=='__main__':raise SystemExit(main())
