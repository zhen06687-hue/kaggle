#!/usr/bin/env python3
"""Complete a reviewed source context from ACTUAL dev/CV/native400 metadata.

No remote/API/Git/power or model import. This does not approve compliance and
never treats unknown data/models as project documents. Existing source DAG
candidates win; only explicit current source/doc inventories and checked actual
producer bridges are appended. The independent gate still hashes the roster.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path,PurePosixPath
import re
import sys

sys.dont_write_bytecode=True
HEX=re.compile('[0-9a-f]{64}')
RAW_TRAIN='9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
EVAL_WRAPPER='a644846c24a062667342bbfac723125bb7990b067a89f84e1d820f8f6686b184'
EVAL_PLAN='08af1d294320f39ccbc1ae1b74d8197ec825702ca316d718c91d27367df26f5f'
MASSBANK_HANDOFF_SHA='d25dfbaa0cdbf7e6615530b1eeea4f9b40c2af2320c4a54b0fc2643abba0f6c3'
MASSBANK_ARCHIVE_SHA='ba5937bc83018a229e486657bdfd9cb21a6b2ab8c50542fd9b18d540613f2a1d'
MASSBANK_EXPORTER_SHA='6a679849b5310fac0dac53e1b4463e319e111bdb2548519000c3ceaff5eb02ce'
MASSBANK_WRAPPER_SHA='e2a6b8512fe8adf4202de26b4969af879da76397d64c1aaf8f2bf68a0cc92866'
MASSBANK_COMMIT='72980b3af504cfd1e89ac54d7698d3da45d85a58'
OWN_CONFIGS={'model_provenance.json','runtime_config.json','feature_contract.json','forward_config.json'}
SUPPLEMENTAL={'proofs/offline400_probe_receipt.json':'probe_receipt.json',
 'proofs/stage5_offline_inference_report.json':'stage5_offline_inference_report.json',
 'proofs/native400_actual_proof.json':None}

class Blocked(ValueError):pass

def need(value,reason):
 if not value:raise Blocked(reason)

def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(path):
 p=Path(path);need(p.is_file() and not p.is_symlink(),'required_actual_regular_JSON_missing:'+str(p));d=json.loads(p.read_bytes());need(isinstance(d,dict),'actual_JSON_object_required');return d

def evidence(path):
 p=Path(path);return {'path':str(p.resolve()),'sha256':sha(p),'size_bytes':p.stat().st_size}

def pinned(path,h):
 need(HEX.fullmatch(h or '') and sha(path)==h,'explicit_actual_SHA_mismatch:'+str(path));return read(path)

def write_new(path,value):
 p=Path(path);need(not p.exists(),'preserve_previous_context_artifact_choose_new_scope');p.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
 raw=(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
 with p.open('xb') as f:os.chmod(p,0o600);f.write(raw);f.flush();os.fsync(f.fileno())
 return evidence(p)

def load_module(path,h,name):
 need(Path(path).is_file() and not Path(path).is_symlink() and sha(path)==h,'pinned_current_review_or_gate_source_required');s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def safe(name):
 p=PurePosixPath(name);need(isinstance(name,str) and p.as_posix()==name and not p.is_absolute() and '..' not in p.parts and '\\' not in name,'safe_bundle_asset_path_required');return p

def rows_from(manifest):
 rows={}
 for r in manifest.get('files',[]):
  name=r['path'];safe(name);need(name not in rows and r.get('role') and HEX.fullmatch(r.get('sha256','')) and type(r.get('size_bytes')) is int,'unique_complete_actual_asset_rows_required');rows[name]=r
 need(rows,'actual_dev_roster_cannot_be_empty');return rows

def core_builder(gate,builder_module,context,base,rows):
 b=builder_module.ReviewBuilder(gate,context,base,rows)
 for name in ('sources','inventories','packages','official_weights','historical_models','historical_properties','producers'):getattr(b,name)()
 return b

def verify_actual_inputs(a):
 context=pinned(a.source_context,a.source_context_sha256)
 for key in ('reviewer','reviewed_at_utc','author_source_root','audit_document','massbank','scientific_disclosures'):
  need(key in context,'complete_reviewed_context_field_missing:'+key)
 manifest=pinned(a.dev_bundle/'stage5_bundle_manifest.json',a.dev_manifest_sha256)
 need(manifest.get('format')=='casmi26-stage5-loose-offline-v1' and manifest.get('release_stage')=='development_rehearsal'
  and manifest.get('model_scope')=='5fold_ensemble' and manifest.get('candidate_count')==4236694,'actual_new_fivefold_development_bundle_required')
 spec=read(a.dev_spec);build=read(a.dev_spec.with_suffix(a.dev_spec.suffix+'.build_actual_receipt.json'))
 need(build.get('status')=='ACTUAL_STAGE5_RELEASE_BUNDLE_BUILT' and build.get('actual_builder_exit_code')==0
  and build.get('wrapper_sha256')=='37ef423e3a362410c3c0e44305b0b221358e87d06a1ca6b80ee5eea70431ba4f'
  and build.get('manifest',{}).get('sha256')==a.dev_manifest_sha256 and build.get('spec',{}).get('sha256')==sha(a.dev_spec),'actual_dev_builder_spec_manifest_binding_required')
 rows=rows_from(manifest);declared={r['path']:r for r in spec.get('assets',[])}
 need(len(declared)==len(spec.get('assets',[])),'duplicate_actual_dev_spec_asset')
 cv=read(a.cv_root/'stage5_cv_report.json')
 need(cv.get('status')=='STAGE5_OUTER_FOLD_RANKERS_EVALUATED' and cv.get('development') is False and cv.get('full_five_fold_scored') is True
  and cv.get('validation_molecules')==1250 and cv.get('natural_product_molecules')==250 and cv.get('production_rankers_fitted') is True
  and cv.get('unbiased_estimate_claimed') is False,'actual_completed_fivefold_CV_and_trees_required')
 n=read(a.native400_proof);report=read(a.native400_root/'stage5_offline_inference_report.json');probe=read(a.native400_root/'probe_receipt.json')
 need(n.get('status')=='STAGE5_ACTUAL_400_NATIVE_OFFLINE_INFERENCE_VERIFIED' and n.get('child_exit_code')==0
  and n.get('actual_400_assertions_passed') is True and n.get('native_network_isolation_verified') is True
  and n.get('fresh_learned_scores_executed_on_actual_cuda') is True and n.get('bundle_manifest_sha256')==a.dev_manifest_sha256
  and n.get('inference_report_sha256')==sha(a.native400_root/'stage5_offline_inference_report.json'),'actual_native400_current_dev_proof_required')
 need(report.get('status')=='STAGE5_FULL_INFERENCE_COMPLETED' and report.get('actual_inference_molecules')==400 and report.get('fallback_molecules')==0
  and report.get('actual_cuda_scoring_verified') is True and report.get('bundle_verification',{}).get('manifest_sha256')==a.dev_manifest_sha256
  and report.get('submission_validation',{}).get('assertions_count')==10 and report.get('submission_validation',{}).get('all_passed') is True
  and report.get('execution_environment',{}).get('python_target_executed')=='3.13','actual_full400_native_report_required')
 need(probe.get('status')=='STAGE5_FULL400_REPLAY_COMPLETED' and probe.get('actual_molecules')==400
  and probe.get('report_sha256')==sha(a.native400_root/'stage5_offline_inference_report.json') and probe.get('native_guard_proof_sha256')==sha(a.native400_proof),'actual_full400_probe_binding_required')
 runtime=a.native400_root.parent
 need(a.dev_bundle.parent==runtime and a.dev_spec.parent==runtime,'measured_dev_and_native400_must_share_original_runtime_scope')
 phase=read(runtime/'phase-receipts/native400.actual.json')
 need(phase.get('phase')=='native400' and phase.get('phase_completed_by_actual_execution') is True
  and phase.get('wrapper_sha256')=='0168f3c5f7b31576fbf03e1cd55882de574ded6809ebff3d6409f8024e9dd919'
  and phase.get('plan_sha256')=='ff1184f4744ea934a6f8507dd8a193d68c3d69f9e24617e5f2d3ec730983d386',
  'actual_source_bound_native400_phase_receipt_required')
 required={str((a.dev_bundle/'stage5_bundle_manifest.json').resolve()),str(a.native400_proof.resolve()),
  str((a.native400_root/'stage5_offline_inference_report.json').resolve()),str((a.native400_root/'probe_receipt.json').resolve())}
 observed=set()
 for item in phase['result']['bound_artifacts']:
  file=Path(item['path']);need(file.is_file() and sha(file)==item['sha256'],'actual_native400_phase_artifact_changed');observed.add(str(file.resolve()))
 need(required<=observed,'native400_phase_did_not_bind_all_actual_proofs')
 jobs=runtime.parents[1]/'runtime/jobs';name='stage5-r8-release-runtime-v4-native400';job=read(jobs/(name+'.json'));exit_=read(jobs/(name+'.exit.json'))
 h=hashlib.sha256(json.dumps([job['command'],str(Path(job['cwd']).resolve()),job['smoke_only'],job.get('deps',[])],sort_keys=True,separators=(',',':')).encode()).hexdigest()
 need(job.get('job_id')==name and sha(job['command'][1])==phase['wrapper_sha256'] and exit_.get('job_id')==name
  and exit_.get('status')=='SUCCEEDED' and exit_.get('exit_code')==0 and exit_.get('child_returncode')==0
  and exit_.get('command_sha256')==h,'actual_native400_wrapper_exit_command_required')
 return context,manifest,spec,rows,declared

def exact_source(a,row,declared,expected):
 source=Path(expected).resolve();need(row['path'] in declared,'owned_document_not_explicit_in_actual_dev_spec:'+row['path']);entry=declared[row['path']]
 need(Path(entry['source']).resolve()==source and entry['sha256']==row['sha256'] and entry['size_bytes']==row['size_bytes'],
  'owned_document_source_does_not_match_exact_measured_spec:'+row['path'])
 need(source.is_file() and not source.is_symlink() and source.stat().st_size==row['size_bytes'] and sha(source)==row['sha256']
  and sha(a.dev_bundle/row['path'])==row['sha256'],'owned_document_actual_source_or_dev_bytes_changed:'+row['path']);return source

def project_inventory(a,rows,known,declared):
 members=[];metadata=a.dev_spec.parent/(a.dev_spec.stem+'-metadata');evalroot=a.evaluation_spec.parent
 typed={**{x:metadata/x for x in OWN_CONFIGS},'proofs/smoke24_actual_adapter.json':metadata/'smoke24_actual_adapter.json',
  'proofs/stage5_cv_report.json':a.cv_root/'stage5_cv_report.json',
  'proofs/retrieval_smoke24_health_actual.json':evalroot/'retrieval-smoke24/retrieval_smoke24_health_actual.json',
  'provenance/evaluation_preparation_actual_receipt.json':a.evaluation_spec.with_suffix(a.evaluation_spec.suffix+'.actual_receipt.json')}
 evaluation=read(a.evaluation_spec)
 compute=Path(evaluation['tiered_audit']['root']).resolve()
 need(compute==a.source_project.parents[3].resolve(),'actual_evaluation_compute_root_must_match_frozen_R7_source')
 typed['provenance/runtime_integrity_actual.receipt.json']=compute/'stage5/configs/runtime_integrity_actual.receipt.json'
 for fold in evaluation.get('folds',[]):
  f=fold['fold'];need(type(f) is int and 0<=f<5,'actual_evaluation_fold_required')
  for kind in ('retriever','formula'):
   for suffix in ('report','audit'):
    original=Path(fold[kind+'_'+suffix]);original=original if original.is_absolute() else (a.evaluation_spec.parent/original).resolve()
    typed['models/fold_'+str(f)+'/'+kind+'_'+suffix+'.json']=original
 for kind in ('lgbm','catboost'):
  for name in ('manifest.json','metadata.json'):typed['rankers/'+kind+'/'+name]=a.cv_root/'production_rankers'/kind/name
 for name,row in sorted(rows.items()):
  if row['sha256'] in known:continue
  local=a.source_project/name
  if row['role']=='source' and not name.startswith('external/'):
   need(local.is_file() and not local.is_symlink() and sha(local)==row['sha256'] and sha(a.dev_bundle/name)==row['sha256'],
    'new_source_not_exact_current_project_member:'+name)
   members.append({'path':name,'sha256':row['sha256'],'size_bytes':row['size_bytes'],'current_source_origin':str(local.resolve()),'historical_execution_claimed':False})
  elif name in typed and row['role'] in {'config','proof'}:
   source=exact_source(a,row,declared,typed[name]);members.append({'path':name,'sha256':row['sha256'],'size_bytes':row['size_bytes'],
    'current_source_origin':str(source),'scope':'explicit_measured_own_config_or_completed_run_metadata_not_model_or_data','historical_execution_claimed':False})
 # The current verifier's own source is explicitly authored now; this never
 # claims it produced old model weights, old arrays, or historical reports.
 members.append({'path':'private-audits/complete_stage5_actual_dev_source_context.py','sha256':sha(__file__),
  'size_bytes':Path(__file__).stat().st_size,'current_source_origin':str(Path(__file__).resolve()),'historical_execution_claimed':False})
 return members

def add_inventory(context,out,members,name):
 if not members:return
 artifact=write_new(out/name,{'status':'ACTUAL_CURRENT_PROJECT_SOURCE_AND_TYPED_DOCUMENT_INVENTORY','historical_execution_claimed':False,'members':members})
 context.setdefault('inventories',[]).append({'artifact':artifact,'author':'project_authored','member_sha_pattern':'/members/*/sha256','path_field':'path'})

def pointer(path):return '/'+str(path).replace('~','~0').replace('/','~1')

def append_producer(context,receipt,outputs,inputs,scope,*,metadata=False):
 if not outputs and not metadata:return
 context.setdefault('producers',[]).append({'kind':'producer_metadata' if metadata else 'self_produced','receipt':evidence(receipt),
  'output_is_receipt_bytes':metadata,'output_sha_patterns':outputs,'inputs':inputs,'source_evidence_scope':scope})

def massbank_credit_descriptors(a,context,rows,known,declared):
 prefix='provenance/massbank-attributions/';folder=a.dev_bundle/prefix
 need(context.get('massbank')=={'ledger':'provenance/massbank-attributions/massbank_attribution_accepted_pool.jsonl.gz.bin','notice':prefix+'MASSBANK_ATTRIBUTION_NOTICE.md','receipt':prefix+'massbank_attribution_receipt.json','handoff':prefix+'massbank_attribution_actual_handoff.json'},'exact_one_opaque_MassBank_ledger_review_mapping_required')
 receipt=folder/'massbank_attribution_receipt.json';handoff=folder/'massbank_attribution_actual_handoff.json'
 d=read(receipt);h=pinned(handoff,MASSBANK_HANDOFF_SHA);i=h['input_binding'];v=h['verified_artifacts']
 need(h.get('status')=='ACTUAL_MASSBANK_ACCEPTED_POOL_ATTRIBUTION_COMPLETE' and h.get('actual_exporter_exit_code')==0
  and h.get('recordwise_actual_authors_licenses_rechecked') is True and h.get('indexed_spectra_separate_count')==6706
  and h.get('smiles_peaks_or_private_queries_exported') is False and h.get('wrapper_sha256')==MASSBANK_WRAPPER_SHA,
  'known_actual_MassBank_attribution_closing_proof_required')
 need(d.get('status')=='MASSBANK_ACCEPTED_POOL_ATTRIBUTION_EXPORTED' and d.get('release')=='2026.11'
  and d.get('source_ref')==MASSBANK_COMMIT and d.get('counts',{}).get('accepted_pool_credits')==7013
  and d.get('source_archive_sha256')==i.get('source_archive_sha256')==MASSBANK_ARCHIVE_SHA
  and d.get('accepted_records_sha256')==i.get('accepted_records_sha256') and i.get('accepted_pool_count')==7013
  and i.get('indexed_spectra_separate_count')==6706 and d.get('export_script_sha256')==i.get('exporter_sha256')==MASSBANK_EXPORTER_SHA
  and sha(a.source_project/'scripts/export_stage5_massbank_attribution.py')==MASSBANK_EXPORTER_SHA,
  'original_MassBank_accepted_pool_archive_and_exporter_bindings_required')
 need(v.get('attribution_receipt_sha256')==sha(receipt) and v.get('ledger')==d['ledger'] and v.get('notice')==d['notice'],
  'actual_MassBank_credits_metadata_changed_after_recordwise_verification')
 outputs=[]
 for key in ('ledger','notice'):
  info=d[key];original_name=prefix+info['file'];safe(original_name)
  need(Path(info['file']).name==info['file'],'actual_MassBank_credit_basename_required')
  if key=='ledger':
   need(original_name=='provenance/massbank-attributions/massbank_attribution_accepted_pool.jsonl.gz','only_exact_original_MassBank_ledger_may_map_to_opaque')
   name='provenance/massbank-attributions/massbank_attribution_accepted_pool.jsonl.gz.bin'
   need(original_name not in rows,'opaque_dev_cannot_ship_duplicate_ledger_alias')
  else:name=original_name
  need(name in rows and name in declared,'actual_MassBank_credit_asset_missing')
  row=rows[name];source=Path(declared[name].get('source',''))
  need(source.is_absolute() and source.is_file() and not source.is_symlink(),
   'opaque_MassBank_original_compressed_source_required')
  file=exact_source(a,row,declared,source)
  need(row.get('role') in {'license','license_and_provenance'} and declared[name].get('role')==row['role'],
   'MassBank_credit_output_cannot_approve_model_or_numeric_role')
  need(row['sha256']==info['sha256'] and file.stat().st_size==row['size_bytes'],
   'actual_MassBank_credit_roster_differs_from_original_receipt')
  if key=='ledger':need(info.get('bytes')==row['size_bytes'],'actual_MassBank_ledger_byte_count_changed')
  if row['sha256'] not in known:outputs.append('/'+key+'/sha256')
 for file in (receipt,handoff):
  name=prefix+file.name;need(name in rows and rows[name].get('role') in {'license','license_and_provenance','proof'} and rows[name]['sha256']==sha(file) and rows[name]['size_bytes']==file.stat().st_size,
   'actual_MassBank_proof_not_in_measured_dev_roster')
 parents=[{'sha_pattern':'/accepted_records_sha256','category':'data'},{'sha_pattern':'/source_archive_sha256','category':'data'},
  {'sha_pattern':'/export_script_sha256','category':'code'}]
 append_producer(context,receipt,outputs,parents,'actual immutable accepted-pool license ledger/notice export; original recordwise verification closes authors and licenses; no numeric/model asset ownership granted')
 if sha(receipt) not in known:append_producer(context,receipt,[],parents,'actual original accepted-pool export receipt bytes and original source/exporter fields preserved',metadata=True)
 if sha(handoff) not in known:append_producer(context,handoff,[],[
  {'sha_pattern':'/input_binding/accepted_records_sha256','category':'data'},
  {'sha_pattern':'/input_binding/source_archive_sha256','category':'data'},
  {'sha_pattern':'/input_binding/exporter_sha256','category':'code'}, {'sha_pattern':'/wrapper_sha256','category':'code'}],
  'exact known original recordwise attribution closing proof; wrapper/exporter hashes are original recorded fields',metadata=True)

def checked_eval_execution(a):
 e=a.evaluation_spec.parent;phase=read(e/'phase-receipts/evaluate.actual.json');jobs=e.parents[1]/'runtime/jobs';name='stage5-r8-eval-v3-evaluate'
 spec=read(jobs/(name+'.json'));exit_=read(jobs/(name+'.exit.json'))
 command=spec['command'];digest=hashlib.sha256(json.dumps([command,str(Path(spec['cwd']).resolve()),spec['smoke_only'],spec.get('deps',[])],sort_keys=True,separators=(',',':')).encode()).hexdigest()
 need(spec.get('job_id')==name and exit_.get('job_id')==name and exit_.get('status')=='SUCCEEDED' and exit_.get('exit_code')==0
  and exit_.get('child_returncode')==0 and exit_.get('command_sha256')==digest,'actual_original_tree_training_exit_command_required')
 need(phase.get('phase')=='evaluate' and phase.get('phase_completed_by_actual_execution') is True and phase.get('wrapper_sha256')==EVAL_WRAPPER
  and sha(command[1])==EVAL_WRAPPER and phase.get('plan_sha256')==EVAL_PLAN,'actual_original_tree_training_wrapper_plan_required')
 need('--plan' in command and '--plan-sha256' in command and '--launch-binding' in command and '--launch-binding-sha256' in command,'original_tree_job_must_bind_launch_and_plan')
 need(command[command.index('--plan-sha256')+1]==EVAL_PLAN and sha(command[command.index('--plan')+1])==EVAL_PLAN,'original_tree_plan_bytes_changed')
 binding_path=Path(command[command.index('--launch-binding')+1]);binding_sha=command[command.index('--launch-binding-sha256')+1]
 binding=pinned(binding_path,binding_sha);need(binding.get('plan_sha256')==EVAL_PLAN and binding.get('wrapper_sha256')==EVAL_WRAPPER,'actual_tree_launch_binding_changed')
 codes={}
 for name_ in ('src/reranker/stage5_ranker.py','src/evaluation/stage5_cv.py','scripts/evaluate_stage5.py'):
  current=a.source_project/name_;actual=Path(spec['cwd'])/name_;need(sha(current)==sha(actual),'tree_original_executed_science_differs_from_current_deployment_source')
  need(binding.get('source_files',{}).get(name_)==sha(actual),'original_tree_science_source_proof_incomplete_or_changed')
  codes[name_]=sha(actual)
 need(phase['result']['cv_report']['sha256']==sha(a.cv_root/'stage5_cv_report.json'),'actual_phase_CV_report_changed')
 return phase,codes,{'phase':evidence(e/'phase-receipts/evaluate.actual.json'),'job_spec':evidence(jobs/('stage5-r8-eval-v3-evaluate.json')),
  'job_exit':evidence(jobs/('stage5-r8-eval-v3-evaluate.exit.json')),'original_launch_binding':evidence(binding_path)}

def verified_forward_components(a,rows,expected):
 spec=read(a.dev_bundle/'forward_config.json')
 commit='e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6';tree='9e03117d6e375948d2dddd36ac86a61327b63c40bc544028b2a138c39d24dbe7'
 checkpoints={'iceberg':('iceberg_msg_all',{'gen':'2752e31fb7acbc51ce7c7b4de089fd57dbb66ce93349a4fb8521108ffc933109',
  'inten':'b0d87deabc470dfa8379287f443067cfc2bec4999f17ef0f507702b3e4640b5b'}),
  'glacier':('glacier_msg',{'joint':'59c8d1d7f8838fda53282bed99af3988d070f1c9928a4d78d8a96b4d7265dd2a'})}
 adapters={'iceberg':'7cc84bd8711a696aa224c62a56f149af56616334545fb8908be88bd32c7c1353',
  'glacier':'f03f771403816719ce30aff22ece440c6cbd54964e1e55153e90124f3f3cc716'}
 need(spec.get('source_commit')==commit and spec.get('source_tree_sha256')==tree and set(spec.get('models',{}))==set(checkpoints),
  'exact_actual_MSG_forward_deployment_required')
 need(sha(a.source_project/'src/models/forward_sim_wrapper.py')=='79680a4dade1aaa963c59ab472c06dc7ec16d0aa57ab3d8b24539ca38b6414c1',
  'fingerprint_algorithm_source_changed')
 weights={};bindings={}
 for channel,(release,raw) in checkpoints.items():
  deployment=spec['models'][channel];need(deployment.get('release')==release and deployment.get('implementation')=='tensor'
   and set(deployment.get('checkpoints',{}))==set(raw),'exact_author_forward_release_and_tensor_policy_required')
  filename='stage5_iceberg_tensor.py' if channel=='iceberg' else 'stage5_glacier_tensor.py'
  need(sha(a.source_project/'src/models'/filename)==adapters[channel],'actual_forward_adapter_source_changed')
  for role,h in raw.items():
   path=deployment['checkpoints'][role];safe(path);need(rows.get(path,{}).get('role')=='model' and rows[path]['sha256']==h,
    'forward_fingerprint_component_not_actual_raw_checkpoint_asset');weights[channel+'/'+role]=h
  binding={'model_name':release,'checkpoints':raw,'source_commit':commit,'source_tree_sha256':tree,
   'max_nodes':100,'threshold':0.,'precision':'float32','implementation':'tensor',
   'adapter_sha256':adapters[channel],'author_loader_sha256':adapters['glacier']}
  fingerprint=hashlib.sha256(json.dumps(binding,sort_keys=True).encode()).hexdigest()
  need(expected.get(channel)==fingerprint,'opaque_forward_model_identity_not_equal_actual_component_fingerprint')
  bindings[channel]={'actual_component_binding':binding,'verified_simulator_fingerprint':fingerprint,
   'fingerprint_is_checkpoint_file_sha256':False}
 return weights,bindings

def production_trees(a,context,rows,known,out):
 phase,codes,execution=checked_eval_execution(a);registered=set(known);prov=read(a.dev_bundle/'model_provenance.json');runtime=read(a.dev_bundle/'runtime_config.json')
 need(len(prov.get('folds',[]))==5 and all(r[k]['training_provenance'].get('raw_train_sha256')==RAW_TRAIN for r in prov['folds'] for k in ('retriever','formula')),'actual_dev_base_models_must_bind_original_official_train')
 expected=runtime['model_score_binding'];forward_weights,forward_identity=verified_forward_components(a,rows,expected['forward_checkpoints_sha256']);raw={'raw_train_sha256':RAW_TRAIN,'code_sha256':codes,'current_verifier_source_sha256':sha(__file__),
  'retriever':expected['retriever_checkpoints_sha256'],'formula':expected['formula_checkpoints_sha256'],
  'embedding_manifests':expected['embedding_manifests_sha256'],'forward_weights':forward_weights}
 for kind in ('lgbm','catboost'):
  root=a.cv_root/'production_rankers'/kind;mf=root/'manifest.json';meta=root/'metadata.json';m=read(mf);d=read(meta);model=root/m['model']
  need(phase['result']['actual_production_tree_manifests'][kind]['sha256']==sha(mf),'original_training_phase_model_manifest_changed')
  need(d.get('kind')==kind and d.get('reporting_fold') is None and d.get('evaluation_mode')=='production_own_fold_oof_fit_no_validation_metric'
   and d.get('strict_nested') is False and d.get('unbiased_estimate_claimed') is False and d.get('model_sha256')==m['model_sha256']==sha(model)
   and m.get('metadata_sha256')==sha(meta) and d.get('training',{}).get('truth_candidate_injection') is False,'actual_production_tree_manifest_metadata_model_binding_required')
  need(d.get('expected_production_asset_sha256')=={k:expected[k] for k in ('retriever_checkpoints_sha256','formula_checkpoints_sha256','embedding_manifests_sha256','forward_checkpoints_sha256')},'actual_tree_expected_production_assets_changed')
  td=d['training']['training_data_sha256'];need(HEX.fullmatch(td),'original_training_matrix_digest_missing')
  record={'status':'ACTUAL_EXISTING_PRODUCTION_TREE_EXECUTION_AND_BYTES_RECONCILED','original_metadata_execution_code_field_available':False,
   'scope':'current read-only reconciliation of original successful phase/source bindings and original model/metadata; training matrix digest is original recorded value, not recomputed here',
   'kind':kind,'model_sha256':m['model_sha256'],'training_data_sha256':td,'metadata':evidence(meta),'manifest':evidence(mf),
   'execution':execution,'inputs':raw,'verified_forward_fingerprint_components':forward_identity}
  receipt=out/(kind+'-production-tree-actual-reconciliation.json');write_new(receipt,record)
  inputs=[{'sha_pattern':'/inputs/raw_train_sha256','category':'data'},{'sha_pattern':'/inputs/code_sha256/*','category':'code'},
   {'sha_pattern':'/inputs/current_verifier_source_sha256','category':'code'},
   {'sha_pattern':'/inputs/retriever/*','category':'model'},{'sha_pattern':'/inputs/formula/*','category':'model'},
   {'sha_pattern':'/inputs/embedding_manifests/*','category':'data'},{'sha_pattern':'/inputs/forward_weights/*','category':'model'}]
  if td not in registered:
   append_producer(context,receipt,['/training_data_sha256'],inputs,'actual successful tree training recorded this matrix digest; current reconciliation verifies unchanged execution/source/base assets, does not recalculate private features');registered.add(td)
  if m['model_sha256'] not in registered:append_producer(context,receipt,['/model_sha256'],[{'sha_pattern':'/training_data_sha256','category':'data'},
   {'sha_pattern':'/inputs/code_sha256/*','category':'code'},{'sha_pattern':'/inputs/current_verifier_source_sha256','category':'code'}],'actual original model file/metadata/phase execution joined; no after-the-fact original implementation field is claimed');registered.add(m['model_sha256'])

def supplemental(a,context,out,known):
 rows=[];members=[]
 for name,filename in SUPPLEMENTAL.items():
  file=a.native400_proof if filename is None else a.native400_root/filename;r={'path':name,'role':'proof','size_bytes':file.stat().st_size,'sha256':sha(file),'source_path':str(file.resolve())};rows.append(r)
  if r['sha256'] not in known:members.append({'path':name,'sha256':r['sha256'],'size_bytes':r['size_bytes'],'current_source_origin':str(file.resolve()),'scope':'actual completed native400 source-bound proof metadata, no model or feature payload'})
 context['supplemental_assets']=rows;add_inventory(context,out,members,'actual_native400_proof_inventory.json')
 return rows



R8_OLD_WRAPPER = 'c3881ed8bc8fda9882e2822a6763a3084fe43b49c2ecbfaa9875b36aeda96037'
R8_NEW_WRAPPER = '79680a4dade1aaa963c59ab472c06dc7ec16d0aa57ab3d8b24539ca38b6414c1'
R8_R7_INVENTORY = '926007d95323e743154e6d65ea55b08d9f5f947e5630f57ea10ddcb8a6a63265'
R8_PROBE_SOURCE = 'bfbb5ff16ec9db744eee9a544d98c1e7096d745d19cda7a7ea46b5907dccd8d0'
R8_EXPECTED_ADDITIONS = {'casmi26/docs/source_snapshots/stage5_forward_sim_wrapper_before_root_guard.py': 'c3881ed8bc8fda9882e2822a6763a3084fe43b49c2ecbfaa9875b36aeda96037', 'casmi26/scripts/probe_stage5_root_guard_gpu_v1.py': 'bfbb5ff16ec9db744eee9a544d98c1e7096d745d19cda7a7ea46b5907dccd8d0'}
R8_FIXED_CORE = {
 'src/pipeline/stage5_evaluation.py':'b35335e253b7fbbfb7d3c086d2ced52056c28bc3cc7b175eacfd49eb09b5b808',
 'src/inference/stage5_runtime.py':'56dd03a2685ee5e4c2b70a91dbab632cce4c2707aac19c11d0b857a82ae9d35f',
 'src/pipeline/stage5_features.py':'41ec1fa96c37f3075c5731e330ae0eccfde52f6bf000506e005e4dc936e12183',
 'src/models/stage5_iceberg_tensor.py':'7cc84bd8711a696aa224c62a56f149af56616334545fb8908be88bd32c7c1353',
 'src/models/stage5_glacier_tensor.py':'f03f771403816719ce30aff22ece440c6cbd54964e1e55153e90124f3f3cc716',
 'src/reranker/stage5_ranker.py':'8d0153300d291873f0cb956b21198b90e98603163c5306c494d3fb1224bc0ee0'}


def r8_structured_scope_checks(bounded):
 text_fields=('supported_numeric_claim','error_boundary','unavailable_case','old_contexts')
 false_fields=('training_or_indices_rebuilt','full_CV_or_native400_or_Kaggle_success_claimed')
 need(isinstance(bounded,dict) and set(bounded)==set(text_fields+false_fields),
  'R8_exact_six_field_structured_scope_required')
 for key in text_fields:
  need(isinstance(bounded[key],str) and bounded[key].strip(),
   'R8_nonempty_bounded_scope_explanation_required:'+key)
 for key in false_fields:
  need(bounded[key] is False,'R8_scope_cannot_claim_rebuild_or_later_success:'+key)
 return bounded


def r8_descriptor(row):
 need(isinstance(row,dict) and Path(row.get('path','')).is_absolute()
  and HEX.fullmatch(row.get('sha256','')) and type(row.get('size_bytes')) is int,
  'R8_actual_full_descriptor_required')
 p=Path(row['path']);need(p.is_file() and not p.is_symlink()
  and p.stat().st_size==row['size_bytes'] and sha(p)==row['sha256'],
  'R8_actual_descriptor_bytes_changed')
 return p

def r8_measured_proof(a,row,rows,declared):
 p=r8_descriptor(row);name=row.get('bundle_path');safe(name)
 need(name in rows and rows[name].get('role')=='proof' and name in declared,
  'R8_compatibility_evidence_must_be_measured_dev_proof')
 d=declared[name];r=rows[name]
 need(Path(d.get('source','')).resolve()==p.resolve()
  and d.get('role')==r.get('role')=='proof'
  and d.get('sha256')==r.get('sha256')==row['sha256']
  and d.get('size_bytes')==r.get('size_bytes')==row['size_bytes']
  and sha(a.dev_bundle/name)==row['sha256'],
  'R8_measured_proof_exact_source_SHA_size_required')
 return p

def r8_probe_checks(probe,forward_identity):
 need(probe.get('format')=='casmi26-stage5-forward-root-admissibility-probe-v1'
  and probe.get('status')=='ACTUAL_CUDA_FORWARD_ROOT_GUARD_COMPATIBILITY_VERIFIED'
  and probe.get('actual_cuda') is True and probe.get('torch_snapshot_preserved') is True
  and probe.get('source_delta_scope_validated') is True
  and set(probe.get('real_forward_channels',[]))=={'iceberg','glacier'}
  and probe.get('old_wrapper_sha256')==R8_OLD_WRAPPER
  and probe.get('new_wrapper_sha256')==R8_NEW_WRAPPER,
  'R8_actual_CUDA_probe_and_source_delta_required')
 need(probe.get('probe_source_sha256')==R8_PROBE_SOURCE
  and probe.get('rdkit_version')=='2026.03.3',
  'R8_actual_probe_source_hash_required')
 unchanged=probe.get('unchanged_source_files',{})
 need(all(unchanged.get(k)==h for k,h in R8_FIXED_CORE.items()),
  'R8_probe_fixed_core_SHA_mismatch')
 need(probe.get('source_commit')=='e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6'
  and probe.get('source_tree_sha256')=='9e03117d6e375948d2dddd36ac86a61327b63c40bc544028b2a138c39d24dbe7'
  and probe.get('source_license_sha256')=='611892e1b74471385c70d627fbc8466ba143ff6e92a17e32e9d937da67c62d0c',
  'R8_author_source_identity_must_remain_original')
 expected_weights={'2752e31fb7acbc51ce7c7b4de089fd57dbb66ce93349a4fb8521108ffc933109',
  'b0d87deabc470dfa8379287f443067cfc2bec4999f17ef0f507702b3e4640b5b',
  '59c8d1d7f8838fda53282bed99af3988d070f1c9928a4d78d8a96b4d7265dd2a'}
 weights=probe.get('checkpoint_sha256',{})
 need(isinstance(weights,dict) and len(weights)==3 and set(weights.values())==expected_weights,
  'R8_three_original_checkpoint_SHA_required')
 fingerprints=probe.get('model_fingerprints',{})
 need(fingerprints.get('old')==fingerprints.get('new')==forward_identity
  and set(forward_identity)=={'iceberg','glacier'},
  'R8_original_actual_model_fingerprints_must_match_dev')
 numeric=probe.get('valid_cuda_comparison',{})
 need(numeric.get('channel')=='iceberg' and numeric.get('requests')==6 and numeric.get('all_close') is True
  and numeric.get('raw_smiles_unchanged') is True and numeric.get('numeric_cache_used') is False,
  'R8_real_six_request_uncached_CUDA_parity_required')
 need(probe.get('new_glacier_real_valid_requests')==6,
  'R8_six_actual_new_GLACIER_controls_required_not_old_new_GLACIER_parity')
 root=probe.get('unsupported_root',{})
 need(root.get('source')=='public_MSG4M_not_CASMI' and root.get('raw_atoms')==16
  and root.get('author_root_atoms')==0 and root.get('old_backend_failed_as_expected') is True
  and root.get('new_iceberg_available') is False
  and root.get('new_reason')=='iceberg_empty_author_root'
  and root.get('new_glacier_available') is True
  and root.get('public_source_sha256')=='1f8ca23530d594836a29f7b07daff3698b558135604d957d3c5d82b58ff95e5f'
  and root.get('public_source_line')==46779,
  'R8_public_counterexample_not_actual_failed_CASMI_request_required')
 boundary=probe.get('backend_error_boundary',{})
 need(boundary.get('explicitly_injected_after_numerical_probe') is True
  and boundary.get('valid_request_error_propagated_unchanged') is True
  and boundary.get('injected_error_is_a_boundary_test_not_a_model_failure') is True
  and boundary.get('numeric_inference_error_suppressed') is False,
  'R8_actual_reviewed_probe_fault_injection_boundary_required')

def verify_r8_recovery(a,context,rows,declared):
 d=context.get('stage5_r8_recovery')
 need(isinstance(d,dict),'R8_explicit_recovery_source_context_required')
 old_path=r8_descriptor(d.get('source_r7_inventory'))
 new_path=r8_descriptor(d.get('source_inventory'))
 need(sha(new_path)=='99ec141b7f5a88eeca12fb70a5d29e8fc33237fe39e5c29cbcc40f1e1d163935','R8_actual_Root_frozen_347_member_inventory_SHA_required')
 need(sha(old_path)==R8_R7_INVENTORY,'R8_original_sealed_R7_inventory_required')
 compat_path=r8_measured_proof(a,d.get('compatibility_receipt'),rows,declared)
 probe_path=r8_measured_proof(a,d.get('actual_probe'),rows,declared)
 snapshot=r8_measured_proof(a,d.get('old_wrapper_snapshot'),rows,declared)
 need(sha(snapshot)==R8_OLD_WRAPPER,'R8_historical_wrapper_snapshot_must_be_original_bytes')
 compat=read(compat_path);probe=read(probe_path)
 need(compat.get('format')=='stage5-r8-wrapper-compatibility-actual-v1'
  and compat.get('old_wrapper_sha256')==R8_OLD_WRAPPER
  and compat.get('new_wrapper_sha256')==R8_NEW_WRAPPER
  and compat.get('source_r7_inventory_sha256')==sha(old_path)
  and compat.get('source_r8_inventory_sha256')==sha(new_path),
  'R8_compatibility_exact_wrapper_and_inventory_binding_required')
 for key in ('actual_probe_completed','supported_numeric_path_unchanged',
  'empty_author_root_is_unavailable','genuine_backend_errors_propagate',
  'binding_omits_wrapper_sha256_disclosed'):
  need(compat.get(key) is True,'R8_compatibility_contract_missing:'+key)
 need(compat.get('old_contexts_executed_under_new_wrapper') is False,
  'R8_historical_contexts_must_not_be_relabelled_new_execution')
 r8_structured_scope_checks(compat.get('scope'))
 actual=compat.get('actual_probe',{})
 need(Path(actual.get('path','')).resolve()==probe_path.resolve()
  and actual.get('sha256')==sha(probe_path),'R8_compatibility_must_pin_actual_probe_bytes')
 old,new=read(old_path),read(new_path)
 need(set(old)<=set(new),'R8_cannot_delete_original_R7_source_members')
 additions=set(new)-set(old);allowed=d.get('allowed_r8_source_additions')
 need(isinstance(allowed,list) and len(allowed)==len(set(allowed))
  and additions==set(allowed)==set(R8_EXPECTED_ADDITIONS),
  'R8_only_Root_exact_two_reviewed_source_additions_allowed')
 for name,h in R8_EXPECTED_ADDITIONS.items():
  need(new[name].get('sha256')==h,'R8_actual_added_source_SHA_not_reviewed:'+name)
 wrapper='casmi26/src/models/forward_sim_wrapper.py'
 need(old.get(wrapper,{}).get('sha256')==R8_OLD_WRAPPER
  and new.get(wrapper,{}).get('sha256')==R8_NEW_WRAPPER,
  'R8_only_actual_wrapper_delta_may_replace_original_member')
 for name,entry in old.items():
  if name!=wrapper:need(new[name]==entry,'R8_changed_unrelated_original_R7_source:'+name)
 for name,entry in new.items():
  need(name.startswith('casmi26/'),'R8_inventory_member_prefix_required')
  relative=name[len('casmi26/'):];safe(relative);p=a.source_project/relative
  need(p.is_file() and not p.is_symlink()
   and p.stat().st_size==entry.get('size_bytes',entry.get('bytes')) and sha(p)==entry['sha256'],
   'R8_actual_frozen_source_inventory_bytes_changed:'+name)
 for name,h in R8_EXPECTED_ADDITIONS.items():
  if h==R8_OLD_WRAPPER:
   need(new[name]['sha256']==sha(snapshot),'R8_exact_snapshot_inventory_must_match_measured_proof')
 # The old snapshot proof and the reviewed probe source have separate exact
 # inventory members; no set iteration order selects either artifact.
 for name,h in R8_FIXED_CORE.items():
  need(new.get('casmi26/'+name,{}).get('sha256')==h,
   'R8_fixed_core_must_remain_original:'+name)
 runtime=read(a.dev_bundle/'runtime_config.json')
 r8_probe_checks(probe,runtime['model_score_binding']['forward_checkpoints_sha256'])
 producers=d.get('proof_producers')
 need(isinstance(producers,dict) and set(producers)=={'actual_probe','compatibility_receipt'},
  'R8_explicit_actual_proof_producer_descriptors_required')
 for name in ('actual_probe','compatibility_receipt'):
  descriptor=producers[name];asset=d[name]
  need(descriptor.get('kind')=='producer_metadata' and descriptor.get('output_is_receipt_bytes') is True
   and descriptor.get('receipt',{}).get('sha256')==asset['sha256']
   and Path(descriptor.get('receipt',{}).get('path','')).resolve()==Path(asset['path']).resolve(),
   'R8_proof_producer_must_bind_exact_measured_receipt')
  inputs=descriptor.get('inputs',[])
  required={('/old_wrapper_sha256','code'),('/new_wrapper_sha256','code')}
  if name=='actual_probe':required|={('/probe_source_sha256','code'),('/unchanged_source_files/*','code'),('/checkpoint_sha256/*','model'),('/unsupported_root/public_source_sha256','data')}
  else:required.add(('/actual_probe/sha256','data'))
  observed={(x.get('sha_pattern'),x.get('category')) for x in inputs}
  need(required<=observed and {'data','code'}<={x.get('category') for x in inputs},
   'R8_proof_real_data_code_and_model_lineage_required')
  context.setdefault('producers',[]).append(descriptor)
 context.setdefault('inventories',[]).append({'artifact':d['source_inventory'],
  'author':'project_authored','member_sha_pattern':'/*/sha256','path_from_mapping_key':True})
 # Keep all original registry entries, inventories, model/data producers, and
 # the original three scientific_disclosures untouched. Independent closure
 # still rejects missing source/fixture/probe producer lineage.
 return {'R8_inventory_sha256':sha(new_path),'compatibility_receipt':evidence(compat_path),
  'actual_probe':evidence(probe_path),'old_wrapper_snapshot':evidence(snapshot),
  'historical_contexts_relabelled_as_new_execution':False}


def complete(a):
 need(not a.output.exists(),'fresh_source_context_output_required');context,manifest,spec,rows,declared=verify_actual_inputs(a)
 recovery=verify_r8_recovery(a,context,rows,declared)
 gate=load_module(a.gate_script,a.gate_script_sha256,'stage5_finalizer_actual_gate');builder_module=load_module(a.review_builder,a.review_builder_sha256,'stage5_finalizer_actual_builder')
 context=builder_module.absolute_artifacts(context,a.source_context.parent)
 core=core_builder(gate,builder_module,context,a.source_context.parent,rows);known=set(core.candidates)
 a.output.mkdir(parents=True,exist_ok=False,mode=0o700)
 members=project_inventory(a,rows,known,declared);add_inventory(context,a.output,members,'current_dev_project_document_inventory.json')
 # Native proofs are deliberately the only supplemental additions permitted by
 # the frozen formal helper. The separate dev24 replay does not alter the roster.
 extra=supplemental(a,context,a.output,known)
 production_trees(a,context,rows,known,a.output)
 massbank_credit_descriptors(a,context,rows,known,declared)
 allrows={**rows,**{x['path']:x for x in extra}};closure=core_builder(gate,builder_module,context,a.source_context.parent,allrows)
 checkdir=a.output/'lineage-check-inventories';checkdir.mkdir();closure.normalize_inventories(checkdir);unknown=[]
 for name,row in sorted(allrows.items()):
  try:closure.resolve(row['sha256'])
  except (ValueError,KeyError,TypeError) as exc:unknown.append({'path':name,'role':row['role'],'sha256':row['sha256'],'reason':str(exc)});closure.active.clear()
 if unknown:
  write_new(a.output/'blocked.json',{'status':'BLOCKED_UNKNOWN_ACTUAL_DEV_LINEAGE','unknown':unknown,'compliance_approved':False,'actual_context_success_claimed':False});raise Blocked('unknown_actual_dev_asset_lineage:'+str(len(unknown)))
 # The full independent gate still verifies every bulk byte, license/host proof,
 # and roster later. Closing metadata nodes is not a compliance approval.
 target=a.output/'actual_source_context.json';write_new(target,context)
 receipt={'status':'ACTUAL_DEV_SOURCE_CONTEXT_COMPLETED','context':evidence(target),'subject_dev_manifest_sha256':a.dev_manifest_sha256,
  'source_context':evidence(a.source_context),'completed_at_utc':datetime.now(timezone.utc).isoformat(),'finalizer_source_sha256':sha(__file__),
  'actual_asset_rows':len(allrows),'core_known_candidates_preserved':len(known),'R8_recovery_binding':recovery,'added_owned_source_or_document_members':len(members),
  'metadata_lineage_nodes_resolved':len(closure.nodes),'actual_bulk_asset_bytes_rehashed_here':False,
  'model_weights_loaded_or_retrained':False,'compliance_approved':False,'independent_gate_still_required':True}
 write_new(a.output/'completion_receipt.json',receipt);return receipt

def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__)
 for name in ('source-context','dev-bundle','dev-spec','source-project','cv-root','evaluation-spec','native400-root','native400-proof','gate-script','review-builder','output'):p.add_argument('--'+name,type=Path,required=True)
 for name in ('source-context-sha256','dev-manifest-sha256','gate-script-sha256','review-builder-sha256'):p.add_argument('--'+name,required=True)
 a=p.parse_args(argv);os.umask(0o077)
 for key,value in vars(a).items():
  if isinstance(value,Path):setattr(a,key,value.resolve())
 try:r=complete(a);print(json.dumps({'status':r['status'],'context':r['context'],'compliance_approved':False},sort_keys=True));return 0
 except (ValueError,KeyError,OSError,TypeError,json.JSONDecodeError) as exc:
  print(json.dumps({'status':'BLOCKED_ACTUAL_DEV_SOURCE_CONTEXT','reason':str(exc),'actual_context_success_claimed':False,'compliance_approved':False}));return 78

if __name__=='__main__':raise SystemExit(main())
