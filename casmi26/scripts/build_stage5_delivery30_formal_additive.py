"""Build additive audit-only adapters; never operate the remote host."""
from pathlib import Path
import ast,hashlib
O=Path('/workspace/private-autodl/stage5-operator')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
b=O/'stage5_delivery30_bridge.py';bs=sha(b)
def write(name,text):
 p=O/name;ast.parse(text)
 if p.exists():assert p.read_text()==text
 else:p.write_text(text);p.chmod(0o600)
 print(name,sha(p),p.stat().st_size)
f=O/'complete_stage5_r8_actual_dev_source_context_for_opaque_runtime4.py';assert sha(f)=='5d2e77ed0309f04f4272dd5c6ad6275c6426d8ad62d10221f80a9051d5a77597'
s=f.read_text();start=s.index(' n=read(a.native400_proof);');end=s.index(' return context,manifest,spec,rows,declared',start)
s=s[:start]+''' # The full400 remains an immutable historical execution of old e7. A new
 # metadata-only deployment bridge separately requires the actual30 CUDA/native
 # scope. No 30 result is rewritten as 400 or rebound to the old report.
 need(sha(a.delivery30_bridge_source)==BRIDGE_SHA,'frozen_delivery30_bridge_source_required')
 bridge=load_module(a.delivery30_bridge_source,BRIDGE_SHA,'stage5_actual_delivery30_bridge')
 need(a.native400_proof==a.native400_root/'native400_actual_proof.json','actual_old400_proof_path_required')
 a.actual_delivery30_bridge=bridge.build_bridge(old_dev=a.native400_root.parent/'dev-bundle',new_dev=a.dev_bundle,
  historical400_root=a.native400_root,deployment30_receipt=a.deployment30_receipt,
  deployment30_operator_sha=a.deployment30_operator_sha256)
'''+s[end:]
s=s.replace("HEX=re.compile('[0-9a-f]{64}')", "HEX=re.compile('[0-9a-f]{64}')\nBRIDGE_SHA="+repr(bs))
a=" a.output.mkdir(parents=True,exist_ok=False,mode=0o700)";assert s.count(a)==1
s=s.replace(a,a+"\n bridge_artifact=write_new(a.output/'delivery30_bridge_receipt.json',a.actual_delivery30_bridge)\n context['historical400_and_deployment30_bridge']=bridge_artifact")
a="'actual_asset_rows':len(allrows),";assert s.count(a)==1
s=s.replace(a,"'delivery30_bridge':bridge_artifact,'runtime_evidence_scope':'historical400_original_subject_plus_actual30_new_opaque_subject',\n  "+a)
s=s.replace(" for name in ('source-context-sha256','dev-manifest-sha256','gate-script-sha256','review-builder-sha256'):"," for name in ('source-context-sha256','dev-manifest-sha256','gate-script-sha256','review-builder-sha256','deployment30-operator-sha256'):")
s=s.replace("'gate-script','review-builder','output')", "'gate-script','review-builder','delivery30-bridge-source','deployment30-receipt','output')")
s=s.replace('actual completed native400 source-bound proof metadata, no model or feature payload','actual historical native400 old-subject proof metadata; separate deployment30 bridge; no model or feature payload')
write('complete_stage5_r8_actual_dev_source_context_for_deployment30.py',s)
h=O/'prepare_stage5_opaque_release_remote.py';assert sha(h)=='37ef423e3a362410c3c0e44305b0b221358e87d06a1ca6b80ee5eea70431ba4f'
s=h.read_text();s=s.replace("HEX=re.compile('[0-9a-f]{64}')","HEX=re.compile('[0-9a-f]{64}')\nBRIDGE_SHA="+repr(bs))
s=s.replace('offline400_root,native400_proof,compliance):','offline400_root,native400_proof,compliance,delivery30_bridge,delivery30_bridge_sha256):')
a="    n=read(native400_proof);r=read(report);g=read(compliance)";assert s.count(a)==1
s=s.replace(a,a+'''
    need(sha(delivery30_bridge)==delivery30_bridge_sha256,'actual_delivery30_bridge_SHA_required')
    bridge=read(delivery30_bridge)
    need(bridge.get('status')=='EXACT_OPAQUE_DELIVERY_DELTA_AND_ACTUAL_DEPLOYMENT30_VERIFIED'
        and bridge.get('bridge_source_sha256')==BRIDGE_SHA
        and bridge.get('new_dev_manifest',{}).get('sha256')==sha(manifest)
        and bridge.get('old400_subject_changed_or_relabelled') is False and bridge.get('new400_completion_claimed') is False
        and bridge.get('new_deployment30',{}).get('actual_inference_molecules')==30
        and bridge.get('new_deployment30',{}).get('subject_dev_manifest_sha256')==sha(manifest),
        'separate_actual30_new_subject_and_historical400_bridge_required')
    historical=bridge['historical_full400']
    need(historical.get('subject_dev_manifest_sha256')=='e7cd77c570b379fd0ae00ec03049d9069a243daacf75a6fd886575b36663d59e'
        and historical.get('actual_inference_molecules')==400 and historical.get('relabeled_as_new_bundle_inference') is False
        and historical.get('proof')==evidence(native400_proof) and historical.get('report')==evidence(report)
        and historical.get('probe')==evidence(replay),'exact_original_historical400_proof_bytes_required')
''')
s=s.replace("n.get('bundle_manifest_sha256')==sha(manifest),'actual_new_subject_native400_required'","n.get('bundle_manifest_sha256')==historical['subject_dev_manifest_sha256'],'actual_original_subject_native400_required'")
s=s.replace("r.get('bundle_verification',{}).get('manifest_sha256')==sha(manifest)","r.get('bundle_verification',{}).get('manifest_sha256')==historical['subject_dev_manifest_sha256']")
s=s.replace("'actual_new_subject_400_report_required'","'actual_historical_subject_400_report_required'")
s=s.replace("(a.development_bundle,a.offline400_root,a.native400_proof,a.compliance)","(a.development_bundle,a.offline400_root,a.native400_proof,a.compliance,a.delivery30_bridge,a.delivery30_bridge_sha256)")
s=s.replace("native400_proof=a.native400_proof,compliance=a.compliance)","native400_proof=a.native400_proof,compliance=a.compliance,delivery30_bridge=a.delivery30_bridge,delivery30_bridge_sha256=a.delivery30_bridge_sha256)")
s=s.replace("    write_json(a.output,value)","    if a.release_stage=='formal':extra['historical400_and_new_deployment30_bridge']=evidence(a.delivery30_bridge)\n    write_json(a.output,value)")
s=s.replace("p.add_argument('--compliance',type=Path);", "p.add_argument('--compliance',type=Path);p.add_argument('--delivery30-bridge',type=Path);p.add_argument('--delivery30-bridge-sha256');")
s=s.replace('New native400 and the stock audit remain mandatory.','Original full400, a new actual30 deployment bridge and the stock audit remain mandatory.')
write('prepare_stage5_opaque_release_after_deployment30.py',s)
f=O/'stage5_opaque_formal_close_dag_remote.py';assert sha(f)=='ef245c01d8d13948a00c9f52cb71eeeb634c13de4232494f4504217dce726a04'
s=f.read_text();s=s.replace("'stage5-r8-release-runtime-v4-native400'","'stage5-r8-opaque-deployment30-v1'")
s=s.replace('stage5-r8-formal-close-v6','stage5-r8-formal-close-v7-30')
s=s.replace("RELEASE_HELPER_SHA='37ef423e3a362410c3c0e44305b0b221358e87d06a1ca6b80ee5eea70431ba4f'", "RELEASE_HELPER_SHA="+repr(sha(O/'prepare_stage5_opaque_release_after_deployment30.py'))+"\nBRIDGE_SHA="+repr(bs)+"\nFINALIZER_SHA="+repr(sha(O/'complete_stage5_r8_actual_dev_source_context_for_deployment30.py')))
s=s.replace(" d.setdefault('compliance_assets_fragment'", " d.setdefault('delivery30_bridge_source',{'path':str(s/'runtime/operator_scripts'/(BRIDGE_SHA+'.py')),'sha256':BRIDGE_SHA})\n d.setdefault('compliance_assets_fragment'")
s=s.replace("'review_builder','gate','source_context'):","'review_builder','gate','source_context','deployment30_receipt','deployment30_operator','delivery30_bridge_source'):")
s=s.replace("'source_context',*pins,'runtime_plan'):","'source_context',*pins,'runtime_plan','deployment30_receipt','deployment30_operator','delivery30_bridge_source'):")
s=s.replace("'compliance_assets_fragment','runtime_plan'):","'compliance_assets_fragment','runtime_plan','deployment30_receipt','deployment30_operator','delivery30_bridge_source'):")
s=s.replace("'native':old/'native400','native_proof':old/'native400/native400_actual_proof.json'", "'native':Path(plan['root'])/'stage5/release/stage5-r8-release-runtime-v3/native400','native_proof':Path(plan['root'])/'stage5/release/stage5-r8-release-runtime-v3/native400/native400_actual_proof.json'")
a=" need(d.get('candidate_count')==4236694";idx=s.index(a)
s=s[:idx]+" need(d.get('delivery30_bridge_source',{}).get('sha256')==BRIDGE_SHA and d.get('finalizer',{}).get('sha256')==FINALIZER_SHA,'frozen_actual_delivery30_bridge_and_finalizer_required')\n"+s[idx:]
s=s.replace("and d.get('smoke_only') is False and d.get('gpu_lock')", "and d.get('smoke_only') is (name=='stage5-r8-opaque-deployment30-v1') and d.get('gpu_lock')")
start=s.index("  rp=Path(plan['runtime_work'])/'phase-receipts/native400.actual.json';");end=s.index("  for step_name in ('evaluate','cohort-export'):",start)
s=s[:start]+'''  rp=Path(plan['deployment30_receipt']['path']);runtime=read(rp)
  need(sha(rp)==plan['deployment30_receipt']['sha256'] and runtime.get('status')=='STAGE5_DEPLOYMENT30_REPLAY_COMPLETED'
   and runtime.get('actual_molecules')==30 and runtime.get('actual_child_exit_code')==0
   and runtime.get('actual_new400_inference_executed') is False
   and runtime.get('operator',{}).get('sha256')==plan['deployment30_operator']['sha256'],
   'actual_separate_new30_deployment_receipt_and_operator_required')
  for key in ('native_proof','report','submission','observed_subset_receipt','operator','manifest'):
   row=runtime[key];need(sha(row['path'])==row['sha256'],'actual_deployment30_bound_artifact_changed')
'''+s[end:]
a="  '--review-builder',plan['review_builder']['path'],'--review-builder-sha256',plan['review_builder']['sha256'],\n  '--output',str(p['context_work'])]";assert s.count(a)==1
s=s.replace(a,"  '--review-builder',plan['review_builder']['path'],'--review-builder-sha256',plan['review_builder']['sha256'],\n  '--delivery30-bridge-source',plan['delivery30_bridge_source']['path'],'--deployment30-receipt',plan['deployment30_receipt']['path'],\n  '--deployment30-operator-sha256',plan['deployment30_operator']['sha256'],'--output',str(p['context_work'])]")
a="  '--native400-proof',str(p['native_proof']),'--compliance',str(p['compliance']),";assert s.count(a)==1
s=s.replace(a,a+"\n  '--delivery30-bridge',str(p['context_work']/'delivery30_bridge_receipt.json'),'--delivery30-bridge-sha256',sha(p['context_work']/'delivery30_bridge_receipt.json'),")
a="p['context_work']/'completion_receipt.json',p['review_work']/'asset_review_actual.json'";assert s.count(a)==1
s=s.replace(a,"p['context_work']/'completion_receipt.json',p['context_work']/'delivery30_bridge_receipt.json',p['review_work']/'asset_review_actual.json'")
write('stage5_opaque_formal_close_after_deployment30_remote.py',s)
