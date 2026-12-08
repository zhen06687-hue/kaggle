"""Derive a bounded honest recovery receipt only from actual completed probe."""
import hashlib,json,os,time
from pathlib import Path
s=Path('/root/autodl-tmp/casmi26/stage5');probe=s/'preflight/forward-root-guard-probe-v1/actual.json';exitfile=s/'runtime/jobs/stage5-r8-root-guard-gpu-probe-v1.exit.json';output=s/'provenance/r8-wrapper-recovery/compatibility_actual.json'
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
d=json.loads(probe.read_text());e=json.loads(exitfile.read_text());assert e['status']=='SUCCEEDED' and e['exit_code']==e['child_returncode']==0
assert d['status']=='ACTUAL_CUDA_FORWARD_ROOT_GUARD_COMPATIBILITY_VERIFIED' and d['actual_cuda'] is True and d['probe_source_sha256']=='bfbb5ff16ec9db744eee9a544d98c1e7096d745d19cda7a7ea46b5907dccd8d0'
old='c3881ed8bc8fda9882e2822a6763a3084fe43b49c2ecbfaa9875b36aeda96037';new='79680a4dade1aaa963c59ab472c06dc7ec16d0aa57ab3d8b24539ca38b6414c1'
assert d['old_wrapper_sha256']==old and d['new_wrapper_sha256']==new and d['source_delta_scope_validated'] is True
assert d['source_delta']['existing_module_AST_identical_after_removing_only_guard_additions'] is True
v=d['valid_cuda_comparison'];assert v['requests']==6 and v['all_close'] is True and v['numeric_cache_used'] is False and v['raw_smiles_unchanged'] is True
assert v['max_abs_mz_difference']<=2e-6 and v['max_abs_intensity_difference']<=2e-6 and d['model_fingerprints']['old']==d['model_fingerprints']['new']
bad=d['unsupported_root'];assert bad['source']=='public_MSG4M_not_CASMI' and bad['old_backend_failed_as_expected'] is True and bad['new_iceberg_available'] is False and bad['new_reason']=='iceberg_empty_author_root' and bad['new_glacier_available'] is True
boundary=d['backend_error_boundary'];assert boundary['explicitly_injected_after_numerical_probe'] is True and boundary['valid_request_error_propagated_unchanged'] is True and boundary['numeric_inference_error_suppressed'] is False
assert d['torch_snapshot_preserved'] is True and d['old_contexts_recomputed_or_relabelled_here'] is False
r7=s/'source/stage5-source-r7.inventory.json';r8=s/'source/stage5-source-r8.inventory.json';assert sha(r7)=='926007d95323e743154e6d65ea55b08d9f5f947e5630f57ea10ddcb8a6a63265' and sha(r8)=='99ec141b7f5a88eeca12fb70a5d29e8fc33237fe39e5c29cbcc40f1e1d163935'
result={'format':'stage5-r8-wrapper-compatibility-actual-v1','created_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'old_wrapper_sha256':old,'new_wrapper_sha256':new,'source_r7_inventory_sha256':sha(r7),'source_r8_inventory_sha256':sha(r8),'actual_probe_completed':True,'supported_numeric_path_unchanged':True,'empty_author_root_is_unavailable':True,'genuine_backend_errors_propagate':True,'old_contexts_executed_under_new_wrapper':False,'binding_omits_wrapper_sha256_disclosed':True,'actual_probe':{'path':str(probe),'sha256':sha(probe)},'actual_probe_job_exit':{'path':str(exitfile),'sha256':sha(exitfile)},'actual_probe_source':{'path':str(s/'source/repo-r8/casmi26/scripts/probe_stage5_root_guard_gpu_v1.py'),'sha256':d['probe_source_sha256']},'compatibility_generator':{'path':str(Path(__file__).resolve()),'sha256':sha(__file__)},'unchanged_source_files':d['unchanged_source_files'],'checkpoint_sha256':d['checkpoint_sha256'],'scope':{'supported_numeric_claim':'unchanged numerical backend and raw valid-request path plus six real uncached CUDA comparisons; not universal bitwise replay','error_boundary':'explicit injected valid-request backend ValueError propagated unchanged; not a newly observed physical model failure','unavailable_case':'one public MSG4M 16-atom fixture, not identification of the actual CASMI failing request','old_contexts':'historical source/producer receipts remain original; new collector must independently validate exact bindings before reuse','training_or_indices_rebuilt':False,'full_CV_or_native400_or_Kaggle_success_claimed':False}}
output.parent.mkdir(parents=True,exist_ok=True,mode=0o700);assert not output.exists()
fd=os.open(output,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
with os.fdopen(fd,'w') as f:json.dump(result,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
fd=os.open(output.parent,os.O_RDONLY|os.O_DIRECTORY)
try:os.fsync(fd)
finally:os.close(fd)
print(json.dumps({'status':'ACTUAL_R8_COMPATIBILITY_RECEIPT_WRITTEN','path':str(output),'sha256':sha(output),'generator_sha256':sha(__file__),'actual_probe_sha256':sha(probe),'old_contexts_relabelled':False}))
