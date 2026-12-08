#!/usr/bin/env python3
"""Explicit real CUDA compatibility probe; no API/job/power or cache deletion."""
from __future__ import annotations
import argparse,ast,fcntl,hashlib,importlib.util,json,os,sys,time,traceback
from pathlib import Path

OLD_WRAPPER='c3881ed8bc8fda9882e2822a6763a3084fe43b49c2ecbfaa9875b36aeda96037'
NEW_WRAPPER='79680a4dade1aaa963c59ab472c06dc7ec16d0aa57ab3d8b24539ca38b6414c1'
BAD='CC[N+]1(CCCC(C1)C)CCOS(=O)(=O)O'
PUBLIC_MSG_SHA='1f8ca23530d594836a29f7b07daff3698b558135604d957d3c5d82b58ff95e5f'
UNCHANGED=(
 'src/models/stage5_iceberg_tensor.py','src/models/stage5_glacier_tensor.py',
 'src/pipeline/stage5_evaluation.py','src/inference/stage5_runtime.py',
 'src/pipeline/stage5_features.py','src/reranker/stage5_ranker.py')
VALID=['CCOC(=O)c1ccccc1','Cn1c(=O)c2c(ncn2C)n(C)c1=O',
 'OC1OC(CO)C(O)C(O)C1O','O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12',
 'Nc1ccc(Cl)cc1','CC(O)C(=O)O']

def need(v,reason):
 if not v:raise ValueError(reason)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(node):return ast.dump(node,include_attributes=False)
def _self_attr(node,name):
 return isinstance(node,ast.Attribute) and isinstance(node.value,ast.Name) and node.value.id=='self' and node.attr==name
def ast_delta(old,new):
 """Check the complete old module survives with only reviewed guard additions."""
 left,right=ast.parse(old),ast.parse(new)
 kept=[];removed=[]
 for node in right.body:
  if isinstance(node,ast.ImportFrom) and node.module=='functools' and [x.name for x in node.names]==['lru_cache']:
   removed.append('lru_cache_import');continue
  if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name in ('_iceberg_author_chemistry','iceberg_root_unavailable_reason'):
   removed.append(node.name);continue
  if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='ICEBERG_ROOT_POLICY':
   removed.append('policy_constant');continue
  if isinstance(node,ast.ClassDef) and node.name=='VerifiedForwardSimulator':
   for method in node.body:
    if not isinstance(method,ast.FunctionDef):continue
    if method.name=='__init__':
     body=[]
     for part in method.body:
      if isinstance(part,ast.Assign) and any(_self_attr(t,'_root_support_cache') or _self_attr(t,'input_validation_statistics') for t in part.targets):
       removed.append('init_guard_state');continue
      if isinstance(part,ast.If) and len(part.body)==1 and isinstance(part.body[0],ast.Assign):
       target=part.body[0].targets[0]
       if isinstance(target,ast.Subscript) and _self_attr(target.value,'provenance') and isinstance(target.slice,ast.Constant) and target.slice.value=='input_admissibility':
        removed.append('init_guard_provenance');continue
      body.append(part)
     method.body=body
    if method.name=='predict_batch':
     for loop in method.body:
      if not isinstance(loop,ast.For):continue
      body=[]
      for part in loop.body:
       if isinstance(part,ast.If) and isinstance(part.test,ast.BoolOp) and 'self._root_support_cache' in ast.unparse(part):
        removed.append('predict_guard_only');continue
       body.append(part)
      loop.body=body
  kept.append(node)
 right.body=kept
 need(dump(left)==dump(right),'source_delta_contains_changes_outside_reviewed_root_guard')
 need(removed.count('predict_guard_only')==1 and removed.count('init_guard_state')==2 and removed.count('init_guard_provenance')==1,'exact_guard_addition_shape_required')
 return {'existing_module_AST_identical_after_removing_only_guard_additions':True,'guard_additions':removed}
def load_old(path):
 s=importlib.util.spec_from_file_location('_stage5_original_forward_guard_gpu_probe',path)
 m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m);return m
def make_requests(module,smiles):
 from rdkit import Chem
 from rdkit.Chem.Descriptors import ExactMolWt
 return [module.ForwardRequest('public-fixture-'+str(i),s,'[M+H]+',15.+i*7,
  ExactMolWt(Chem.MolFromSmiles(s))+1.00727647,'QTOF') for i,s in enumerate(smiles)]
def snapshot(torch):return {'version':torch.__version__,'cuda':torch.version.cuda,'module':str(Path(torch.__file__).resolve()),'extension':str(Path(torch._C.__file__).resolve())}
def timed(torch,call):
 torch.cuda.synchronize();a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
 a.record();start=time.monotonic();result=call();b.record();torch.cuda.synchronize()
 return result,{'wall_seconds':time.monotonic()-start,'cuda_event_milliseconds':a.elapsed_time(b)}
def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ('old-project-root','new-project-root','forward-config','output','gpu-lock'):
  p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--dependency-root',type=Path);p.add_argument('--expected-python',choices=('3.12','3.13'),required=True)
 a=p.parse_args();os.umask(0o077)
 need(sys.version.split('.')[0:2]==a.expected_python.split('.'),'actual_requested_Python_required')
 need(not a.output.exists(),'fresh_probe_output_required')
 oldpath=a.old_project_root/'src/models/forward_sim_wrapper.py';newpath=a.new_project_root/'src/models/forward_sim_wrapper.py'
 need(sha(oldpath)==OLD_WRAPPER and sha(newpath)==NEW_WRAPPER,'actual_old_and_new_wrapper_SHA_required')
 delta=ast_delta(oldpath.read_text(),newpath.read_text())
 unchanged={}
 for name in UNCHANGED:
  need(sha(a.old_project_root/name)==sha(a.new_project_root/name),'numeric_adapter_core_or_driver_changed')
  unchanged[name]=sha(a.new_project_root/name)
 if a.dependency_root:sys.path.insert(0,str(a.dependency_root.resolve()))
 sys.path.insert(0,str(a.new_project_root.resolve()))
 import numpy as np
 import torch
 from rdkit import Chem
 from src.models import forward_sim_wrapper as new
 need(Path(new.__file__).resolve()==newpath.resolve() and sha(new.__file__)==NEW_WRAPPER,'wrong_active_wrapper')
 old=load_old(oldpath)
 config=json.loads(a.forward_config.read_text());root=a.forward_config.resolve().parent
 def resolved(value):
  q=(root/value).resolve();need(q.is_relative_to(root),'forward_path_outside_root');return q
 source=resolved(config['source_root']);need(new.source_tree_sha256(source)==new.SOURCE_TREE_SHA256,'author_source_changed')
 checkpoints={ch:{role:resolved(path) for role,path in item['checkpoints'].items()} for ch,item in config['models'].items()}
 need(set(checkpoints)=={'iceberg','glacier'},'actual_both_models_required')
 lock=a.gpu_lock.open('a')
 try:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  need(torch.cuda.is_available(),'actual_CUDA_required');torch.cuda.set_device(0)
  baseline=snapshot(torch);torch.cuda.reset_peak_memory_stats()
  sims={name:{} for name in ('old','new')}
  for tag,module in (('old',old),('new',new)):
   for channel in ('iceberg','glacier'):
    item=config['models'][channel]
    sims[tag][channel]=module.VerifiedForwardSimulator(item['release'],checkpoints[channel],source,
      device='cuda:0',batch_size=64,cache_dir=None,memory_cache_size=0,implementation=item.get('implementation','tensor'))
  fingerprints={tag:{channel:s.fingerprint for channel,s in row.items()} for tag,row in sims.items()}
  need(fingerprints['old']==fingerprints['new'],'valid_domain_numeric_fingerprint_changed')
  old_valid=make_requests(old,VALID);new_valid=make_requests(new,VALID)
  original,old_time=timed(torch,lambda:sims['old']['iceberg'].predict_batch(old_valid))
  old_bad=make_requests(old,[BAD])[0]
  try:sims['old']['iceberg'].predict_batch([old_bad])
  except ValueError as exc:
   frames=traceback.extract_tb(exc.__traceback__)
   need(str(exc)=='need at least one array to concatenate' and any(f.name=='dgl_featurize' for f in frames),'old_bad_failed_for_wrong_reason')
   old_bad_failure={'class':type(exc).__name__,'message':str(exc),'author_empty_node_featurizer_in_traceback':True}
  else:raise ValueError('public_empty_author_root_did_not_reproduce_original_failure')
  bad=make_requests(new,[BAD])[0]
  updated,new_time=timed(torch,lambda:sims['new']['iceberg'].predict_batch([bad,*new_valid]))
  need(not updated[0].available and updated[0].reason=='iceberg_empty_author_root' and updated[0].mz.size==0,'new_bad_root_was_not_explicitly_unavailable')
  errors=[]
  for before,after in zip(original,updated[1:]):
   need(before.available and after.available and len(before.mz)>0 and len(after.mz)>0,'real_valid_ICEBERG_predictions_required')
   need(before.mz.shape==after.mz.shape and np.allclose(before.mz,after.mz,atol=2e-6,rtol=2e-5) and np.allclose(before.intensity,after.intensity,atol=2e-6,rtol=2e-5),'valid_request_GPU_spectrum_changed')
   errors.append({'mz':float(np.max(np.abs(before.mz-after.mz))),'intensity':float(np.max(np.abs(before.intensity-after.intensity)))})
  glacier,glacier_time=timed(torch,lambda:sims['new']['glacier'].predict_batch([bad,*new_valid]))
  need(len(glacier)==7 and all(row.available for row in glacier),'GLACIER_raw_input_path_not_preserved')
  need(all(len(row.mz)>0 and np.isfinite(row.intensity).all() for row in glacier[1:]),'six_real_GLACIER_controls_required')
  backend=sims['new']['iceberg']._backend;real_method=backend.predict_batch
  def injected_failure(requests):raise ValueError('EXPLICIT_PROBE_BACKEND_ERROR_MUST_PROPAGATE')
  backend.predict_batch=injected_failure
  try:
   try:sims['new']['iceberg'].predict_batch([new_valid[0]])
   except ValueError as exc:need(str(exc)=='EXPLICIT_PROBE_BACKEND_ERROR_MUST_PROPAGATE','backend_error_was_changed')
   else:raise ValueError('genuine_backend_error_was_swallowed')
  finally:backend.predict_batch=real_method
  chem=new._iceberg_author_chemistry(str(source.resolve()));raw=Chem.MolFromSmiles(BAD)
  author_root=chem.smiles_from_inchi(chem.inchi_from_smiles(chem.rm_stereo(BAD)))
  need(raw.GetNumAtoms()==16 and author_root=='' and Chem.MolFromSmiles(author_root).GetNumAtoms()==0,'actual_public_fixture_root_not_empty')
  verified={channel:new.verify_checkpoints(config['models'][channel]['release'],paths) for channel,paths in checkpoints.items()}
  weights={'iceberg_gen':verified['iceberg']['gen']['sha256'],'iceberg_inten':verified['iceberg']['inten']['sha256'],'glacier_joint':verified['glacier']['joint']['sha256']}
  need(snapshot(torch)==baseline,'system_Torch_changed')
  import rdkit
  need(rdkit.__version__=='2026.03.3','exact_reviewed_RDKit_required')
  report={'format':'casmi26-stage5-forward-root-admissibility-probe-v1','status':'ACTUAL_CUDA_FORWARD_ROOT_GUARD_COMPATIBILITY_VERIFIED',
   'probe_source_sha256':sha(__file__),'old_wrapper_sha256':OLD_WRAPPER,'new_wrapper_sha256':NEW_WRAPPER,
   'actual_python':sys.version,'rdkit_version':rdkit.__version__,'numpy_version':np.__version__,'actual_cuda':True,'gpu_name':torch.cuda.get_device_name(0),'torch_snapshot':baseline,'torch_snapshot_preserved':True,'package_installation_performed':False,
   'unchanged_source_files':unchanged,'source_commit':new.SOURCE_COMMIT,'source_tree_sha256':new.SOURCE_TREE_SHA256,'source_license_sha256':new.SOURCE_LICENSE_SHA256,
   'checkpoint_sha256':weights,'model_fingerprints':fingerprints,'source_delta_scope_validated':True,'source_delta':delta,
   'valid_cuda_comparison':{'channel':'iceberg','requests':6,'all_close':True,'raw_smiles_unchanged':True,'numeric_cache_used':False,'max_abs_mz_difference':max(x['mz'] for x in errors),'max_abs_intensity_difference':max(x['intensity'] for x in errors)},
   'unsupported_root':{'source':'public_MSG4M_not_CASMI','public_source_sha256':PUBLIC_MSG_SHA,'public_source_line':46779,'smiles':BAD,'raw_atoms':16,'author_root_atoms':0,'old_backend_failed_as_expected':True,'old_backend_exception':old_bad_failure,'new_iceberg_available':False,'new_reason':updated[0].reason,'new_glacier_available':glacier[0].available},
   'backend_error_boundary':{'explicitly_injected_after_numerical_probe':True,'valid_request_error_propagated_unchanged':True,'injected_error_is_a_boundary_test_not_a_model_failure':True,'numeric_inference_error_suppressed':False},
   'real_forward_channels':['iceberg','glacier'],'new_glacier_real_valid_requests':6,'new_guard_statistics':dict(sims['new']['iceberg'].input_validation_statistics),
   'timing':{'old_iceberg':old_time,'new_iceberg':new_time,'new_glacier':glacier_time},'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved(),
   'old_contexts_recomputed_or_relabelled_here':False,'full_CV_or_400_or_Kaggle_completed':False}
  a.output.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
  with a.output.open('x') as f:json.dump(report,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
  os.chmod(a.output,0o600)
  print(json.dumps({'status':report['status'],'output':str(a.output),'output_sha256':sha(a.output),'actual_cuda':True,'valid_parity_requests':6,'new_bad_root_explicitly_unavailable':True}))
 finally:lock.close()
if __name__=='__main__':main()
