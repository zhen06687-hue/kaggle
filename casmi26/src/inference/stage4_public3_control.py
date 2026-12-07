#!/usr/bin/env python3
"""Reusable v2 controller: true public3 +397 declared fallbacks; hidden original full inference."""
from pathlib import Path
import argparse, contextlib, csv, hashlib, importlib.util, io, json, math, os, re, subprocess, sys, uuid
sys.dont_write_bytecode=True
PROJECT=Path(__file__).resolve().parents[2]
SOURCE_SHA='67007f7b32d98e4a1ad25733898ef8a6cd16528c44d87fa0819792b660b01ce6'
FORMAT='casmi26-stage4-public3-code-submit-v1'
MANIFEST_SHA='79fb63cd0cfd99add99af9e4623b9a60b4f5471ef7506b6b4032fa25f68c87ab'
KERNEL_ID=150187576;BASE_CODE_SHA='71dd990c89ac92803916742b2ddd57ced55a32bd8cfd4b7255bd256836075e1a'
SAMPLE_CSV='stage4_public3/submission.csv';SAMPLE_REPORT='stage4_public3/stage4_offline_inference_report.json'
SAMPLE_TEST='stage4_public3/test_first3.parquet'

def need(ok,category):
    if not ok:raise RuntimeError(category)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path,name,pin):
    need(Path(path).is_file() and not Path(path).is_symlink() and sha(path)==pin,'pinned_public3_control_source_required')
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
S=load(PROJECT/'scripts/submit_stage4_kaggle.py','_public3_original_source670',SOURCE_SHA)
P=S.P

def independent_csv_validation(csv_path,test_path,*,expected_molecules,python,project,private_dir):
    """The original isolated Py313/RDKit validator with an explicit true 3/400 count."""
    need(type(expected_molecules) is int and expected_molecules in (3,400),'explicit_true_validation_count_required')
    python=Path(python)
    need(python.is_absolute() and '..' not in python.parts,'absolute_validator_interpreter_required')
    P.regular(python.resolve(strict=True))
    need(S.VALIDATOR_PROGRAM.count('assert len(ids)==400')==1,'original_validator_count_hook_changed')
    program=S.VALIDATOR_PROGRAM.replace('assert len(ids)==400','assert len(ids)==int(sys.argv[4])')
    environment={k:v for k,v in os.environ.items() if not k.startswith(('KAGGLE_','AUTODL_'))}
    result=subprocess.run([str(python),'-I','-B','-c',program,str(project),str(test_path),str(csv_path),str(expected_molecules)],
        env=environment,capture_output=True,text=True,timeout=600)
    P.write_json(Path(private_dir)/'independent_validator_private.json',
        {'at_utc':S.now(),'expected_molecules':expected_molecules,'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr})
    need(result.returncode==0,'independent_python313_rdkit_actual_count_csv_validation_failed')
    value=json.loads(result.stdout)
    need(value.get('independent_controller_validation') is True and value.get('rdkit_version')=='2026.03.3'
         and str(value.get('python_version','')).startswith('3.13.') and value.get('molecules')==expected_molecules,
         'independent_validator_runtime_or_actual_count_invalid')
    return value

def inspect_release(manifest_path,notebook_path,inventory,gen,gen_sha,project,context_source_sha,provider_policy_sha):
    manifest_path=P.regular(manifest_path,owner_only=True);manifest=P.read_json(manifest_path)
    need(sha(manifest_path)==MANIFEST_SHA and manifest.get('format')=='casmi26-stage4-loose-offline-v1'
         and manifest.get('manifest_version')==2 and manifest.get('python_target')=='3.13'
         and manifest.get('model_scope')=='5fold_ensemble' and manifest.get('formal_training_and_cv_verified') is True
         and manifest.get('torch_provider')=='system_cuda' and manifest.get('cuda_required') is True
         and manifest.get('candidate_rows')==4230315,'original_source12_fivefold_release_required')
    table={r['path']:(r['size_bytes'],r['sha256']) for r in manifest['files']}
    need(len(table)==len(manifest['files']) and inventory['dataset_ref']==S.DATASET
         and inventory['bundle_manifest_sha256']==MANIFEST_SHA
         and {r['path']:(r['size_bytes'],r['sha256']) for r in inventory['assets']}=={
             **table,'stage4_bundle_manifest.json':(manifest_path.stat().st_size,MANIFEST_SHA)},'same123_dataset_inventory_required')
    for name in S.SOURCE_CHECKS:need(sha(Path(project)/name)==table[name][1],'sealed_inference_source_changed')
    notebook=P.read_json(notebook_path);expected=gen.stage4_smoke_notebook(MANIFEST_SHA)
    need(notebook.get('metadata',{}).get('gpu') is True and S.code_sha(notebook)==S.code_sha(expected),'exact_public3_hidden_full_notebook_required')
    for cell in notebook['cells']:
        if cell.get('cell_type')=='code':cell.update(source=''.join(cell['source']) if isinstance(cell['source'],list) else cell['source'],outputs=[],execution_count=None)
    binding={'manifest_sha256':MANIFEST_SHA,'code_sha256':S.code_sha(notebook),'notebook_file_sha256':sha(notebook_path),
             'release_inventory_sha256':P.binding(inventory),'public3_generator_sha256':gen_sha,
             'public3_control_source_sha256':sha(__file__),'original_controller_source_sha256':SOURCE_SHA,
             'provider_policy_sha256':provider_policy_sha,'private_context_source_sha256':context_source_sha,
             'public3_policy':'exact_public_hash_and_empty_rerun_else_original_full','public_trial_actual':3,'public_trial_fallback':397}
    return manifest,notebook,binding

def estimated_whole400(report):
    timing=report.get('timing_estimate',{})
    fixed=timing.get('fixed_startup_seconds');mean=timing.get('sample_mean_seconds_per_molecule')
    whole=report.get('whole_notebook_elapsed_seconds');worker=report.get('whole_worker_elapsed_seconds')
    overhead=timing.get('notebook_overhead_seconds');worker_fixed=timing.get('worker_fixed_startup_seconds')
    estimate=timing.get('projected_400_whole_notebook_seconds');loop=timing.get('sample_loop_seconds')
    reported_estimate=timing.get('projected_400_seconds')
    for value in (fixed,mean,whole,worker,overhead,worker_fixed,estimate,loop,reported_estimate):need(type(value) in (int,float) and math.isfinite(value) and value>=0,'finite_actual_smoke_timing_components_required')
    need(whole>=worker and timing.get('projection_is_unverified') is True,'honest_whole_notebook_estimate_scope_required')
    need(math.isclose(overhead,whole-worker,rel_tol=1e-8,abs_tol=1e-6)
         and math.isclose(fixed,worker_fixed+overhead,rel_tol=1e-8,abs_tol=1e-6)
         and math.isclose(mean,loop/3,rel_tol=1e-8,abs_tol=1e-6)
         and math.isclose(estimate,fixed+400*mean,rel_tol=1e-8,abs_tol=1e-6)
         and math.isclose(reported_estimate,estimate,rel_tol=1e-8,abs_tol=1e-6),
         'whole400_estimate_must_include_measured_bootstrap_and_three_query_mean')
    return estimate

def validate_environment(report,manifest):
    env=report.get('execution_environment',{})
    need(report.get('actual_cuda_scoring_verified') is True and report.get('production_cv_blacklist_loaded') is False
         and all(env.get(k) is True for k in ('fresh_python_process','cuda_available','system_cuda_torch_preserved','native_cuda_probe_passed'))
         and env.get('python_target_executed')=='3.13' and env.get('torch_provider')=='system_cuda'
         and env.get('cpu_only_torch') is False and env.get('inference_device')=='cuda','real_py313_system_cuda_required')
    contract=report.get('feature_contract',{})
    need(contract.get('schema_version')==S.FEATURE_SCHEMA_VERSION
         and contract.get('schema_sha256')==manifest['feature_schema_sha256']
         and contract.get('source_membership_policy_sha256')==manifest['source_membership_policy_sha256'],
         'original_feature_schema_and_membership_policy_required')
    names=env.get('gpu_names');probed=env.get('native_cuda_devices_probed')
    need(type(env.get('cuda_device_count')) is int and env['cuda_device_count']>=2
         and isinstance(names,list) and len(names)==env['cuda_device_count']
         and all(isinstance(n,str) and re.search(r'(?:^|\W)T4(?:$|\W)',n) for n in names[:2])
         and isinstance(probed,list) and all(type(x) is int for x in probed) and {0,1}<=set(probed),
         'actual_two_t4_probes_required')
    need({'torch','rdkit','lightgbm','numpy','polars','pyarrow','numba','llvmlite','PIL','scipy'}<=set(env.get('module_origins_verified',{}))
         and all(v is True for v in env['module_origins_verified'].values()),'runtime_module_origins_required')
    network=report.get('network_guard',{})
    need(network.get('python_ip_network_blocked') is True and network.get('platform_internet_off_independently_required') is True,'offline_worker_required')
    proof=report.get('bundle_verification',{})
    need(proof.get('verified') is True and proof.get('format')==manifest['format'] and proof.get('manifest_sha256')==MANIFEST_SHA
         and proof.get('candidate_rows')==4230315 and proof.get('asset_files')==len(manifest['files'])
         and proof.get('model_scope')=='5fold_ensemble' and proof.get('verification_asset_bytes_copied')==0
         and proof.get('same_process_verifier_required') is True,'actual_original_bundle_execution_required')

def validate_smoke(report,csv_path,manifest,binding,independent,sample,sample_csv,sample_test,sample_check,gen,public_test_path):
    for value,count in ((report.get('test_molecules'),400),(report.get('actual_inference_molecules'),3),
        (report.get('fallback_molecules'),397),(sample.get('test_molecules'),3),
        (sample.get('actual_inference_molecules'),3),(sample.get('fallback_molecules'),0)):
        need(type(value) is int and value==count,'actual_integer_smoke_and_sample_counts_required')
    need(report.get('status')=='STAGE4_PUBLIC3_SMOKE_COMPLETED' and report.get('model_scope')=='5fold_ensemble'
         and report.get('test_molecules')==400 and report.get('actual_inference_molecules')==3
         and report.get('fallback_molecules')==397 and report.get('all_current_test_molecules_inferred') is False
         and report.get('public_commit_shortcut_used') is True and report.get('native_hidden_or_full400_success_claimed') is False,
         'honest_public3_and397_report_required')
    need(report.get('kaggle_submitted') is False and sample.get('kaggle_submitted') is False
         and sample.get('model_scope')=='5fold_ensemble','actual_unsubmitted_full_fivefold_sample_required')
    need(report.get('actual_test_sha256')==binding['test_sha256']==S.PUBLIC_TEST_SHA
         and report.get('submission_sha256')==S.sha(csv_path),'actual_public_input_and_csv_sha_required')
    policy=report.get('smoke_policy',{})
    need(policy.get('format')=='casmi26-public3-exact-placeholder-doublelock-v1'
         and policy.get('public_test_sha256')==policy.get('actual_test_sha256')==S.PUBLIC_TEST_SHA
         and policy.get('competition_rerun_environment_is_nonempty') is False
         and policy.get('doublelock_environment_empty') is True and policy.get('doublelock_public_hash_matched') is True
         and policy.get('hidden_full_inference_enforced') is True,'actual_doublelock_public_mode_required')
    need(report.get('smoke_worker_sha256')==hashlib.sha256(gen.smoke_worker_source().encode()).hexdigest(),'executed_exact_smoke_worker_required')
    for check,count in ((report['submission_validation'],400),(independent,400),(sample['submission_validation'],3),(sample_check,3)):
        need(check.get('assertions_count')==10 and check.get('all_passed') is True and check.get('molecules')==count
             and set(check.get('assertions',{}))==S.ASSERTIONS and all(v is True for v in check['assertions'].values()),'ten_true_format_checks_required')
    for check in (independent,sample_check):need(check.get('independent_controller_validation') is True and check.get('rdkit_version')=='2026.03.3'
         and check.get('python_version','').startswith('3.13.'),'independent_py313_official_rdkit_required')
    need(independent.get('actual_test_sha256')==S.PUBLIC_TEST_SHA and independent.get('submission_sha256')==S.sha(csv_path)
         and sample_check.get('actual_test_sha256')==S.sha(sample_test)
         and sample_check.get('submission_sha256')==S.sha(sample_csv),'independent_input_and_csv_hash_binding_required')
    validate_environment(sample,manifest);validate_environment(report,manifest)
    need(sample.get('status')=='STAGE4_FULL_INFERENCE_COMPLETED' and sample.get('actual_inference_molecules')==sample.get('test_molecules')==3
         and sample.get('fallback_molecules')==0 and sample.get('all_current_test_molecules_inferred') is True
         and sample.get('public_commit_shortcut_used') is False and sample.get('actual_test_sha256')==S.sha(sample_test)
         and sample.get('submission_sha256')==S.sha(sample_csv),'raw_true_three_query_inference_required')
    for field,name,path in (('sample_report',SAMPLE_REPORT,None),('sample_submission',SAMPLE_CSV,sample_csv),('sample_test',SAMPLE_TEST,sample_test)):
        proof=report.get(field,{})
        need(proof.get('path')==name and (path is None or proof.get('sha256')==S.sha(path)),'same_raw_sample_artifacts_required')
    import polars as pl
    full=pl.read_parquet(public_test_path);expected_ids=gen.select_inference_ids(full['molecule_id'].unique(maintain_order=True).to_list(),True)
    subset=pl.read_parquet(sample_test)
    need(subset.equals(full.filter(pl.col('molecule_id').is_in(expected_ids))) and report.get('sample_molecule_ids')==expected_ids,
         'actual_first_three_public_queries_required')
    with Path(csv_path).open(newline='') as f:rows=list(csv.DictReader(f))
    with Path(sample_csv).open(newline='') as f:real={r['molecule_id']:r['smiles'] for r in csv.DictReader(f)}
    need(set(real)==set(map(str,expected_ids)) and len(rows)==400
         and all(r['smiles']==real[r['molecule_id']] if r['molecule_id'] in real else r['smiles']=='CCO' for r in rows),
         'three_true_predictions_and397_declared_fallback_rows_required')
    whole=report.get('whole_notebook_elapsed_seconds')
    elapsed=report.get('elapsed_seconds')
    need(type(whole) in (int,float) and math.isfinite(whole) and 0<=whole<32400
         and type(elapsed) in (int,float) and math.isfinite(elapsed) and 0<=elapsed<=whole
         and report.get('whole_notebook_budget_seconds')==32400,'actual_notebook_nine_hour_budget_required')
    projection=estimated_whole400(report)
    raw_loop=sample.get('inference_loop_elapsed_seconds');timing=report['timing_estimate']
    need(type(raw_loop) in (int,float) and math.isfinite(raw_loop) and raw_loop>=0
         and math.isclose(timing['sample_loop_seconds'],raw_loop,rel_tol=1e-8,abs_tol=1e-6)
         and timing['worker_fixed_startup_seconds']+raw_loop<=report['whole_worker_elapsed_seconds']+1e-6,
         'whole400_estimate_must_use_actual_raw_three_query_timing')
    return {'public_smoke_actual_inference_molecules':3,'public_smoke_fallback_molecules':397,'test_molecules':400,
        'actual_inference_molecules':3,'fallback_molecules':397,'assertions_count':10,'independent_csv_assertions_count':10,
        'sample_independent_csv_assertions_count':10,'whole_notebook_elapsed_seconds':whole,
        'projected_whole400_seconds':projection,'projection_is_unverified':True,'hidden_full_inference_policy_verified':True,
        'hidden400_execution_claimed':False,'original_full400_autodl_archive_is_separate':True}

class OfficialBackend(S.OfficialBackend):
    def push(self,notebook,*,kernel_ref,dataset_ref,dataset_version,timeout):
        from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
        from kagglesdk.kernels.types.kernels_enums import KernelExecutionType
        self._owner();need(kernel_ref==S.KERNEL and dataset_ref==S.DATASET,'only_existing_public3_stage4_resources_allowed')
        req=ApiSaveKernelRequest();req.slug=kernel_ref;req.new_title='CASMI26 Stage4 Public3 Hidden Full GPU'
        req.text=json.dumps(notebook);req.language='python';req.kernel_type='notebook';req.is_private=True
        req.enable_gpu=True;req.enable_tpu=False;req.enable_internet=False
        req.dataset_data_sources=[dataset_ref+'/'+str(P.positive_id(dataset_version))]
        req.competition_data_sources=[S.COMPETITION];req.kernel_data_sources=[];req.model_data_sources=[]
        req.machine_shape='NvidiaTeslaT4';req.session_timeout_seconds=timeout
        req.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL
        P.write_json(self.work_dir/'actual_save_request_before_call_private.json',{
            'request':req.to_dict(ignore_defaults=False),'kernel_execution_type_numeric':req.kernel_execution_type.value,
            'code_sha256':S.code_sha(notebook),'native_call_retried':False})
        with self._native_client() as client:response=client.kernels.kernels_api_client.save_kernel(req)
        P.write_json(self.work_dir/'actual_push_response_private.json',response.to_dict(ignore_defaults=False))
        need(not response.error and not response.invalid_dataset_sources and not response.invalid_competition_sources
             and not response.invalid_kernel_sources and not response.invalid_model_sources and not response.invalid_tags,
             'native_public3_append_rejected')
        return {'ref':S.canonical_kernel(response.ref,response.url),'version':P.positive_id(response.version_number),
                'kernel_id':P.positive_id(response.kernel_id)}
    def download_outputs(self,ref,version,destination):
        from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
        owner,slug=S.canonical_kernel(ref).split('/');destination=P.private_dir(destination)
        need(not any(destination.iterdir()),'fresh_public3_output_staging_required')
        wanted={'submission.csv',S.REPORT,SAMPLE_CSV,SAMPLE_REPORT,SAMPLE_TEST};selected={};token=None;seen=set();pages=[]
        for _ in range(101):
            req=ApiListKernelSessionOutputRequest();req.user_name=owner;req.kernel_slug=slug;req.version_label='v'+str(P.positive_id(version));req.page_size=100;req.page_token=token
            with self._native_client() as client:page=client.kernels.kernels_api_client.list_kernel_session_output(req)
            pages.append(page.to_dict(ignore_defaults=False))
            for row in page.files or []:
                if row.file_name in wanted:need(row.file_name not in selected,'duplicate_public3_artifact');selected[row.file_name]=row.url
            token=page.next_page_token
            if not token:break
            need(token not in seen,'public3_output_listing_stalled');seen.add(token)
        P.write_json(self.work_dir/'actual_public3_output_listing_private.json',{'pages':pages})
        need(set(selected)==wanted,'all_five_true_smoke_output_artifacts_required')
        for name,url in selected.items():
            target=destination/name;target.parent.mkdir(parents=True,exist_ok=True,mode=0o700);self._download_output(url,target)
        return {'downloaded_files':5,'files':sorted(wanted)}

class SmokeController(S.Controller):
    def __init__(self,work_dir,*,publisher,manifest_path,notebook_path,gen,gen_sha,project,test_path,validator_python,context_source_sha,provider_policy_sha,backend=None,session_timeout_seconds=7200):
        self.work_dir=Path(work_dir);self.publisher=publisher;self.backend=backend;self.project=Path(project);self.gen=gen;self.gen_sha=gen_sha
        self.manifest_path,self.notebook_path=Path(manifest_path),Path(notebook_path)
        self.manifest,self.notebook,self.binding=inspect_release(self.manifest_path,self.notebook_path,publisher.manifest,gen,gen_sha,self.project,context_source_sha,provider_policy_sha)
        self.test_path=Path(test_path);self.validator_python=Path(validator_python);self.validator=None
        need(sha(self.test_path)==S.PUBLIC_TEST_SHA and type(session_timeout_seconds) is int and 60<=session_timeout_seconds<=32400,'same_public_input_and_runtime_budget_required')
        self.timeout=session_timeout_seconds;self.binding.update(test_sha256=S.PUBLIC_TEST_SHA,kernel_ref=S.KERNEL,dataset_ref=S.DATASET,
            competition=S.COMPETITION,session_timeout_seconds=self.timeout,expected_base_version=1)
        self.binding_sha=P.binding(self.binding);self.journal=self.work_dir/'controller.json'
    def _load(self):
        if not self.journal.exists():return {'format':FORMAT,'binding_sha256':self.binding_sha,'created_at_utc':S.now()}
        state=P.read_json(self.journal);need(state.get('format')==FORMAT and state.get('binding_sha256')==self.binding_sha,'public3_controller_binding_mismatch');return state
    def plan(self):return {'status':'OFFLINE_PUBLIC3_V2_PLAN','kernel_id':KERNEL_ID,'expected_base_version':1,'expected_kernel_version':2,
        'dataset_version':1,'manifest_sha256':MANIFEST_SHA,'code_sha256':self.binding['code_sha256'],'generator_sha256':self.gen_sha,
        'public_actual':3,'public_fallback':397,'hidden_policy':'all_current_molecules_original_full_inference','network_executed':False}
    def push(self):
        if not self._load().get('push'):
            base=self.backend.latest_kernel(S.KERNEL)
            need(base is not None and base.get('kernel_id')==KERNEL_ID and base.get('version')==1
                 and base.get('ref')==S.KERNEL and base.get('code_sha256')==BASE_CODE_SHA
                 and base.get('is_private') is True and base.get('enable_gpu') is True and base.get('enable_internet') is False,
                 'only_actual_original_kernel150187576_v1_append_allowed')
        return super().push()
    def _kernel_matches(self,info,version,dataset_version,kernel_id=None):
        if not (isinstance(info,dict) and info.get('datasets')==[S.DATASET]):return super()._kernel_matches(info,version,dataset_version,kernel_id)
        need(type(version) is int and type(dataset_version) is int and version==2 and dataset_version==1
             and info.get('kernel_id')==KERNEL_ID and kernel_id in (None,KERNEL_ID),'only_this_public3_v2_unversioned_get_projection_allowed')
        need(self._dataset(1)==1,'original_exact_dataset_v1_reconciliation_required')
        state=self._load();accepted=P.read_json(self.work_dir/'actual_push_response_private.json')
        need(state.get('push',{}).get('kernel_id')==KERNEL_ID and state['push'].get('kernel_version')==2
             and accepted.get('kernelId')==KERNEL_ID and accepted.get('versionNumber')==2 and accepted.get('error') is None
             and all(accepted.get(k)==[] for k in ('invalidDatasetSources','invalidCompetitionSources','invalidKernelSources','invalidModelSources','invalidTags')),
             'actual_accepted_append_v2_response_required')
        S.require(S.canonical_kernel(info.get('ref'))==S.KERNEL and P.positive_id(info.get('version'))==version
            and P.positive_id(info.get('kernel_id'))>0 and (kernel_id is None or info['kernel_id']==kernel_id)
            and info.get('is_private') is True and info.get('enable_gpu') is True and info.get('enable_internet') is False
            and info.get('competitions')==[S.COMPETITION] and info.get('kernels')==[] and info.get('models')==[]
            and info.get('code_sha256')==self.binding['code_sha256'],'exact_private_gpu_offline_kernel_version_mismatch')
        P.write_json(self.work_dir/'actual_v2_unversioned_get_evidence_private.json',{'raw_datasets':info['datasets'],
            'get_version_field_exposed':False,'get_version_pin_claimed':False,'requested_source_reconstructed':S.DATASET+'/1',
            'request_fact_source':'executed_pinned_public3_control_and_original670_native_backend_not_wire_capture',
            'kernel_id':KERNEL_ID,'version':2,'live_dataset_version':1,'runtime_content_attestation_still_required':True})
    def verify(self):
        with self._operation():
            state=self._load();version=self._complete(state)
            if state.get('verification'):self._files_unchanged(state);return self.public_state(state)
            staging=P.private_dir(self.work_dir/'download-attempts'/uuid.uuid4().hex);downloaded=self.backend.download_outputs(S.KERNEL,version,staging)
            wanted={'submission.csv',S.REPORT,SAMPLE_CSV,SAMPLE_REPORT,SAMPLE_TEST}
            need(downloaded.get('downloaded_files')==5 and downloaded.get('files')==sorted(wanted)
                 and {p.relative_to(staging).as_posix() for p in staging.rglob('*') if p.is_file()}==wanted
                 and {p.relative_to(staging).as_posix() for p in staging.rglob('*') if p.is_dir()}=={'stage4_public3'}
                 and all(not p.is_symlink() for p in staging.rglob('*')),'exact_five_owned_smoke_artifacts_required')
            for name in wanted:
                path=P.regular(staging/name);need(path.stat().st_uid==os.geteuid(),'owned_downloaded_smoke_artifact_required');path.chmod(0o600)
            initial={name:S.sha(P.regular(staging/name,owner_only=True)) for name in wanted}
            need(S.sha(self.test_path)==self.binding['test_sha256'],'validation_public_test_input_changed')
            for name in S.SOURCE_CHECKS:
                need(S.sha(self.project/name)==next(r['sha256'] for r in self.manifest['files'] if r['path']==name),'validation_sealed_source_changed')
            report=P.read_json(staging/S.REPORT);sample=P.read_json(staging/SAMPLE_REPORT)
            need(report['sample_report']['sha256']==S.sha(staging/SAMPLE_REPORT),'raw_three_report_sha_required')
            independent=independent_csv_validation(staging/'submission.csv',self.test_path,expected_molecules=400,python=self.validator_python,project=self.project,private_dir=self.work_dir/'validation400')
            sample_check=independent_csv_validation(staging/SAMPLE_CSV,staging/SAMPLE_TEST,expected_molecules=3,python=self.validator_python,project=self.project,private_dir=self.work_dir/'validation3')
            validation=validate_smoke(report,staging/'submission.csv',self.manifest,self.binding,independent,sample,staging/SAMPLE_CSV,staging/SAMPLE_TEST,sample_check,self.gen,self.test_path)
            self._complete(state)
            need(all(S.sha(staging/name)==pin for name,pin in initial.items())
                 and S.sha(self.test_path)==self.binding['test_sha256'],'validated_smoke_output_or_input_snapshot_changed')
            for name in S.SOURCE_CHECKS:
                need(S.sha(self.project/name)==next(r['sha256'] for r in self.manifest['files'] if r['path']==name),'validated_sealed_source_snapshot_changed')
            destination=self.work_dir/('output-v'+str(version));need(not destination.exists(),'public3_output_version_already_exists')
            os.replace(staging,destination);P.fsync_directory(self.work_dir)
            need(all(S.sha(destination/name)==pin for name,pin in initial.items()),'committed_smoke_output_snapshot_changed')
            state['verification']={'status':'VERIFIED_PUBLIC3','kernel_version':version,'kernel_id':KERNEL_ID,'dataset_version':1,
                'binding_sha256':self.binding_sha,'verified_at_utc':S.now(),'csv_sha256':S.sha(destination/'submission.csv'),
                'report_sha256':S.sha(destination/S.REPORT),'csv_bytes':(destination/'submission.csv').stat().st_size,
                'sample_artifact_sha256':{name:S.sha(destination/name) for name in (SAMPLE_CSV,SAMPLE_REPORT,SAMPLE_TEST)},**validation}
            self._save(state);return self.public_state(state)
    def _files_unchanged(self,state):
        value=super()._files_unchanged(state);root=self.work_dir/('output-v'+str(value['kernel_version']))
        need(set(value.get('sample_artifact_sha256',{}))=={SAMPLE_CSV,SAMPLE_REPORT,SAMPLE_TEST}
             and all(S.sha(root/name)==pin for name,pin in value['sample_artifact_sha256'].items()),'verified_true_three_artifacts_changed')
        return value
    def submit(self):
        # Same transaction/lock/order as source670; only the honest smoke gate/message differ.
        with self._operation():
            state=self._load()
            if state.get('submission'):
                self._reconcile_submission(state);return self.public_state(state)
            self._complete(state)
            allowed=self.backend.limits().get('allowed_now')
            S.require(type(allowed) is int and allowed>0,'actual_daily_submission_limit')
            value=self._files_unchanged(state);estimate=value.get('projected_whole400_seconds')
            need(value.get('status')=='VERIFIED_PUBLIC3' and value.get('actual_inference_molecules')==3
                 and value.get('fallback_molecules')==397 and value.get('independent_csv_assertions_count')==10
                 and value.get('sample_independent_csv_assertions_count')==10
                 and type(estimate) in (int,float) and math.isfinite(estimate) and 0<=estimate<32400,
                 'actual_public3_plus397_and_estimated_whole400_under9h_required')
            P.write_json(self.work_dir/'public3_actual_submit_gate_private.json',{'status':'ACTUAL_PUBLIC3_SUBMIT_GATE_PASSED',
                'verification_sha256':P.binding(value),'public_actual':3,'public_fallback':397,'projected_whole400_seconds':estimate,
                'projection_is_unverified':True,'hidden400_execution_claimed':False,'inside_original_submission_operation_lock':True})
            receipt_sha=P.binding(state['verification'])
            message='Stage4 public3 plus397 format verified '+receipt_sha[:12]+' '+uuid.uuid4().hex
            state['submission']={'status':'SUBMIT_STARTED','requested_at_utc':S.now(),'message':message,'verified_receipt_sha256':receipt_sha}
            self._save(state)
            submitted=self.backend.submit(S.KERNEL,state['push']['kernel_version'],message)
            state['submission'].update(status='CODE_SUBMITTED',submission_ref=P.positive_id(submitted.get('ref')),accepted_at_utc=S.now())
            self._save(state);self._reconcile_submission(state);return self.public_state(state)
    def public_state(self,state):
        push=state.get('push') or {};v=state.get('verification') or {};submission=state.get('submission') or {}
        result={'status':submission.get('status') or v.get('status') or push.get('status') or 'READY_TO_PUSH',
            'kernel_ref':S.KERNEL,'dataset_ref':S.DATASET,'competition':S.COMPETITION,'manifest_sha256':MANIFEST_SHA,
            'code_sha256':self.binding['code_sha256'],'private':True,'enable_gpu':True,'enable_internet':False,
            'public_smoke_only':True,'hidden_full_inference_required':True,'hidden400_execution_claimed':False}
        for k in ('kernel_id','kernel_version','dataset_version'):
            if push.get(k) is not None:result[k]=push[k]
        if state.get('kernel_status'):result['kernel_status']=state['kernel_status']
        if v:result.update({k:v[k] for k in ('actual_inference_molecules','fallback_molecules','assertions_count','independent_csv_assertions_count','sample_independent_csv_assertions_count','whole_notebook_elapsed_seconds','projected_whole400_seconds')})
        if submission.get('submission_ref') is not None:result['submission_ref']=submission['submission_ref']
        if state.get('leaderboard'):result.update(submission_status=state['leaderboard']['status'],public_score=state['leaderboard']['public_score'])
        return result
