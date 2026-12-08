"""Small authored evidence fixtures; no real Stage5 result or external calls."""
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace

import pytest

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
spec=importlib.util.spec_from_file_location('stage5_return_collector_test',PROJECT/'scripts/collect_stage5_small_return_v3.py')
M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)
PATCHER=None


@pytest.fixture(autouse=True)
def fixture_pins_are_explicit_authored_values(monkeypatch):
    global PATCHER
    PATCHER=monkeypatch
    yield
    PATCHER=None


def add_recovery_fixture(inv,plans,planbind,jobs,root,forward):
    """Authored provenance fixture, never evidence of CUDA/scientific execution."""
    h=lambda v:hashlib.sha256(v.encode()).hexdigest()
    def put(path,value,category='private_science_json'):
        path=Path(path);name='private/'+path.relative_to(root).as_posix();raw=M.canonical(value)+b'\n'
        if name in inv.rows:
            inv.total-=len(inv.data.pop(name));inv.rows.pop(name)
        row=inv.virtual(name,raw,category)
        return {'path':str(path),'sha256':row['sha256'],'bytes':row['size_bytes']}
    def contents(path):return json.loads(inv.data['private/'+Path(path).relative_to(root).as_posix()])
    stage=root/'stage5';oldwork=stage/'evaluation'/M.HISTORICAL_EVAL;work=stage/'evaluation'/M.EVAL
    old={n:{'sha256':h(n),'size_bytes':1} for n in ['casmi26/'+n for n in M.PROBE_CORE]}
    old['casmi26/src/models/forward_sim_wrapper.py']={'sha256':M.OLD_FORWARD_SHA,'size_bytes':2}
    for i in range(345-len(old)):old['casmi26/fixture_member_'+str(i)+'.py']={'sha256':h(str(i)),'size_bytes':1}
    new=copy.deepcopy(old);new['casmi26/src/models/forward_sim_wrapper.py']={'sha256':M.NEW_FORWARD_SHA,'size_bytes':3}
    new.update({name:{'sha256':pin,'size_bytes':4} for name,pin in M.R8_ADDITIONS.items()})
    old_inv=put(stage/'source/stage5-source-r7.inventory.json',old,'private_source_inventory')
    new_inv=put(stage/'source/stage5-source-r8.inventory.json',new,'private_source_inventory')
    PATCHER.setattr(M,'R7_INVENTORY_SHA',old_inv['sha256']);PATCHER.setattr(M,'R8_INVENTORY_SHA',new_inv['sha256'])
    historical_plan={'phase_id':M.HISTORICAL_EVAL,'wrapper':{'sha256':M.HISTORICAL_WRAPPER_SHA}}
    hp=put(stage/'runtime/evaluation-plans'/(M.HISTORICAL_EVAL+'.json'),historical_plan,'historical_producer_plan')
    PATCHER.setattr(M,'HISTORICAL_PLAN_SHA',hp['sha256'])
    original_spec=put(oldwork/'evaluation-spec.json',{'authored_prepared_spec':True},'historical_prepared_spec')
    PATCHER.setattr(M,'ORIGINAL_SPEC_SHA',original_spec['sha256'])
    adopted_spec=put(work/'evaluation-spec.json',{'authored_prepared_spec':True},'private_adopted_prepared_spec')
    prepared={'status':'ACTUAL_EVALUATION_SPEC_PREPARED','manifest':{'sha256':M.ORIGINAL_SPEC_SHA}}
    op=put(oldwork/'evaluation-spec.json.actual_receipt.json',prepared,'historical_prepared_receipt')
    ap=put(work/'evaluation-spec.json.actual_receipt.json',prepared,'private_adopted_prepared_receipt')
    put(oldwork/'phase-receipts/prepare.actual.json',{'phase':'prepare','status':'ACTUAL_PHASE_COMPLETED',
        'phase_completed_by_actual_execution':True,'plan_sha256':hp['sha256'],'wrapper_sha256':M.HISTORICAL_WRAPPER_SHA,
        'result':{'prepared_spec':original_spec}},'historical_prepare_receipt')
    failedspec={'job_id':M.HISTORICAL_FAILED_JOB,'command':['python','fixture_failed.py'],'cwd':str(root),'smoke_only':False,'deps':[]}
    fs=put(stage/'runtime/jobs'/(M.HISTORICAL_FAILED_JOB+'.json'),failedspec,'historical_failure_job_spec')
    fe=put(stage/'runtime/jobs'/(M.HISTORICAL_FAILED_JOB+'.exit.json'),{'job_id':M.HISTORICAL_FAILED_JOB,
        'command_sha256':M.command_digest(failedspec),'status':'FAILED','exit_code':1,'child_returncode':1},'historical_failure_exit')
    probe={'format':'casmi26-stage5-forward-root-admissibility-probe-v1',
        'status':'ACTUAL_CUDA_FORWARD_ROOT_GUARD_COMPATIBILITY_VERIFIED','actual_cuda':True,
        'torch_snapshot_preserved':True,'source_delta_scope_validated':True,'real_forward_channels':['iceberg','glacier'],
        'old_wrapper_sha256':M.OLD_FORWARD_SHA,'new_wrapper_sha256':M.NEW_FORWARD_SHA,
        'probe_source_sha256':M.PROBE_SOURCE_SHA,'rdkit_version':'2026.03.3',
        'old_contexts_recomputed_or_relabelled_here':False,'full_CV_or_400_or_Kaggle_completed':False,
        'unchanged_source_files':{n:new['casmi26/'+n]['sha256'] for n in M.PROBE_CORE},
        'source_commit':'e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6',
        'source_tree_sha256':'9e03117d6e375948d2dddd36ac86a61327b63c40bc544028b2a138c39d24dbe7',
        'source_license_sha256':'611892e1b74471385c70d627fbc8466ba143ff6e92a17e32e9d937da67c62d0c',
        'checkpoint_sha256':{'icegen':'2752e31fb7acbc51ce7c7b4de089fd57dbb66ce93349a4fb8521108ffc933109',
            'iceint':'b0d87deabc470dfa8379287f443067cfc2bec4999f17ef0f507702b3e4640b5b',
            'gla':'59c8d1d7f8838fda53282bed99af3988d070f1c9928a4d78d8a96b4d7265dd2a'},
        'model_fingerprints':{'old':forward,'new':forward},
        'valid_cuda_comparison':{'channel':'iceberg','requests':6,'all_close':True,'raw_smiles_unchanged':True,'numeric_cache_used':False},
        'new_glacier_real_valid_requests':6,'backend_error_boundary':{'explicitly_injected_after_numerical_probe':True,
            'valid_request_error_propagated_unchanged':True,'injected_error_is_a_boundary_test_not_a_model_failure':True,
            'numeric_inference_error_suppressed':False},'unsupported_root':{'source':'public_MSG4M_not_CASMI',
            'raw_atoms':16,'author_root_atoms':0,'old_backend_failed_as_expected':True,'new_iceberg_available':False,
            'new_reason':'iceberg_empty_author_root','new_glacier_available':True,
            'public_source_sha256':'1f8ca23530d594836a29f7b07daff3698b558135604d957d3c5d82b58ff95e5f','public_source_line':46779}}
    pp=put(stage/'preflight/root_guard_actual_probe.json',probe,'private_recovery_actual_probe')
    probejob='stage5-r8-root-guard-gpu-probe-v1'
    ps={'job_id':probejob,'command':['python','authored_probe.py'],'cwd':str(root),'smoke_only':True,'deps':[]}
    put(stage/'runtime/jobs'/(probejob+'.json'),ps,'private_recovery_probe_spec')
    pe=put(stage/'runtime/jobs'/(probejob+'.exit.json'),{'job_id':probejob,'status':'SUCCEEDED',
        'exit_code':0,'child_returncode':0,'command_sha256':M.command_digest(ps)},'private_recovery_probe_exit')
    compatibility={'format':'stage5-r8-wrapper-compatibility-actual-v1','old_wrapper_sha256':M.OLD_FORWARD_SHA,
        'new_wrapper_sha256':M.NEW_FORWARD_SHA,'source_r7_inventory_sha256':M.R7_INVENTORY_SHA,
        'source_r8_inventory_sha256':M.R8_INVENTORY_SHA,'actual_probe_completed':True,'supported_numeric_path_unchanged':True,
        'empty_author_root_is_unavailable':True,'genuine_backend_errors_propagate':True,
        'binding_omits_wrapper_sha256_disclosed':True,'old_contexts_executed_under_new_wrapper':False,
        'scope':{'supported_numeric_claim':'six authored fixture comparisons; not universal bitwise replay',
            'error_boundary':'explicit injected boundary fixture, not an actual model failure',
            'unavailable_case':'public fixture, not identification of the actual CASMI failing request',
            'old_contexts':'historical producer remains original; new collector checks exact bindings',
            'training_or_indices_rebuilt':False,'full_CV_or_native400_or_Kaggle_success_claimed':False},
        'actual_probe':pp,'actual_probe_job_exit':pe}
    cp=put(stage/'preflight/root_guard_compatibility.json',compatibility,'private_recovery_compatibility')
    contexts=[{'fold':f,'sha256':h('record'+str(f)),'execution_receipt_sha256':h('receipt'+str(f))} for f in range(5)]
    put(work/'full-contexts/cv_input.json',{'contexts':contexts,'expected_molecules':1250,'expected_np':250})
    def pair(a,b,pin):return {'historical':{'path':str(a),'sha256':pin,'bytes':4096},
        'adopted':{'path':str(b),'sha256':pin,'bytes':4096},'same_device_inode':True,'historical_producer_receipt_not_modified':True}
    historical=[]
    for f in range(4):
        historical.append({'fold':f,'record':pair(oldwork/'full-contexts/features'/f'outer_{f}.json',work/'full-contexts/features'/f'outer_{f}.json',contexts[f]['sha256']),
            'receipt':pair(oldwork/'full-contexts/features'/f'outer_{f}.receipt.json',work/'full-contexts/features'/f'outer_{f}.receipt.json',contexts[f]['execution_receipt_sha256']),
            'historical_forward_wrapper_sha256':M.OLD_FORWARD_SHA,'executed_under_new_wrapper':False})
    adoption={'format':'stage5-r8-exact-context-adoption-v1',
        'status':'ORIGINAL_F0_F3_EXACT_BYTES_ADOPTED_PENDING_NEW_COLLECTOR_BINDING_CHECK',
        'original_spec':{'historical':original_spec,'adopted':adopted_spec,'same_device_inode':True},
        'original_preparation_receipt':{'historical':op,'adopted':ap,'same_device_inode':True},
        'historical_contexts':historical,'historical_failed_exit_preserved':fe,'compatibility':cp,
        'new_wrapper_sha256':M.NEW_FORWARD_SHA,'original_context_producer_not_rewritten':True,
        'original_binding_omits_wrapper_sha256_disclosed':True,'new_collector_exact_binding_verified':False,
        'full_contexts_or_cv_completed':False}
    ad=put(work/'context-adoption.actual.json',adoption,'private_recovery_adoption')
    helper=h('actual new authored portable helper')
    for phase,p in plans.items():
        p.update(root=str(root),source=str(stage/'source/repo-r8/casmi26'),
            work=str(stage/('evaluation' if phase==M.EVAL else 'release')/phase))
        if phase==M.EVAL:
            p['wrapper']['sha256']=M.R8_EVAL_WRAPPER_SHA
            p.update(source_inventory=new_inv['path'],source_inventory_sha256=new_inv['sha256'],
                recovery={'format':'stage5-r8-exact-context-adoption-v1','old_work':str(oldwork),
                    'historical_folds':[0,1,2,3],'recompute_folds':[4],
                    'allowed_r8_source_additions':list(M.R8_ADDITIONS),'historical_plan':hp,
                    'historical_wrapper':{'path':'fixture-original.py','sha256':M.HISTORICAL_WRAPPER_SHA},
                    'r7_inventory':old_inv,'compatibility':cp})
        else:p['release_helper']={'sha256':helper}
        if phase==M.FORMAL:p['finalizer']={'sha256':h('actual authored finalizer')}
        path='private/plans/'+phase+'.json';raw=M.canonical(p)+b'\n';oldlen=len(inv.data[path]);inv.data[path]=raw
        inv.rows[path].update(size_bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest());inv.total+=len(raw)-oldlen
        planbind[phase]={'sha256':inv.rows[path]['sha256'],'wrapper_sha256':p['wrapper']['sha256']}
        for step in p['steps']:
            rel=Path(p['work'])/'phase-receipts'/(step+'.actual.json');r=contents(rel)
            r.update(plan_sha256=planbind[phase]['sha256'],wrapper_sha256=p['wrapper']['sha256'],status='ACTUAL_PHASE_COMPLETED')
            if phase==M.EVAL:r['actual_supervision']={'job_id':phase+'-'+step,'command_sha256':jobs[phase+'-'+step]['command_sha256'],
                'actual_unchanged_supervisor_child_verified':True,'inherited_shared_GPU_lock_verified':True}
            if phase==M.EVAL and step=='prepare':r['result']={'original_preparation_adopted_not_rerun':True,
                'historical_contexts_executed_under_new_wrapper':False,'historical_context_adoption':ad}
            if phase==M.EVAL and step=='full-contexts':r['result']={'exact_historical_folds_binding_checked_by_unchanged_driver':[0,1,2,3],
                'actually_restored_fold':4,'historical_contexts_executed_under_new_wrapper':False,
                'old_failed_job_changed_or_relabelled':False,'historical_context_adoption':ad,
                'new_fold4_record':{'sha256':contexts[4]['sha256']},'new_fold4_receipt':{'sha256':contexts[4]['execution_receipt_sha256']}}
            put(rel,r,'private_phase_receipt')
    def resolve(p):
        name='private/'+Path(p).relative_to(root).as_posix();target=root.parent/'fixture-read'/Path(p).relative_to(root)
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(inv.data[name]);return target
    _,result=M.recovery_inputs(plans[M.EVAL],resolve,forward)
    inv.json('derived/R8_recovery_actual.json',result)
    formalwork=Path(plans[M.FORMAL]['work']);runtimework=Path(plans[M.RUNTIME]['work'])
    context={'stage5_r8_recovery':{'source_r7_inventory':old_inv,'source_inventory':new_inv,
        'compatibility_receipt':cp,'actual_probe':pp,'old_wrapper_snapshot':{'sha256':M.OLD_FORWARD_SHA},
        'allowed_r8_source_additions':list(M.R8_ADDITIONS)}}
    ct=put(formalwork/'actual-context/actual_source_context.json',context)
    put(formalwork/'actual-context/completion_receipt.json',{'status':'ACTUAL_DEV_SOURCE_CONTEXT_COMPLETED',
        'context':ct,'finalizer_source_sha256':plans[M.FORMAL]['finalizer']['sha256'],
        'R8_recovery_binding':{'R8_inventory_sha256':M.R8_INVENTORY_SHA,'compatibility_receipt':cp,
            'actual_probe':pp,'old_wrapper_snapshot':{'sha256':M.OLD_FORWARD_SHA},'historical_contexts_relabelled_as_new_execution':False}})
    for w,n in ((runtimework,'dev-release-spec.json.build_actual_receipt.json'),(formalwork,'formal-release-spec.json.build_actual_receipt.json')):
        put(w/n,{'wrapper_sha256':helper,'status':'ACTUAL_STAGE5_RELEASE_BUNDLE_BUILT','actual_builder_exit_code':0})
    return result


def add_deployment_fixture(inv,plans,planbind,root,formal):
    """Small synthetic parent-exit/notice evidence; it never runs an installer."""
    h=lambda text:hashlib.sha256(text.encode()).hexdigest()
    def put(path,value,category='private_science_json',raw=None):
        path=Path(path);name='private/'+path.relative_to(root).as_posix();body=raw if raw is not None else M.canonical(value)+b'\n'
        if name in inv.rows:inv.total-=len(inv.data.pop(name));inv.rows.pop(name)
        row=inv.virtual(name,body,category);return {'path':str(path),'sha256':row['sha256'],'size_bytes':row['size_bytes']}
    stage=root/'stage5';scope=stage/'provenance/r8-license-supplement-v1';parent=stage/'provenance/r8-license-supplement-parent-v1'
    # The public MIT notice is deliberately a real, nonprivate 1085-byte input.
    notice_bytes=(PROJECT/'LICENSE').read_bytes()
    assert len(notice_bytes)==M.PROJECT_LICENSE_BYTES and hashlib.sha256(notice_bytes).hexdigest()==M.PROJECT_LICENSE_SHA
    notice=put(stage/'source/repo-r8/casmi26/LICENSE',None,'private_git_pinned_license_notice',raw=notice_bytes)
    installer=put(stage/'runtime/operator_scripts'/('fixture-installer.py'),None,'private_license_installer_source',raw=b'# authored installer fixture never executed\n')
    parent_code=put(stage/'runtime/operator_scripts'/('fixture-parent.py'),None,'private_license_parent_source',raw=b'# authored parent fixture never executed\n')
    PATCHER.setattr(M,'LICENSE_INSTALLER_SHA',installer['sha256']);PATCHER.setattr(M,'LICENSE_PARENT_SHA',parent_code['sha256'])
    # Content-addressed paths are real fixture byte commitments, never runtime jobs.
    installer=put(stage/'runtime/operator_scripts'/(M.LICENSE_INSTALLER_SHA+'.py'),None,'private_license_installer_source',raw=b'# authored installer fixture never executed\n')
    parent_code=put(stage/'runtime/operator_scripts'/(M.LICENSE_PARENT_SHA+'.py'),None,'private_license_parent_source',raw=b'# authored parent fixture never executed\n')
    git={'format':'stage5-git-tracked-license-source-v1','git_commit_sha1':M.PROJECT_LICENSE_COMMIT,
        'git_blob_sha1':M.PROJECT_LICENSE_BLOB,'tracked_path':'casmi26/LICENSE','file_sha256':M.PROJECT_LICENSE_SHA,
        'size_bytes':M.PROJECT_LICENSE_BYTES,'tracked_regular_file':True,'commit_blob_binding_verified':True}
    gp=put(stage/'source/supplements/license-fixture/git_source_actual.json',git,'private_license_Git_provenance')
    PATCHER.setattr(M,'LICENSE_GIT_RECEIPT_SHA',gp['sha256'])
    license_receipt={'format':'stage5-r8-license-supplement-installation-actual-v1','status':'ACTUAL_GIT_PINNED_LICENSE_SUPPLEMENT_INSTALLED',
        'phase_id':'stage5-r8-license-supplement-v1','original_R8_sealed_member_count':347,'separate_nonnumeric_legal_supplement_count':1,
        'all_347_original_source_files_full_SHA_and_stat_unchanged':True,'original_inventory_rewritten':False,
        'original_archive_rewritten':False,'models_policy_tensor_runtime_CV_or_score_data_changed':False,
        'sealed_original_claimed_as_348_members':False,'full_CV_native400_Kaggle_or_compliance_success_claimed':False,
        'success_acceptance_requires_actual_exit_zero_and_no_failure_receipt':True,
        'failure_actual_receipt_has_precedence_over_this_file':True,'original_inventory':{'sha256':M.R8_INVENTORY_SHA},
        'original_archive':{'sha256':M.R8_SOURCE_ARCHIVE_SHA},'installer_source':installer,
        'original_347_snapshot_before_and_after_sha256':h('authored no original file changed'),
        'license':notice,'git_provenance_receipt':gp,'git_commit_sha1':M.PROJECT_LICENSE_COMMIT,'git_blob_sha1':M.PROJECT_LICENSE_BLOB}
    lr=put(scope/'installation_actual.json',license_receipt,'private_license_installation_receipt')
    command=['fixture-python','-B',installer['path'],'install'];command_pin=hashlib.sha256((json.dumps(command,sort_keys=True,indent=2)+'\n').encode()).hexdigest()
    intent=put(parent/'intent.json',{'format':'stage5-license-parent-once-intent-v1','command':command,
        'command_sha256':command_pin,'installer':installer,'parent_source':parent_code},'private_license_parent_intent')
    child=put(parent/'actual_child_exit.json',{'format':'stage5-license-parent-observed-child-exit-v1','actual_child_returncode':0,
        'command_sha256':command_pin,'installer_source_sha256':M.LICENSE_INSTALLER_SHA,'parent_source':parent_code},'private_license_actual_child_exit')
    acceptance=put(parent/'execution_acceptance_actual.json',{'format':'stage5-r8-license-supplement-execution-acceptance-v1',
        'status':'ACTUAL_LICENSE_SUPPLEMENT_EXECUTION_ACCEPTED','actual_child_returncode':0,
        'installer_source_sha256':M.LICENSE_INSTALLER_SHA,'failure_receipt_absent':True,
        'acceptance_producer_source_sha256':M.LICENSE_PARENT_SHA,'acceptance_producer_source':parent_code,
        'installation_receipt':lr,'final_license':notice,'original_inventory':{'sha256':M.R8_INVENTORY_SHA},
        'original_archive':{'sha256':M.R8_SOURCE_ARCHIVE_SHA},'actual_child_exit_evidence':child,'parent_intent':intent,
        'original_347_postexit_full_sha_and_stat_match_installation':True,'models_policy_tensor_runtime_CV_or_score_data_changed':False},
        'private_license_parent_execution')
    for phase in (M.RUNTIME,M.FORMAL):
        plans[phase].update(license_supplement_receipt=lr,license_supplement_execution=acceptance)
        p='private/plans/'+phase+'.json';row=put(root/'plans'/str(phase+'.json'),plans[phase],'private_plan')
        # Keep the fixture's original private_plan location (only three plans).
        replacement='private/plans/'+phase+'.json'
        assert row['sha256']==inv.rows[replacement]['sha256']
        planbind[phase]={'sha256':row['sha256'],'wrapper_sha256':plans[phase]['wrapper']['sha256']}
        for step in plans[phase]['steps']:
            rp=Path(plans[phase]['work'])/'phase-receipts'/(step+'.actual.json')
            n='private/'+rp.relative_to(root).as_posix();value=json.loads(inv.data[n]);value['plan_sha256']=row['sha256'];put(rp,value,'private_phase_receipt')
    PATCHER.setattr(M,'ACTUAL_PLAN_SHAS',{phase:inv.rows['private/plans/'+phase+'.json']['sha256'] for phase in (M.EVAL,M.RUNTIME,M.FORMAL)})
    oldplan=put(stage/'runtime/release-plans'/(M.FAILED_RUNTIME+'.json'),{'phase_id':M.FAILED_RUNTIME,
        'wrapper':{'sha256':M.FAILED_RUNTIME_WRAPPER_SHA}},'historical_runtime_plan')
    PATCHER.setattr(M,'FAILED_RUNTIME_PLAN_SHA',oldplan['sha256'])
    oldspec={'job_id':M.FAILED_RUNTIME_JOB,'command':['python','authored_failed_build.py'],'cwd':str(root),'smoke_only':False,'deps':[]}
    put(stage/'runtime/jobs'/(M.FAILED_RUNTIME_JOB+'.json'),oldspec,'historical_runtime_failure_spec')
    ex=put(stage/'runtime/jobs'/(M.FAILED_RUNTIME_JOB+'.exit.json'),{'job_id':M.FAILED_RUNTIME_JOB,'status':'FAILED',
        'exit_code':1,'child_returncode':1,'command_sha256':M.command_digest(oldspec)},'historical_runtime_failure_exit')
    failure=put(stage/'release'/M.FAILED_RUNTIME/'phase-receipts/build-dev.failed.json',{'phase':'build-dev',
        'status':'POST_CV_RELEASE_RUNTIME_PHASE_FAILED','plan_sha256':M.FAILED_RUNTIME_PLAN_SHA,
        'wrapper_sha256':M.FAILED_RUNTIME_WRAPPER_SHA,'scientific_completion_claimed':False},'historical_runtime_failed_phase')
    PATCHER.setattr(M,'FAILED_RUNTIME_EXIT_SHA',ex['sha256']);PATCHER.setattr(M,'FAILED_RUNTIME_PHASE_SHA',failure['sha256'])
    def resolve(path):
        name='private/'+Path(path).relative_to(root).as_posix();target=root.parent/'fixture-license-read'/Path(path).relative_to(root)
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(inv.data[name]);return target
    _,result=M.deployment_recovery_inputs([plans[M.EVAL],plans[M.RUNTIME],plans[M.FORMAL]],resolve,formal)
    inv.json('derived/deployment_recovery_actual.json',result)
    return result


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(M.canonical(value)+b'\n');return path


def tiny_tar(tmp_path,member='ok.json',content=b'{}\n'):
    path=tmp_path/'evidence.tar.gz'
    with tarfile.open(path,'w:gz') as tar:
        info=tarfile.TarInfo(member);info.size=len(content);tar.addfile(info,io.BytesIO(content))
    return path


def test_default_plan_no_execution_or_network(capsys,monkeypatch):
    import socket
    monkeypatch.setattr(socket,'create_connection',lambda *a,**k:pytest.fail('network'))
    assert M.main(['plan'])==0
    result=json.loads(capsys.readouterr().out)
    assert result['no_network_or_scientific_task_executed'] is True
    assert result['key_weights_arrays_features_auth_APIjournals_excluded'] is True
    with pytest.raises(M.Blocked,match='explicit_execute'):M.main(['pack'])


@pytest.fixture
def recovery_case(tmp_path):
    root=tmp_path/'compute';root.mkdir();inv=M.Inventory(root);plans={};planbind={};jobs={}
    for phase,steps in ((M.EVAL,['prepare','smoke24','full-contexts','evaluate','cohort-export']),
        (M.RUNTIME,['build-dev','bundle-smoke24','native400']),(M.FORMAL,['machine-gate','formal-bundle'])):
        plans[phase]={'phase_id':phase,'steps':steps,'wrapper':{'sha256':'a'*64}}
        inv.json('private/plans/'+phase+'.json',plans[phase],'private_plan')
        for step in steps:
            inv.json('private/stage5/'+('evaluation' if phase==M.EVAL else 'release')+'/'+phase+'/phase-receipts/'+step+'.actual.json',
                {'phase':step,'phase_completed_by_actual_execution':True})
            jobs[phase+'-'+step]={'command_sha256':hashlib.sha256((phase+step).encode()).hexdigest()}
    forward={'iceberg':'1'*64,'glacier':'2'*64};expected=add_recovery_fixture(inv,plans,planbind,jobs,root,forward)
    returned=tmp_path/'returned'
    for name,raw in inv.data.items():
        p=returned/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
    def resolve(p):return returned/'private'/Path(p).relative_to(root)
    plan=plans[M.EVAL]
    return {'root':root,'plan':plan,'plans':[plans[M.EVAL],plans[M.RUNTIME],plans[M.FORMAL]],
        'forward':forward,'resolve':resolve,'expected':expected,'inv':inv,'returned':returned}


def check_recovery(case):return M.recovery_inputs(case['plan'],case['resolve'],case['forward'])


def mutate_json(path,change):
    value=M.read(path);change(value);dump(path,value);return value


def test_R8_recovery_accepts_immutable_pending_adoption_and_preserves_failure_outside_success(recovery_case):
    c=recovery_case;selected,result=check_recovery(c)
    assert result==c['expected'] and result['historical_failure_is_success_dependency'] is False
    adoption=M.read(c['resolve'](Path(c['plan']['work'])/'context-adoption.actual.json'))
    assert adoption['new_collector_exact_binding_verified'] is False and adoption['full_contexts_or_cv_completed'] is False
    assert any(x['category']=='historical_failure_exit' for x in selected.values())
    assert not any('outer_0' in str(x['path']) or 'oof_hmac_key' in str(x['path']) for x in selected.values())
    M.recovery_formal_context(c['plans'],result,c['resolve'])


@pytest.mark.parametrize('kind',['status','child','command'])
def test_R8_original_failed_exit_cannot_be_relabelled_or_command_changed(recovery_case,kind):
    c=recovery_case;p=c['resolve'](c['root']/'stage5/runtime/jobs'/(M.HISTORICAL_FAILED_JOB+'.exit.json'))
    def change(v):
        if kind=='status':v.update(status='SUCCEEDED',exit_code=0,child_returncode=0)
        elif kind=='child':v['child_returncode']=0
        else:v['command_sha256']='f'*64
    mutate_json(p,change)
    with pytest.raises(M.Blocked,match='FAILED1_child1'):check_recovery(c)


@pytest.mark.parametrize('kind',['relabel_pending','historical_execution','missing_driver_binding','wrong_fold4','incomplete_phase'])
def test_R8_adoption_or_partial_new_execution_cannot_claim_recovered_contexts(recovery_case,kind):
    c=recovery_case;work=Path(c['plan']['work'])
    if kind in ('relabel_pending','historical_execution'):
        p=c['resolve'](work/'context-adoption.actual.json')
        mutate_json(p,lambda v:v.update(new_collector_exact_binding_verified=True) if kind=='relabel_pending'
            else v['historical_contexts'][0].update(executed_under_new_wrapper=True))
    else:
        p=c['resolve'](work/'phase-receipts/full-contexts.actual.json')
        if kind=='missing_driver_binding':mutate_json(p,lambda v:v['result'].pop('exact_historical_folds_binding_checked_by_unchanged_driver'))
        elif kind=='wrong_fold4':mutate_json(p,lambda v:v['result']['new_fold4_record'].update(sha256='0'*64))
        else:mutate_json(p,lambda v:v.update(phase_completed_by_actual_execution=False))
    with pytest.raises(M.Blocked):check_recovery(c)


def test_R8_duplicate_fold_and_changed_NP_denominator_are_not_silently_deduplicated(recovery_case):
    c=recovery_case;p=c['resolve'](Path(c['plan']['work'])/'full-contexts/cv_input.json')
    mutate_json(p,lambda v:v['contexts'].append(copy.deepcopy(v['contexts'][0])))
    with pytest.raises(M.Blocked,match='contexts_and_new_context4'):check_recovery(c)


@pytest.mark.parametrize('kind',['unrelated_code','extra_member'])
def test_R8_inventory_cannot_change_numerics_or_expand_unknown_source_even_if_new_digest_is_allowed(recovery_case,kind):
    c=recovery_case;p=c['resolve'](c['plan']['source_inventory'])
    def change(v):
        if kind=='unrelated_code':v['casmi26/'+M.PROBE_CORE[0]]['sha256']='e'*64
        else:v['casmi26/unreviewed_extra.py']={'sha256':'e'*64,'size_bytes':1}
    mutate_json(p,change);pin=M.sha(p);PATCHER.setattr(M,'R8_INVENTORY_SHA',pin);c['plan']['source_inventory_sha256']=pin
    with pytest.raises(M.Blocked,match='inventory_topology|only_reviewed_forward_guard'):check_recovery(c)


@pytest.mark.parametrize('kind',['scope','numeric','probe_exit'])
def test_R8_compatibility_requires_bounded_actual_probe_and_separate_success_exit(recovery_case,kind):
    c=recovery_case;row=c['plan']['recovery']['compatibility'];cp=c['resolve'](row['path']);compat=M.read(cp)
    if kind=='scope':compat['scope']['supported_numeric_claim']='universal exact replay'
    else:
        key='actual_probe' if kind=='numeric' else 'actual_probe_job_exit';p=c['resolve'](compat[key]['path'])
        if kind=='numeric':mutate_json(p,lambda v:v['valid_cuda_comparison'].update(requests=0))
        else:mutate_json(p,lambda v:v.update(status='RUNNING',exit_code=None,child_returncode=None))
        compat[key]['sha256']=M.sha(p)
    dump(cp,compat);row['sha256']=M.sha(cp)
    with pytest.raises(M.Blocked):check_recovery(c)


@pytest.mark.parametrize('kind',['old_helper','different_helper','wrong_probe_binding'])
def test_R8_formal_context_and_portable_builder_must_bind_same_actual_recovery(recovery_case,kind):
    c=recovery_case
    if kind=='old_helper':c['plans'][1]['release_helper']['sha256']=M.OLD_RELEASE_HELPER_SHA
    elif kind=='different_helper':c['plans'][2]['release_helper']['sha256']='0'*64
    else:
        p=c['resolve'](Path(c['plans'][2]['work'])/'actual-context/completion_receipt.json')
        mutate_json(p,lambda v:v['R8_recovery_binding']['actual_probe'].update(sha256='e'*64))
    with pytest.raises(M.Blocked):M.recovery_formal_context(c['plans'],c['expected'],c['resolve'])


def test_R8_historical_failed_job_is_never_allowed_in_main_success_closure(recovery_case):
    c=recovery_case
    with pytest.raises(M.Blocked,match='cannot_enter_success_closure'):
        M.recovery_evidence(c['plan'],{},c['inv'],{M.HISTORICAL_FAILED_JOB:{}})


@pytest.fixture
def license_case(recovery_case):
    c=recovery_case;plans={p['phase_id']:p for p in c['plans']};bindings={}
    formal={'files':[{'path':'LICENSE','role':'source','sha256':M.PROJECT_LICENSE_SHA,'size_bytes':M.PROJECT_LICENSE_BYTES}]}
    result=add_deployment_fixture(c['inv'],plans,bindings,c['root'],formal)
    for name,raw in c['inv'].data.items():
        p=c['returned']/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
    return {**c,'formal':formal,'deployment':result}


def check_license(c,live=False):return M.deployment_recovery_inputs(c['plans'],c['resolve'],c['formal'],live=live)


def rewrite_license_record(c,which,change):
    descriptor=c['plans'][1][which];p=c['resolve'](descriptor['path']);mutate_json(p,change)
    descriptor['sha256']=M.sha(p);descriptor['size_bytes']=p.stat().st_size


def test_notice_acceptance_requires_real_distinct_parent_exit_and_keeps_runtime2_failure(license_case):
    c=license_case;selected,result=check_license(c)
    assert result==c['deployment'] and result['historical_runtime_failure_is_success_dependency'] is False
    assert result['numeric_or_model_bytes_changed'] is False and result['original_347_source_inventory_unchanged'] is True
    categories={x['category'] for x in selected.values()}
    assert {'private_license_actual_child_exit','private_license_parent_intent','historical_runtime_failure_exit',
        'private_git_pinned_license_notice'}<=categories


@pytest.mark.parametrize('which',['acceptance_returncode','missing_child_exit','wrong_child_command'])
def test_notice_success_candidate_cannot_replace_actual_parent_observed_exit(license_case,which):
    c=license_case
    if which=='acceptance_returncode':rewrite_license_record(c,'license_supplement_execution',lambda v:v.update(actual_child_returncode=1))
    elif which=='missing_child_exit':rewrite_license_record(c,'license_supplement_execution',lambda v:v.pop('actual_child_exit_evidence'))
    else:
        ap=c['resolve'](c['plans'][1]['license_supplement_execution']['path']);a=M.read(ap)
        cp=c['resolve'](a['actual_child_exit_evidence']['path']);mutate_json(cp,lambda v:v.update(command_sha256='0'*64))
        rewrite_license_record(c,'license_supplement_execution',lambda v:v['actual_child_exit_evidence'].update(sha256=M.sha(cp),size_bytes=cp.stat().st_size))
    with pytest.raises(M.Blocked):check_license(c)


def test_actual_failure_receipt_takes_precedence_even_when_all_success_candidates_exist(license_case):
    c=license_case;failure=c['root']/'stage5/provenance/r8-license-supplement-v1/failure_actual.json'
    dump(failure,{'status':'FAILED_ROOT_RECONCILIATION_REQUIRED','success_claimed':False})
    with pytest.raises(M.Blocked,match='failure_receipt_has_precedence'):check_license(c,live=True)


@pytest.mark.parametrize('kind',['source_changed','claimed_348','premature_scientific_success','missing_parent_requirement'])
def test_license_supplement_cannot_change_science_or_claim_original_snapshot_expanded(license_case,kind):
    c=license_case
    mapping={'source_changed':('models_policy_tensor_runtime_CV_or_score_data_changed',True),
        'claimed_348':('sealed_original_claimed_as_348_members',True),
        'premature_scientific_success':('full_CV_native400_Kaggle_or_compliance_success_claimed',True),
        'missing_parent_requirement':('success_acceptance_requires_actual_exit_zero_and_no_failure_receipt',False)}
    k,v=mapping[kind];rewrite_license_record(c,'license_supplement_receipt',lambda x:x.update({k:v}))
    with pytest.raises(M.Blocked,match='actual_notice_installation'):check_license(c)


def test_notice_bytes_must_match_both_sha256_and_original_Git_blob(license_case):
    c=license_case;p=c['resolve'](c['root']/'stage5/source/repo-r8/casmi26/LICENSE');p.write_bytes(b'X'*M.PROJECT_LICENSE_BYTES)
    with pytest.raises(M.Blocked,match='small_input_SHA'):check_license(c)


@pytest.mark.parametrize('kind',['exit_relabelled','command_rewritten','phase_relabelled'])
def test_runtime2_failure_is_immutable_evidence_not_a_successful_dependency(license_case,kind):
    c=license_case;stage=c['root']/'stage5'
    if kind=='exit_relabelled':
        p=c['resolve'](stage/'runtime/jobs'/(M.FAILED_RUNTIME_JOB+'.exit.json'))
        mutate_json(p,lambda v:v.update(status='SUCCEEDED',exit_code=0,child_returncode=0));PATCHER.setattr(M,'FAILED_RUNTIME_EXIT_SHA',M.sha(p))
    elif kind=='command_rewritten':
        p=c['resolve'](stage/'runtime/jobs'/(M.FAILED_RUNTIME_JOB+'.json'));mutate_json(p,lambda v:v.update(command=['python','different.py']))
    else:
        p=c['resolve'](stage/'release'/M.FAILED_RUNTIME/'phase-receipts/build-dev.failed.json')
        mutate_json(p,lambda v:v.update(scientific_completion_claimed=True));PATCHER.setattr(M,'FAILED_RUNTIME_PHASE_SHA',M.sha(p))
    with pytest.raises(M.Blocked,match='actual_runtime2_FAILED1_history'):check_license(c)


def test_new_plans_cannot_pin_different_notice_execution_receipts(license_case):
    c=license_case;c['plans'][2]['license_supplement_execution']=dict(c['plans'][2]['license_supplement_execution'],sha256='0'*64)
    with pytest.raises(M.Blocked,match='both_new_plans'):check_license(c)


def test_formal_bundle_cannot_omit_or_replace_the_notice(license_case):
    c=license_case;c['formal']['files'][0]['role']='model'
    with pytest.raises(M.Blocked,match='formal_bundle_must_include_exact'):check_license(c)


def test_failed_runtime2_job_is_outside_main_success_closure(license_case):
    c=license_case
    with pytest.raises(M.Blocked,match='failed_runtime2_cannot_enter'):
        M.deployment_recovery_evidence(c['plans'],{},c['inv'],{M.FAILED_RUNTIME_JOB:{}})


@pytest.mark.parametrize('name',['../escape.json','weights.pt','key/oof_hmac_key','outer_0.json','x/fingerprints.npy','session.json'])
def test_forbidden_or_unsafe_assets_cannot_enter_allowlist(name):
    with pytest.raises(M.Blocked):M.relative(name)


def test_inventory_keeps_private_actual_bytes_and_rejects_duplicate_symlink(tmp_path):
    root=tmp_path/'root';root.mkdir();path=dump(root/'report.json',{'actual':1})
    inv=M.Inventory(root);row=inv.add(path)
    assert row['sha256']==M.sha(path) and row['size_bytes']==path.stat().st_size
    with pytest.raises(M.Blocked,match='duplicate'):inv.add(path)
    link=root/'link.json';link.symlink_to(path)
    with pytest.raises(M.Blocked,match='nonsymlink'):M.Inventory(root).add(link)


def test_missing_actual_DAG_cannot_pack_or_create_success(tmp_path):
    output=tmp_path/'archive'
    with pytest.raises(M.Blocked):M.pack(tmp_path,tmp_path/'eval.json',tmp_path/'runtime.json',tmp_path/'formal.json',output)
    assert not output.exists()


def test_hmac_bridge_returns_only_hash_literal_fold_not_original_key_or_ID(tmp_path,monkeypatch):
    work=tmp_path/'stage5/evaluation'/M.EVAL;cv=work/'cv';cv.mkdir(parents=True)
    original_key=b'UNIQUE_PRIVATE_KEY_MATERIAL_1234'
    assert len(original_key)==32
    (cv/'private').mkdir();(cv/'private/oof_hmac_key').write_bytes(original_key)
    inputp=dump(work/'full-contexts/cv_input.json',{'fixture':True})
    dump(work/'private-ownfold-cohort-index.json',{'fixture':'not returned'})
    (cv/'anonymous_oof.csv').write_text('authored fixture, actual alignment provided by fake audited oracle')
    dump(cv/'stage5_cv_report.json',{'fixture':True})
    rows={}
    for i in range(1250):
        rows[(f'PRIVATE_ORIGINAL_QUERY_{i}','EXPANDED')]={'key':('A'*10+f'{i:04d}').translate(str.maketrans('0123456789','ABCDEFGHIJ')),'fold':i//250}
    fake=SimpleNamespace(load_ownfold_queries=lambda *a,**k:(rows,{'molecules':1250,'np_molecules':250}),
        load_verified_oof=lambda *a,**k:({}, {'verified_rows':28000,'verified_query_views':2000}))
    monkeypatch.setattr(M,'module',lambda *a,**k:fake)
    inv=M.Inventory(tmp_path)
    alignment=M.hmac_bridge({'work':str(work),'cohort_module':{'path':'unused','sha256':M.COHORT_SHA}},inputp,cv,inv)
    bridge=json.loads(inv.data['derived/private_hash_truth_bridge.json'])
    assert len(bridge['rows'])==1250 and all(set(r)=={'query_id_hash','truth_key','fold'} for r in bridge['rows'])
    assert alignment['verified_rows']==28000 and alignment['control_side_HMAC_independently_recomputed'] is False
    for raw in inv.data.values():
        assert original_key not in raw and b'PRIVATE_ORIGINAL_QUERY_' not in raw
    assert not any('oof_hmac_key' in name or 'ownfold' in name for name in inv.rows)


def test_public_projection_removes_private_paths_bridge_and_literal_identity(tmp_path):
    metric={'format':'unit','status':'valid','validated':True,'methods':{'method':{'mrr_at_25':.25}},
        'anonymous_oof':{'file':'anonymous_oof.csv','sha256':'a'*64},'cv_report':{'file':'private_report.json','sha256':'b'*64},
        'cohort_alignment':{'receipt':{'path':'/private/a'}},'private_records':[{'query_id':'private'}]}
    projected=M.public_projection(metric,'metrics')
    assert 'cohort_alignment' not in projected and 'private_records' not in projected
    M.privacy_check({'reports/metrics.json':M.canonical(projected)}, {'rows':[{'truth_key':'ABCDEFGHIJKLMN'}]})
    with pytest.raises(M.Blocked,match='original_query'):
        M.privacy_check({'bad.json':M.canonical({'query_id':'private'})},{'rows':[]})
    with pytest.raises(M.Blocked,match='literal_private'):
        M.privacy_check({'bad.json':M.canonical({'note':'ABCDEFGHIJKLMN'})},{'rows':[{'truth_key':'ABCDEFGHIJKLMN'}]})


def archive_fixture(tmp_path,*,member='private/science.json',content=b'{}\n',change_hash=False,extra_member=None):
    m={'format':M.FORMAT,'collector_source_sha256':M.sha(M.__file__),'science_completion_verified':True,
        'private_archive_not_for_repository':True,'files':[{'path':member,'category':'private_science_json','size_bytes':len(content),
            'sha256':'0'*64 if change_hash else hashlib.sha256(content).hexdigest()}]}
    raw=M.canonical(m)+b'\n';mf=tmp_path/'return_manifest.json';mf.write_bytes(raw);archive=tmp_path/'archive.tar.gz'
    with tarfile.open(archive,'w:gz',format=tarfile.GNU_FORMAT) as tar:
        for name,data in [('return_manifest.json',raw),(member,content)]+([] if extra_member is None else [extra_member]):
            ti=tarfile.TarInfo(name);ti.size=len(data);tar.addfile(ti,io.BytesIO(data))
    receipt=dump(tmp_path/'pack_receipt.json',{'format':M.FORMAT+'-pack-receipt','archive':M.evidence(archive),'manifest':M.evidence(mf)})
    return archive,mf,receipt


def test_tar_member_SHA_failure_is_independent_of_outer_tar_SHA(tmp_path):
    args=archive_fixture(tmp_path,change_hash=True)
    with pytest.raises(M.Blocked,match='independent_archive_member_SHA'):M.verify_archive(*args,tmp_path/'result')
    assert not (tmp_path/'result').exists()


def test_tar_extra_member_and_traversal_fail_closed(tmp_path):
    args=archive_fixture(tmp_path,extra_member=('../escape',b'bad'))
    with pytest.raises(M.Blocked,match='allowlisted'):M.verify_archive(*args,tmp_path/'result')
    assert not (tmp_path.parent/'escape').exists()


def test_gzip_concatenated_stream_refused_even_if_receipt_updated(tmp_path):
    args=archive_fixture(tmp_path)
    with args[0].open('ab') as f:f.write(args[0].read_bytes())
    r=M.read(args[2]);r['archive']=M.evidence(args[0]);dump(args[2],r)
    with pytest.raises(M.Blocked,match='single_bounded_gzip'):M.verify_archive(*args,tmp_path/'result')


def test_complete_claim_cannot_skip_actual_phase_or_job_semantics(tmp_path):
    args=archive_fixture(tmp_path)
    # Outer/member SHA all pass; missing real scientific receipts still block.
    with pytest.raises(M.Blocked,match='evidence_required'):M.verify_archive(*args,tmp_path/'result')
    assert not (tmp_path/'result').exists()


def full_return_fixture(tmp_path,complete_claim=False,with_ready=False):
    """Independent authored small-DAG fixture, not an actual scientific run."""
    spec=importlib.util.spec_from_file_location('stage5_metrics_fixtures',HERE/'test_stage5_return_metrics.py')
    F=importlib.util.module_from_spec(spec);spec.loader.exec_module(F)
    root=tmp_path/'remote';root.mkdir();inv=M.Inventory(root)
    def add(name,value,category='private_science_json'):
        return inv.json(name,value,category)
    jobs={};plans={};planbind={}
    for phase,steps in ((M.EVAL,['prepare','smoke24','full-contexts','evaluate','cohort-export']),
        (M.RUNTIME,['build-dev','bundle-smoke24','native400']),(M.FORMAL,['machine-gate','formal-bundle'])):
        plan={'phase_id':phase,'steps':steps,'wrapper':{'sha256':'a'*64}}
        path='private/plans/'+phase+'.json';row=add(path,plan,'private_plan');plans[phase]=plan
        planbind[phase]={'sha256':row['sha256'],'wrapper_sha256':'a'*64}
        base='private/stage5/'+('evaluation' if phase==M.EVAL else 'release')+'/'+phase
        for step in steps:
            add(base+'/phase-receipts/'+step+'.actual.json',{'phase':step,'phase_completed_by_actual_execution':True,
                'plan_sha256':row['sha256'],'wrapper_sha256':'a'*64})
    names=[phase+'-'+step for phase,plan in plans.items() for step in plan['steps']]+[
        'stage5-r1-nn-formal-fold'+str(f) for f in range(5)]+['stage5-r6-gpu-embed-v1','stage5-numeric-graphs-r2']
    for job in names:
        spec={'job_id':job,'command':['python','authored-fixture-not-executed.py'],'cwd':str(root),'smoke_only':False,'deps':[]}
        expected=M.command_digest(spec);row=add('private/stage5/runtime/jobs/'+job+'.json',spec,'private_job_spec')
        exitrow=add('private/stage5/runtime/jobs/'+job+'.exit.json',{'job_id':job,'command_sha256':expected,
            'status':'SUCCEEDED','exit_code':0,'child_returncode':0},'private_job_exit')
        add('private/stage5/runtime/jobs/'+job+'.running.json',{'running':False,'status':'SUCCEEDED'})
        jobs[job]={'spec_sha256':row['sha256'],'exit_sha256':exitrow['sha256'],'command_sha256':expected,'resolved_cwd':str(root)}
    folds=[]
    for f in range(5):
        base=f'private/stage5/models/fold_{f}/retriever/'
        rp=add(base+'training_report.json',{'formal_training_completed':True,'actual_cuda':True,'config':{'epochs':3},
            'checkpoint_sha256':F.h('fake-weight'+str(f))})
        ap=add(base+'fold_training_audit.json',{'fixture':True})
        folds.append({'fold':f,'training_report_sha256':rp['sha256'],'training_audit_sha256':ap['sha256'],
            'checkpoint_sha256':F.h('fake-weight'+str(f))})
    add('private/stage5/preflight/catalogue_embeddings_actual_handoff.json',{'complete':True,'rows':4236694,
        'actual_cuda':True,'all_five_folds_verified':True,'folds':folds})
    files=[{'path':'LICENSE','role':'source','size_bytes':M.PROJECT_LICENSE_BYTES,'sha256':M.PROJECT_LICENSE_SHA}];layout={};formalbase='private/stage5/release/'+M.FORMAL+'/formal-bundle/'
    bindings={key:{str(f):F.h(key+str(f)) for f in range(5)} for key in
        ('retriever_checkpoints_sha256','formula_checkpoints_sha256','embedding_manifests_sha256')}
    bindings['forward_checkpoints_sha256']={'iceberg':F.h('ice'),'glacier':F.h('gla')}
    for role in ('model_provenance','runtime_config','forward_config'):
        name=role+'.json';r=add(formalbase+name,{'model_score_binding':bindings} if role=='runtime_config' else {'authored':True},'formal_layout_json');layout[role]=name
        files.append({'path':name,'role':'config','size_bytes':r['size_bytes'],'sha256':r['sha256']})
    layout['rankers']={};trees={}
    for kind,filename in (('lgbm','model.txt'),('catboost','model.cbm')):
        base='private/stage5/evaluation/'+M.EVAL+'/cv/production_rankers/'+kind+'/'
        meta={'model_sha256':F.h('authored tree '+kind),'kind':kind,'reporting_fold':None,'expected_production_asset_sha256':bindings}
        md=add(base+'metadata.json',meta)
        manifest={'model':filename,'metadata_sha256':md['sha256'],'model_sha256':meta['model_sha256']}
        tm=add(base+'manifest.json',manifest)
        rel='rankers/'+kind;layout['rankers'][kind]=rel
        files += [{'path':rel+'/'+filename,'role':'model','size_bytes':64,'sha256':meta['model_sha256']},
            {'path':rel+'/metadata.json','role':'config','size_bytes':md['size_bytes'],'sha256':md['sha256']},
            {'path':rel+'/manifest.json','role':'config','size_bytes':tm['size_bytes'],'sha256':tm['sha256']}]
        trees[kind]={'manifest_sha256':tm['sha256'],'model_sha256':meta['model_sha256'],
            'actual_small_model_bytes_sha256_rechecked':True,'tree_model_bytes_returned':False}
    formal={'release_stage':'formal','formal_release_evidence_verified':True,'candidate_count':4236694,'files':files,'layout':layout}
    mf=add(formalbase+'stage5_bundle_manifest.json',formal,'formal_manifest')
    add('derived/production_tree_bytes_actual.json',{'status':'ACTUAL_PRODUCTION_TREE_BYTES_RECONCILED',
        'formal_manifest_sha256':mf['sha256'],'trees':trees})
    add('private/stage5/release/'+M.RUNTIME+'/dev-bundle/stage5_bundle_manifest.json',{'files':files})
    nbase='private/stage5/release/'+M.RUNTIME+'/native400/'
    nr=add(nbase+'stage5_offline_inference_report.json',{'status':'STAGE5_FULL_INFERENCE_COMPLETED','test_molecules':400,
        'actual_inference_molecules':400,'all_current_test_molecules_inferred':True,'public_commit_shortcut_used':False,
        'fallback_molecules':0,'actual_cuda_scoring_verified':True,'submission_sha256':F.h('actual fixture native csv'),
        'execution_environment':{'python_target_executed':'3.13','system_cuda_torch_preserved':True},
        'submission_validation':{'all_passed':True,'assertions_count':10,'assertions':{str(i):True for i in range(10)}}})
    np=add(nbase+'native400_actual_proof.json',{'inference_report_sha256':nr['sha256'],'native_network_isolation_verified':True,
        'fresh_learned_scores_executed_on_actual_cuda':True,'status':'STAGE5_ACTUAL_400_NATIVE_OFFLINE_INFERENCE_VERIFIED',
        'actual_400_assertions_passed':True,'child_exit_code':0})
    add(nbase+'probe_receipt.json',{'native_guard_proof_sha256':np['sha256'],'status':'STAGE5_FULL400_REPLAY_COMPLETED',
        'actual_molecules':400,'actual_native_ip_isolation_verified':True,'actual_spawn_inheritance_verified':True})
    add('derived/native400-submission-commitment.json',{'submission_csv':{'sha256':F.h('actual fixture native csv')}})
    # Generate a genuine 28000-line anonymous table with independently recomputed
    # arithmetic, while all scientific provenance remains clearly unit-only.
    rows=F.rows_fixture();buffer=io.StringIO();writer=__import__('csv').DictWriter(buffer,fieldnames=F.M.FIELDS)
    writer.writeheader();writer.writerows(rows);oof=buffer.getvalue().encode();oofsha=hashlib.sha256(oof).hexdigest()
    cvbase='private/stage5/evaluation/'+M.EVAL+'/cv/'
    inv.virtual(cvbase+'anonymous_oof.csv',oof,'anonymous_oof')
    report=F.report_fixture(rows,oofsha);rrow=add(cvbase+'stage5_cv_report.json',report,'private_cv_report')
    bridge={'format':'casmi26-stage5-private-hash-truth-bridge-v1','purpose':'post_evaluation_only_never_training_or_production_input',
        'anonymous_oof_sha256':oofsha,'cv_report_sha256':rrow['sha256'],
        'rows':[{'query_id_hash':F.h('fixture-query-'+str(i)),'truth_key':F.ik(i),'fold':i//250} for i in range(1250)]}
    brow=add('derived/private_hash_truth_bridge.json',bridge,'private_bridge')
    add('derived/hmac_alignment_actual.json',{'format':'casmi26-stage5-hmac-bridge-alignment-receipt-v1',
        'status':'ACTUAL_OOF_HMAC_ALIGNMENT_VERIFIED','anonymous_oof_sha256':oofsha,'cv_report_sha256':rrow['sha256'],
        'private_hash_join_sha256':brow['sha256'],'cv_input_sha256':F.h('input'),'ownfold_index_sha256':F.h('ownfold'),
        'verified_molecules':1250,'verified_query_views':2000,'verified_rows':28000,'methods':list(M.METHODS),
        'original_query_ids_returned':False,'hmac_key_material_returned':False,'audited_original_hmac_alignment':True,
        'alignment_module_sha256':M.COHORT_SHA})
    recovery=add_recovery_fixture(inv,plans,planbind,jobs,root,bindings['forward_checkpoints_sha256'])
    deployment=add_deployment_fixture(inv,plans,planbind,root,formal)
    add('derived/source_commitments.json',{'plans':planbind,'actual_job_success_closure':jobs,'R8_recovery':recovery,'deployment_recovery':deployment})
    if with_ready:
        complete_claim=True
        assets=[{k:r[k] for k in ('path','size_bytes','sha256')} for r in files]+[
            {'path':'stage5_bundle_manifest.json','size_bytes':mf['size_bytes'],'sha256':mf['sha256']}]
        inventory={'dataset_ref':'zgs6666/casmi26-stage5-clean-gpu-assets','bundle_manifest_sha256':mf['sha256'],'assets':assets}
        inventory_row=add('dataset/inventory.json',inventory,'dataset_inventory')
        add('dataset/ready_safe_projection.json',{'status':'DATASET_READY_INVENTORY_VERIFIED','dataset_version':1,'private':True,
            'server_sha256_verified':False,'inventory_raw_sha256':inventory_row['sha256'],'inventory_binding_sha256':M.digest(inventory),
            'bundle_manifest_sha256':mf['sha256']},'dataset_ready')
    m={'format':M.FORMAT,'collector_source_sha256':M.sha(M.__file__),'science_completion_verified':True,
        'private_archive_not_for_repository':True,'formal_bundle':{'formal_manifest_archive_path':formalbase+'stage5_bundle_manifest.json',
        'formal_manifest_sha256':mf['sha256']},'files':[inv.rows[n] for n in sorted(inv.rows)],
        'return_closure_complete':complete_claim,'dataset':{'complete':complete_claim},
        'status':'STAGE5_RETURN_CLOSURE_COMPLETE' if complete_claim else 'SCIENCE_EVIDENCE_PACKED_DATASET_PENDING'}
    mfpath=dump(tmp_path/'return_manifest.json',m);archive=tmp_path/'full.tar.gz'
    with tarfile.open(archive,'w:gz',format=tarfile.GNU_FORMAT) as tar:
        for name,raw in [('return_manifest.json',mfpath.read_bytes())]+list(inv.data.items()):
            ti=tarfile.TarInfo(name);ti.size=len(raw);tar.addfile(ti,io.BytesIO(raw))
    receipt=dump(tmp_path/'pack_receipt.json',{'format':M.FORMAT+'-pack-receipt','archive':M.evidence(archive),'manifest':M.evidence(mfpath)})
    return archive,mfpath,receipt


def test_end_to_end_pending_return_validates_real_anonymous_arithmetic_and_keeps_bridge_private(tmp_path):
    args=full_return_fixture(tmp_path)
    result=M.verify_archive(*args,tmp_path/'verified')
    assert result['status']=='VERIFIED_SCIENCE_RETURN_DATASET_PENDING' and result['return_closure_complete'] is False
    assert result['scientific_metrics_independently_recomputed'] is True and result['local_HMAC_recomputation_claimed'] is False
    public=tmp_path/'verified/public_payload'
    assert not (public/'private_hash_truth_bridge.json').exists()
    metric=M.read(public/'reports/stage5_metrics_actual.json')
    assert metric['population']['rows']==28000 and 'private_records' not in metric
    assert metric['all_missing_truth_and_empty_pool_rows_retained_as_zero'] is True
    assert (tmp_path/'verified/derived/private_hash_truth_bridge.json').is_file()


def test_complete_return_cannot_fake_missing_dataset_READY_after_all_science_proofs(tmp_path):
    args=full_return_fixture(tmp_path,complete_claim=True)
    with pytest.raises(M.Blocked,match='evidence_required'):M.verify_archive(*args,tmp_path/'verified')
    assert not (tmp_path/'verified').exists()


def test_final_ready_return_still_labels_uncomputed_reference_cohorts_pending(tmp_path):
    args=full_return_fixture(tmp_path,with_ready=True)
    result=M.verify_archive(*args,tmp_path/'verified')
    assert result['dataset_return_closure_complete'] is True
    assert result['status']=='VERIFIED_SCIENCE_RETURN_REFERENCE_COHORTS_PENDING'
    assert result['return_closure_complete'] is False and result['actual_reference_cohorts_recomputed'] is False


def test_full_local_verified_projection_with_real_reference_archive_and_synthetic_OOF(tmp_path):
    args=full_return_fixture(tmp_path,with_ready=True)
    root=PROJECT/'tests/fixtures/stage5_reference_cohorts'
    refs={'reference_audit':root/'pretraining-membership/public_msg_reference_membership_audit.json',
        'msg_tsv':root/'MassSpecGym1.5.tsv',
        'author_labels':root/'source/ms-pred-e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/data/spec_datasets/msg/labels.tsv',
        'project_root':PROJECT}
    if not all(p.exists() for p in refs.values()):pytest.skip('actual private reference inputs unavailable')
    result=M.verify_archive(*args,tmp_path/'verified',reference_args=refs)
    assert result['status']=='VERIFIED_STAGE5_RETURN_READY_FOR_ROOT' and result['return_closure_complete'] is True
    assert result['actual_reference_cohorts_recomputed'] is True and result['Kaggle_or_shutdown_success_claimed'] is False
    public=tmp_path/'verified/public_payload'
    cohort=M.read(public/'reports/stage5_reference_cohorts_actual.json')
    assert cohort['population']['NP']==250 and len(cohort['cohorts'])==11
    assert 'private_bridge' not in cohort and 'source_references' not in cohort


def tree_bytes_fixture(tmp_path):
    root=tmp_path/'remote';cv=root/'stage5/cv';bundle=root/'stage5/formal';bundle.mkdir(parents=True)
    maps={name:{'0':'a'*64} for name in ('retriever_checkpoints_sha256','formula_checkpoints_sha256','embedding_manifests_sha256')}
    maps['forward_checkpoints_sha256']={'iceberg':'b'*64,'glacier':'c'*64}
    config=dump(bundle/'runtime_config.json',{'model_score_binding':maps});files=[];rankers={}
    for kind,filename in (('lgbm','model.txt'),('catboost','model.cbm')):
        folder=cv/'production_rankers'/kind;folder.mkdir(parents=True)
        (folder/filename).write_bytes(b'AUTHORED_FAKE_TREE_BYTES_NEVER_ARCHIVED_'+kind.encode())
        meta={'model_sha256':M.sha(folder/filename),'kind':kind,'reporting_fold':None,
            'evaluation_mode':'production_own_fold_oof_fit_no_validation_metric','strict_nested':False,'unbiased_estimate_claimed':False,
            'training':{'training_data_sha256':'d'*64,'truth_candidate_injection':False},'expected_production_asset_sha256':maps}
        dump(folder/'metadata.json',meta)
        dump(folder/'manifest.json',{'model':filename,'model_sha256':meta['model_sha256'],'metadata_sha256':M.sha(folder/'metadata.json')})
        rankers[kind]='rankers/'+kind
        for leaf in (filename,'metadata.json','manifest.json'):
            files.append({'path':rankers[kind]+'/'+leaf,'role':'model' if leaf==filename else 'config',
                'sha256':M.sha(folder/leaf),'size_bytes':(folder/leaf).stat().st_size})
    mf=dump(bundle/'stage5_bundle_manifest.json',{'layout':{'runtime_config':'runtime_config.json','rankers':rankers},'files':files})
    formal={'formal_manifest_archive_path':'private/'+mf.relative_to(root).as_posix()}
    return root,cv,mf,formal


def test_pack_rehashes_real_small_tree_bytes_but_never_archives_them(tmp_path):
    root,cv,mf,formal=tree_bytes_fixture(tmp_path);inv=M.Inventory(root)
    proof=M.production_tree_evidence(cv,formal,inv)
    assert set(proof)=={'lgbm','catboost'}
    assert all(p['actual_small_model_bytes_sha256_rechecked'] is True and p['tree_model_bytes_returned'] is False for p in proof.values())
    assert set(inv.rows)=={'derived/production_tree_bytes_actual.json'}
    assert b'AUTHORED_FAKE_TREE_BYTES_NEVER_ARCHIVED' not in inv.data['derived/production_tree_bytes_actual.json']


def test_pack_blocks_tree_model_tamper_before_archive(tmp_path):
    root,cv,mf,formal=tree_bytes_fixture(tmp_path)
    (cv/'production_rankers/lgbm/model.txt').write_bytes(b'tampered')
    with pytest.raises(M.Blocked,match='production_tree_model'):M.production_tree_evidence(cv,formal,M.Inventory(root))
