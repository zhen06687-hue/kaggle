"""Small authored contract fixtures, never evidence of scientific execution."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import pytest

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
s=importlib.util.spec_from_file_location('stage5_small_return_v5_tests',PROJECT/'scripts/collect_stage5_small_return_v5.py')
M=importlib.util.module_from_spec(s);s.loader.exec_module(M)


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(M.canonical(value)+b'\n')
    return {'path':str(path),'sha256':M.sha(path),'size_bytes':path.stat().st_size}


@pytest.fixture
def preflight(tmp_path,monkeypatch):
    root=tmp_path/'compute';stage=root/'stage5';base=stage/'preflight/full-lineage-preflight-v3'
    h=lambda v:hashlib.sha256(v.encode()).hexdigest()
    devrows=[{'path':'authored/'+str(i),'role':'proof','size_bytes':1,'sha256':h(str(i))} for i in range(385)]
    dev={'files':devrows};devsha=h('authored measured manifest');monkeypatch.setattr(M,'MEASURED_DEV_MANIFEST_SHA',devsha)
    formal={'root':str(root),'source_context':{'sha256':h('candidate')},'gate':{'sha256':h('stock gate')}}
    plans=[{'root':str(root)},{},formal]
    spec={'job_id':'stage5-r8-full-lineage-preflight-v3','command':['python','authored.py'],
        'cwd':str(root),'smoke_only':False,'deps':[]}
    sp=write(stage/'runtime/jobs/stage5-r8-full-lineage-preflight-v3.json',spec);command=M.command_digest(spec)
    terminal=write(stage/'runtime/jobs/stage5-r8-full-lineage-preflight-v3.exit.json',{'job_id':spec['job_id'],
        'status':'SUCCEEDED','exit_code':0,'child_returncode':0,'command_sha256':command})
    review=write(base/'review.json',{'authored_small_review':True});context=write(base/'context.json',{'authored':True})
    roster=devrows+[{'path':'extra/'+str(i),'role':'proof','size_bytes':1,'sha256':h('x'+str(i))} for i in range(3)]
    gate=write(base/'gate.json',{'status':'STAGE5_COMPLIANCE_AUDITED','all_actual_bytes_sha256_checked_once':True,
        'subject_dev_manifest_sha256':devsha,'audit_script_sha256':formal['gate']['sha256'],
        'asset_review_sha256':review['sha256'],'actual_asset_roster_sha256':h('roster'),'audited_assets':roster,
        'no_direct_proprietary_nist_assets':True,'absolute_zero_indirect_nist_claim':False})
    p={'status':'STAGE5_FULL_LINEAGE_PREFLIGHT_ACTUAL_MACHINE_GATE_PASSED','actual_checked_roster_assets':388,
        'actual_all_asset_bytes_checked_once_in_this_gate':True,'science_or_native400_rerun':False,
        'formal_phase_success_claimed':False,'candidate_source_context':formal['source_context'],
        'actual_gate_script_sha256':formal['gate']['sha256'],
        'actual_child_exits':[{'actual_exit_code':0} for _ in range(3)],'commands':[{'actual_exit_code':0} for _ in range(3)],
        'actual_supervision':{'spec':sp,'command_sha256':command,'inherited_main_GPU_lock_verified':True},
        'actual_completed_context':context,'actual_asset_review':review,'compliance':gate,'actual_asset_roster_sha256':h('roster')}
    pd=write(base/'receipt.json',p);formal['full_lineage_preflight_receipt']=pd;formal['full_lineage_preflight_exit']=terminal
    monkeypatch.setattr(M,'FULL_PREFLIGHT_SHA',pd['sha256']);monkeypatch.setattr(M,'FULL_PREFLIGHT_EXIT_SHA',terminal['sha256'])
    old='stage5-r8-formal-close-v4';job=old+'-machine-gate';op=write(stage/'runtime/release-plans'/(old+'.json'),{'phase_id':old})
    os={'job_id':job,'command':['python','authored_old_failed.py'],'cwd':str(root),'smoke_only':False,'deps':[]}
    write(stage/'runtime/jobs'/(job+'.json'),os)
    oe=write(stage/'runtime/jobs'/(job+'.exit.json'),{'job_id':job,'status':'FAILED','exit_code':78,
        'child_returncode':78,'command_sha256':M.command_digest(os)})
    of=write(stage/'release'/old/'phase-receipts/machine-gate.failed.json',{'status':'FORMAL_CLOSE_PHASE_BLOCKED',
        'compliance_or_formal_success_claimed':False})
    for name,value in (('FORMAL4_PLAN_SHA',op['sha256']),('FORMAL4_EXIT_SHA',oe['sha256']),('FORMAL4_PHASE_SHA',of['sha256'])):
        monkeypatch.setattr(M,name,value)
    files=[{'path':'cache/'+str(i),'size_bytes':1 if i<11 else 534838,'sha256':h('cache'+str(i)),
        'same_inode_preserved':True} for i in range(12)]
    cache=write(base/'cache.json',{'status':'EXACT_TWELVE_UNLISTED_NUMBA_CACHE_FILES_PRESERVED_OUTSIDE_BUNDLE',
        'total_bytes':534849,'files':files,'all_preserved_files_fresh_sha256_verified':True,
        'original_385_listed_asset_stats_unchanged':True,'original_manifest_sha256_unchanged':devsha,
        'files_deleted':False,'scientific_code_models_data_or_results_modified':False})
    formal['unlisted_runtime_cache_preservation']=cache
    return {'root':root,'plans':plans,'formal':formal,'p':p,'pd':pd,'gate':gate,'terminal':terminal,
        'cache':cache,'dev':dev,'monkeypatch':monkeypatch}


def check(case):return M.final_preflight_inputs(case['plans'],lambda p:p,case['dev'])


def rewrite(case,descriptor,value,pin=None):
    p=Path(descriptor['path']);d=write(p,value);descriptor.update(d)
    if pin:case['monkeypatch'].setattr(M,pin,d['sha256'])


def test_exact_final_plan_and_default_no_operations(capsys):
    assert M.FORMAL=='stage5-r8-formal-close-v5' and M.FORMAT=='casmi26-stage5-small-return-v5'
    assert M.ACTUAL_PLAN_SHAS[M.FORMAL]=='00adc2737b4b3e79d02df8e17d247f3fd379dd602cb21469a1956d353682108f'
    assert M.main(['plan'])==0
    assert json.loads(capsys.readouterr().out)['no_network_or_scientific_task_executed'] is True
    with pytest.raises(M.Blocked):M.main(['pack'])


def test_full_preflight_is_separate_from_formal_phase_success(preflight):
    selected,result=check(preflight)
    assert result['actual_child_exit_codes']==[0,0,0] and result['actual_checked_assets']==388
    assert result['historical_formal4_failure_is_success_dependency'] is False
    assert all(not p.endswith(('.npy','.pt','.nbc','.nbi')) for p in selected)


@pytest.mark.parametrize('kind',['count','pending','candidate','child','claim_formal','rerun','bytes_not_checked'])
def test_preflight_pending_partial_or_wrong_candidate_cannot_pass(preflight,kind):
    c=preflight;p=copy.deepcopy(c['p'])
    if kind=='count':p['actual_checked_roster_assets']=3
    elif kind=='pending':p['status']='PENDING_FULL_GATE'
    elif kind=='candidate':p['candidate_source_context']={'sha256':'0'*64}
    elif kind=='child':p['actual_child_exits'][2]['actual_exit_code']=78
    elif kind=='claim_formal':p['formal_phase_success_claimed']=True
    elif kind=='rerun':p['science_or_native400_rerun']=True
    else:p['actual_all_asset_bytes_checked_once_in_this_gate']=False
    rewrite(c,c['pd'],p,'FULL_PREFLIGHT_SHA')
    with pytest.raises(M.Blocked,match='actual_full388'):check(c)


@pytest.mark.parametrize('kind',['exit78','child78','command','not_succeeded'])
def test_real_preflight_supervisor_exit_is_required(preflight,kind):
    c=preflight;d=M.read(c['terminal']['path'])
    if kind=='exit78':d['exit_code']=78
    elif kind=='child78':d['child_returncode']=78
    elif kind=='command':d['command_sha256']='0'*64
    else:d['status']='RUNNING'
    rewrite(c,c['terminal'],d,'FULL_PREFLIGHT_EXIT_SHA')
    with pytest.raises(M.Blocked,match='actual_preflight_success_exit'):check(c)


@pytest.mark.parametrize('kind',['roster','lost_old_asset','no_fullhash','wrong_gate','absolute_nist'])
def test_stock_gate_and_all_original385_assets_are_required(preflight,kind):
    c=preflight;g=M.read(c['gate']['path'])
    if kind=='roster':g['audited_assets'].pop()
    elif kind=='lost_old_asset':g['audited_assets'][0]['sha256']='0'*64
    elif kind=='no_fullhash':g['all_actual_bytes_sha256_checked_once']=False
    elif kind=='wrong_gate':g['audit_script_sha256']='0'*64
    else:g['absolute_zero_indirect_nist_claim']=True
    rewrite(c,c['gate'],g);p=copy.deepcopy(c['p']);p['compliance']=c['gate'];rewrite(c,c['pd'],p,'FULL_PREFLIGHT_SHA')
    with pytest.raises(M.Blocked):check(c)


@pytest.mark.parametrize('kind',['deleted','changed','count','sum'])
def test_unlisted_cache_preservation_is_exact_and_never_deletion(preflight,kind):
    c=preflight;d=M.read(c['cache']['path'])
    if kind=='deleted':d['files_deleted']=True
    elif kind=='changed':d['original_385_listed_asset_stats_unchanged']=False
    elif kind=='count':d['files'].pop()
    else:d['total_bytes']=1
    rewrite(c,c['cache'],d)
    with pytest.raises(M.Blocked,match='exact12'):check(c)


def test_formal4_history_cannot_be_relabelled_succeeded(preflight):
    c=preflight;p=c['root']/'stage5/runtime/jobs/stage5-r8-formal-close-v4-machine-gate.exit.json'
    d=M.read(p);d.update(status='SUCCEEDED',exit_code=0,child_returncode=0);pin=write(p,d)
    c['monkeypatch'].setattr(M,'FORMAL4_EXIT_SHA',pin['sha256'])
    with pytest.raises(M.Blocked,match='actual_formal4_FAILED78'):check(c)


def test_guarded_reference_typing_missing_proof_never_counts_as_actual_gate(tmp_path):
    with pytest.raises(M.Blocked):M.cf_typing_inputs([{'root':str(tmp_path)},{},{}],lambda p:p,{})


def test_final_phase_failure_cannot_enter_success_closure(tmp_path):
    with pytest.raises(M.Blocked,match='failed_formal4'):
        M.final_lineage_evidence([{}, {}, {}],M.Inventory(tmp_path),{'stage5-r8-formal-close-v4-machine-gate':{}})
