#!/usr/bin/env python3
"""Build NEW local Stage5 R8 recovery operators from immutable reviewed bytes.

This builder performs no remote, API, launch, power or Git operation. Unknown
R8/compatibility hashes must be supplied after their actual production. It never
changes an original failed plan, context, receipt, source inventory or exit.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re

OLD_EVAL = 'a80d359866637bb4889226e907debdf9cc9f1b996282d856a8402579c2c1b20a'
OLD_EVAL_PLAN = 'a951a0f5ea7ad6ebe3fba6f96d5ba51ae9b430ffe54a7b755d3975f8f03cf95f'
OLD_RUNTIME = 'e5937dfc09d477b93e84e94422897bbf7dd762a1dbf143ff75aede156a3c3268'
OLD_FORMAL = '40218f103bae108aa761e34d922ba2e198e3adf3ba21e1df1ef062995cf90590'
OLD_R7 = '926007d95323e743154e6d65ea55b08d9f5f947e5630f57ea10ddcb8a6a63265'
OLD_WRAPPER = 'c3881ed8bc8fda9882e2822a6763a3084fe43b49c2ecbfaa9875b36aeda96037'
NEW_WRAPPER = '79680a4dade1aaa963c59ab472c06dc7ec16d0aa57ab3d8b24539ca38b6414c1'
OLD_FRAGMENT = '8c9af51195ba27a7a488c82c158cb8995ea8ce12b5d9785a400b27d095327859'
EVAL_PHASE = 'stage5-r8-eval-v3'
RUNTIME_PHASE = 'stage5-r8-release-runtime-v2'
FORMAL_PHASE = 'stage5-r8-formal-close-v2'
HEX = re.compile('[0-9a-f]{64}')

def require(v, reason):
    if not v: raise ValueError(reason)

def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def replace(text, old, new, *, count=None):
    require(old in text, 'immutable base pattern missing: '+old)
    if count is not None: require(text.count(old)==count, 'immutable base pattern count changed: '+old)
    return text.replace(old, new)

def base(path, expected):
    require(sha(path)==expected, 'original reviewed operator bytes changed')
    return Path(path).read_text()

def write_new(path, text):
    p=Path(path); require(not p.exists(), 'preserve existing generated operator; choose new output')
    p.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with p.open('x') as f: f.write(text)
    p.chmod(0o600)
    compile(text, str(p), 'exec')
    return {'path':str(p), 'sha256':sha(p), 'bytes':p.stat().st_size}

EVAL_RECOVERY = r'''
# Explicit R8 recovery overlay. These functions replace orchestration only;
# scientific driver/tensor/weights/cache bytes remain independently pinned.
_legacy_make_plan = make_plan
_legacy_load_plan = load_plan
_legacy_validate_operator_files = validate_operator_files
_legacy_full_contexts_phase = full_contexts_phase

RECOVERY_FORMAT = "stage5-r8-exact-context-adoption-v1"
OLD_EVAL_WRAPPER_SHA = "__OLD_EVAL__"
OLD_EVAL_PLAN_SHA = "__OLD_EVAL_PLAN__"
OLD_R7_INVENTORY_SHA = "__OLD_R7__"
OLD_FORWARD_WRAPPER_SHA = "__OLD_WRAPPER__"
NEW_FORWARD_WRAPPER_SHA = "__NEW_WRAPPER__"
ORIGINAL_SPEC_SHA = "490acd6f4efdeb0bf42839e70d74ff9b1666e8e7d025d331b7ead38231fcd7fe"

def recovery_pin(plan, name):
    row=plan["recovery"][name]
    require(isinstance(row,dict) and Path(row.get("path","")).is_absolute()
        and HEX.fullmatch(row.get("sha256","")), "Exact actual recovery pin required: "+name)
    return row

def verified_recovery_pin(plan, name):
    row=recovery_pin(plan,name); p=Path(row["path"])
    require(p.is_file() and not p.is_symlink() and sha(p)==row["sha256"], "Actual recovery input changed: "+name)
    return row

def load_plan(path, expected=None):
    plan=_legacy_load_plan(path,expected); root=Path(plan["root"]); s=root/"stage5"
    require(plan["phase_id"]=="stage5-r8-eval-v3" and plan["work"]==str(s/"evaluation"/plan["phase_id"]),
        "Dedicated NEW R8 evaluation work/phase required")
    require(plan["source"]==str(s/"source/repo-r8/casmi26")
        and plan["source_inventory"]==str(s/"source/stage5-source-r8.inventory.json"), "Exact new sealed R8 source required")
    recovery=plan.get("recovery",{})
    require(recovery.get("format")==RECOVERY_FORMAT and recovery.get("historical_folds")==[0,1,2,3]
        and recovery.get("recompute_folds")==[4], "Only exact historical F0-3 plus actual F4 restoration allowed")
    require(recovery.get("old_work")==str(s/"evaluation/stage5-r6-eval-v2"), "Exact original context producer scope required")
    for name in ("compatibility","historical_plan","historical_wrapper","r7_inventory"):
        recovery_pin(plan,name)
    require(recovery["historical_plan"]["sha256"]==OLD_EVAL_PLAN_SHA
        and recovery["historical_wrapper"]["sha256"]==OLD_EVAL_WRAPPER_SHA
        and recovery["r7_inventory"]["sha256"]==OLD_R7_INVENTORY_SHA, "Historical producer pin changed")
    additions=recovery.get("allowed_r8_source_additions")
    require(isinstance(additions,list) and len(additions)==len(set(additions))
        and all(isinstance(x,str) and x.startswith("casmi26/") and ".." not in Path(x).parts for x in additions),
        "Explicit exact R8 added source roster required")
    return plan

def make_plan(config, output):
    require(config.get("recovery",{}).get("format")==RECOVERY_FORMAT,
        "Actual compatibility/historical pins must be supplied before preparing recovery plan")
    return _legacy_make_plan(config,output)

def validate_compatibility(plan):
    row=verified_recovery_pin(plan,"compatibility"); value=read(row["path"])
    require(value.get("format")=="stage5-r8-wrapper-compatibility-actual-v1"
        and value.get("old_wrapper_sha256")==OLD_FORWARD_WRAPPER_SHA
        and value.get("new_wrapper_sha256")==NEW_FORWARD_WRAPPER_SHA
        and value.get("source_r7_inventory_sha256")==OLD_R7_INVENTORY_SHA
        and value.get("source_r8_inventory_sha256")==plan["source_inventory_sha256"], "Actual old/new wrapper and inventories must be disclosed")
    require(all(value.get(x) is True for x in ("actual_probe_completed","supported_numeric_path_unchanged",
        "empty_author_root_is_unavailable","genuine_backend_errors_propagate","binding_omits_wrapper_sha256_disclosed"))
        and value.get("old_contexts_executed_under_new_wrapper") is False,
        "Actual compatibility scope cannot claim historical contexts executed under R8")
    probe=value.get("actual_probe",{}); p=Path(probe.get("path",""))
    require(p.is_absolute() and p.is_file() and not p.is_symlink()
        and sha(p)==probe.get("sha256"), "Real separately pinned compatibility probe missing")
    return value

def validate_operator_files(plan):
    result=_legacy_validate_operator_files(plan)
    for name in ("historical_plan","historical_wrapper","r7_inventory"):
        verified_recovery_pin(plan,name)
    validate_compatibility(plan)
    old=read(plan["recovery"]["r7_inventory"]["path"]); new=read(plan["source_inventory"])
    additions=set(new)-set(old)
    require(additions==set(plan["recovery"]["allowed_r8_source_additions"])
        and not set(old)-set(new), "R8 inventory added/removed unreviewed source members")
    changed=[k for k in old if old[k]["sha256"]!=new[k]["sha256"]]
    require(changed==["casmi26/src/models/forward_sim_wrapper.py"]
        and old[changed[0]]["sha256"]==OLD_FORWARD_WRAPPER_SHA
        and new[changed[0]]["sha256"]==NEW_FORWARD_WRAPPER_SHA, "Only reviewed wrapper delta may change sealed R7 source")
    for name,item in new.items():
        require(name.startswith("casmi26/") and ".." not in Path(name).parts, "Unsafe source inventory member")
        p=Path(plan["source"])/name.removeprefix("casmi26/")
        require(p.is_file() and not p.is_symlink() and sha(p)==item["sha256"], "New R8 actual source bytes differ: "+name)
    return result

def verify_recovery_supervision(plan,step,pp,ph,bp,bh):
    spec=job_spec(plan,step,pp,ph,bp,bh); sp=Path(plan["jobs"])/(spec["job_id"]+".json")
    require(read(sp)==spec and not Path(spec["exit"]).exists(), "Actual unique unfinished supervisor spec required")
    parent=Path("/proc",str(os.getppid()),"cmdline").read_bytes().split(b"\0")
    require(str(Path(plan["source"])/"scripts/supervise_stage4_job.py").encode() in parent
        and str(sp).encode() in parent, "Actual unchanged supervisor child required")
    lock=Path(plan["gpu_lock"]); require(lock.is_file() and not lock.is_symlink(), "Actual regular shared GPU lock required")
    held=False
    for item in Path("/proc/self/fd").iterdir():
        try:
            fd=int(item.name)
            if os.path.samestat(os.fstat(fd),lock.stat()):
                fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB); held=True; break
        except (OSError,ValueError): pass
    require(held,"Actual inherited shared GPU lock required")
    deadline=time.monotonic()+10
    while True:
        heartbeat=read(spec["running"]) if Path(spec["running"]).is_file() else {}
        if heartbeat.get("child_pid")==os.getpid() and heartbeat.get("supervisor_pid")==os.getppid(): break
        require(time.monotonic()<deadline,"Actual running heartbeat must bind supervisor child")
        time.sleep(.05)
    require(heartbeat.get("status")=="RUNNING" and heartbeat.get("command_sha256")==command_digest(spec),
        "Actual running command binding required")
    return {"job_id":spec["job_id"],"command_sha256":command_digest(spec),
        "actual_unchanged_supervisor_child_verified":True,"inherited_shared_GPU_lock_verified":True}

def hardlink_original(source,target):
    source,target=Path(source),Path(target)
    require(source.is_file() and not source.is_symlink() and not target.exists()
        and not target.is_symlink(), "Preserve original/existing adoption input; no copy/overwrite")
    target.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    os.link(source,target)
    fd=os.open(target.parent,os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)
    require(os.path.samestat(source.stat(),target.stat()), "Exact original byte-preserving hardlink adoption failed")
    return {"historical":evidence(source),"adopted":evidence(target),
        "same_device_inode":True,"historical_producer_receipt_not_modified":True}

def prepare_phase(plan,paths):
    compatibility=validate_compatibility(plan); old=Path(plan["recovery"]["old_work"])
    original_spec=old/"evaluation-spec.json"; original_preparation=original_spec.with_suffix(".json.actual_receipt.json")
    require(sha(original_spec)==ORIGINAL_SPEC_SHA, "Original prepared spec bytes must remain unchanged")
    prepared=read(original_preparation)
    require(prepared.get("status")=="ACTUAL_EVALUATION_SPEC_PREPARED"
        and prepared["manifest"]["sha256"]==ORIGINAL_SPEC_SHA, "Actual original prepared-spec proof missing")
    old_prepare=read(old/"phase-receipts/prepare.actual.json")
    require(old_prepare.get("phase")=="prepare" and old_prepare.get("phase_completed_by_actual_execution") is True
        and old_prepare.get("plan_sha256")==OLD_EVAL_PLAN_SHA
        and old_prepare.get("wrapper_sha256")==OLD_EVAL_WRAPPER_SHA
        and old_prepare["result"]["prepared_spec"]["sha256"]==ORIGINAL_SPEC_SHA, "Actual successful historical preparation scope missing")
    jobs=Path(plan["jobs"]); failed_job="stage5-r6-eval-v2-full-contexts"
    failed_spec=read(jobs/(failed_job+".json")); failed_exit=read(jobs/(failed_job+".exit.json"))
    require(failed_spec.get("job_id")==failed_job and failed_exit.get("job_id")==failed_job
        and failed_exit.get("command_sha256")==command_digest(failed_spec)
        and failed_exit.get("status")=="FAILED" and failed_exit.get("exit_code")==1
        and failed_exit.get("child_returncode")==1, "Preserve actual original FAILED/1/child1 history")
    require(not (old/"full-contexts/features/outer_4.json").exists()
        and not (old/"full-contexts/features/outer_4.receipt.json").exists(), "Historical F4 unexpectedly exists; reconcile before recovery")
    links=[]
    # The original spec includes absolute cache paths and its digest is a core
    # binding. Never rewrite its source/output/cache fields for the new phase.
    links.append(hardlink_original(original_spec,paths["prepared_spec"]))
    links.append(hardlink_original(original_preparation,paths["prepared_spec"].with_suffix(".json.actual_receipt.json")))
    historical=[]
    for fold in (0,1,2,3):
        record=old/"full-contexts/features"/f"outer_{fold}.json"
        receipt=record.with_suffix(".receipt.json"); r=read(receipt)
        require(r.get("actual_cuda") is True and r.get("query_views")==2000
            and r.get("records_sha256")==sha(record) and r.get("producer",{}).get("outer_fold")==fold,
            "Actual original CUDA/full2000-view receipt invalid")
        adopted=paths["contexts"]/"features"/record.name
        historical.append({"fold":fold,"record":hardlink_original(record,adopted),
            "receipt":hardlink_original(receipt,adopted.with_suffix(".receipt.json")),
            "historical_binding_sha256":r["binding_sha256"],
            "historical_forward_wrapper_sha256":OLD_FORWARD_WRAPPER_SHA,
            "executed_under_new_wrapper":False})
    adoption={"format":RECOVERY_FORMAT,"status":"ORIGINAL_F0_F3_EXACT_BYTES_ADOPTED_PENDING_NEW_COLLECTOR_BINDING_CHECK",
        "original_spec":links[0],"original_preparation_receipt":links[1],"historical_contexts":historical,
        "historical_failed_exit_preserved":evidence(jobs/(failed_job+".exit.json")),
        "compatibility":evidence(plan["recovery"]["compatibility"]["path"]),
        "new_wrapper_sha256":NEW_FORWARD_WRAPPER_SHA,"original_context_producer_not_rewritten":True,
        "original_binding_omits_wrapper_sha256_disclosed":True,"new_collector_exact_binding_verified":False,
        "full_contexts_or_cv_completed":False}
    path=paths["work"]/"context-adoption.actual.json"; atomic_same(path,adoption)
    return {"prepared_spec":evidence(paths["prepared_spec"]),
        "preparation_receipt":evidence(paths["prepared_spec"].with_suffix(".json.actual_receipt.json")),
        "historical_context_adoption":evidence(path),"recomputed_fold_yet":False,
        "historical_contexts_executed_under_new_wrapper":False,"original_preparation_adopted_not_rerun":True}

def full_contexts_phase(plan,paths):
    adoption_path=paths["work"]/"context-adoption.actual.json"; adoption=read(adoption_path)
    require(not (paths["contexts"]/"features/outer_4.json").exists(), "F4 must be produced by this new collection execution")
    result=_legacy_full_contexts_phase(plan,paths)
    for item in adoption["historical_contexts"]:
        for key in ("record","receipt"):
            pair=item[key]; old=Path(pair["historical"]["path"]); adopted=Path(pair["adopted"]["path"])
            require(os.path.samestat(old.stat(),adopted.stat())
                and sha(old)==pair["historical"]["sha256"]==sha(adopted),
                "Historical context/receipt bytes or inode changed during actual binding reuse")
    # Unchanged collector compares each whole binding before accepting a cached
    # context. Reaching a real full report after this subprocess is the check,
    # not the preparation-time compatibility assertion by itself.
    result.update(historical_context_adoption=evidence(adoption_path),
        exact_historical_folds_binding_checked_by_unchanged_driver=[0,1,2,3],
        actually_restored_fold=4,historical_contexts_executed_under_new_wrapper=False,
        old_failed_job_changed_or_relabelled=False,
        new_fold4_record=evidence(paths["contexts"]/"features/outer_4.json"),
        new_fold4_receipt=evidence(paths["contexts"]/"features/outer_4.receipt.json"))
    return result
'''

def build_eval(path):
    text=base(path,OLD_EVAL)
    text=replace(text,'stage5-r6-evaluation-dag-plan-v1','stage5-r8-recovery-evaluation-dag-plan-v1',count=1)
    # Smoke keeps actual 24-query retrieval and all five contexts; only the
    # independent cache-disabled health replay now distinguishes declared
    # measurement support from precise author-root input admissibility.
    text=replace(text,'from src.models.forward_sim_wrapper import ForwardRequest, from_deployment_config',
        'from src.models.forward_sim_wrapper import ForwardRequest, from_deployment_config, iceberg_root_unavailable_reason',count=1)
    text=replace(text,'requests, unique = [], set()', 'requests, unique = [], set()\n    author_root_health_replay_exclusions = {}',count=1)
    text=replace(text,'                identity = tuple(request.__dict__.values())',
        '                root_reason = iceberg_root_unavailable_reason(request.smiles, simulators["iceberg"]._backend_args[2])\n'
        '                if root_reason:\n'
        '                    author_root_health_replay_exclusions[root_reason] = author_root_health_replay_exclusions.get(root_reason, 0) + 1\n'
        '                    continue\n'
        '                identity = tuple(request.__dict__.values())',count=1)
    text=replace(text,'"health_replay_jointly_supported_requests": len(requests)',
        '"health_replay_author_root_exclusions_not_retrieval_skips": author_root_health_replay_exclusions,\n'
        '        "health_replay_jointly_supported_requests": len(requests)',count=1)
    text=replace(text,'    deps = verify_dependencies(plan, step, plan_path, plan_sha, binding_path, binding_sha)',
        '    supervision = verify_recovery_supervision(plan, step, plan_path, plan_sha, binding_path, binding_sha)\n'
        '    deps = verify_dependencies(plan, step, plan_path, plan_sha, binding_path, binding_sha)',count=1)
    text=replace(text,'require(not paths["receipt"].exists(), "Existing actual phase proof requires launcher reconciliation, not re-execution")',
        'require(not paths["receipt"].exists() and not paths["failure"].exists(), "Preserve prior actual or failed phase; choose a new phase after failure")',count=1)
    text=replace(text,'"wrapper_sha256": sha(__file__), "actual_dependency_exits": deps,',
        '"wrapper_sha256": sha(__file__), "actual_supervision": supervision, "actual_dependency_exits": deps,',count=1)
    overlay=EVAL_RECOVERY
    for key,value in {'OLD_EVAL':OLD_EVAL,'OLD_EVAL_PLAN':OLD_EVAL_PLAN,'OLD_R7':OLD_R7,
                      'OLD_WRAPPER':OLD_WRAPPER,'NEW_WRAPPER':NEW_WRAPPER}.items():
        overlay=overlay.replace('__'+key+'__',value)
    return replace(text,'def main(argv=None):',overlay+'\n\ndef main(argv=None):',count=1)

def recovery_fragment(text, fragment_sha, fragment_count, fragment_name):
    require(HEX.fullmatch(fragment_sha or '') and fragment_sha!=OLD_FRAGMENT,
        'New actual expanded recovery-proof fragment SHA required')
    require(type(fragment_count) is int and fragment_count>=24,
        'All original21 plus at least compatibility/snapshot/probe assets required')
    require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]+\.json',fragment_name or '')
        and fragment_name!='compliance_evidence_assets_r4_actual.json', 'New explicit fragment filename required')
    text=replace(text,OLD_FRAGMENT,fragment_sha,count=1)
    text=replace(text,'compliance_evidence_assets_r4_actual.json',fragment_name,count=1)
    require('==21' in text,'Original exact-count guard missing')
    text=text.replace('==21','=='+str(fragment_count))
    # Descriptions change together with the exact new roster count. Unknown
    # assets are still blocked by release-helper role rules and formal gate.
    text=text.replace('new21','recovery'+str(fragment_count)).replace('new_21','recovery_'+str(fragment_count))
    text=text.replace('compliance_21_asset','compliance_'+str(fragment_count)+'_asset')
    return text

def build_runtime(path, r8_inventory_sha, fragment_sha=None, fragment_count=None, fragment_name=None):
    require(HEX.fullmatch(r8_inventory_sha), 'Actual R8 inventory SHA required')
    text=base(path,OLD_RUNTIME)
    for old,new in [('stage5-r7-release-runtime', 'stage5-r8-release-runtime'),
        ('stage5-r6-eval-v2',EVAL_PHASE),('repo-r7','repo-r8'),('stage5-source-r7','stage5-source-r8'),
        (OLD_R7,r8_inventory_sha)]: text=replace(text,old,new)
    text=replace(text,'SOURCE_PINS = {',
        'SOURCE_PINS = {\n'
        " 'src/models/forward_sim_wrapper.py': '"+NEW_WRAPPER+"',\n"
        " 'src/models/stage5_iceberg_tensor.py': '7cc84bd8711a696aa224c62a56f149af56616334545fb8908be88bd32c7c1353',\n"
        " 'src/models/stage5_glacier_tensor.py': 'f03f771403816719ce30aff22ece440c6cbd54964e1e55153e90124f3f3cc716',",count=1)
    # v1 old work becomes a new v2 identity; no old dependency exit is changed.
    if 'stage5-r8-release-runtime-v1' in text:
        text=replace(text,'stage5-r8-release-runtime-v1',RUNTIME_PHASE)
    return recovery_fragment(text,fragment_sha,fragment_count,fragment_name)

def build_formal(path, r8_inventory_sha, runtime_sha, runtime_plan_sha,
                 fragment_sha=None, fragment_count=None, fragment_name=None):
    require(all(HEX.fullmatch(x) for x in (r8_inventory_sha,runtime_sha,runtime_plan_sha)), 'Actual new runtime/source pins required')
    text=base(path,OLD_FORMAL)
    for old,new in [('stage5-r7-formal-close','stage5-r8-formal-close'),
        ('stage5-r7-release-runtime-v1',RUNTIME_PHASE),('stage5-r6-eval-v2',EVAL_PHASE),
        ('repo-r7','repo-r8'),('stage5-source-r7','stage5-source-r8'),(OLD_R7,r8_inventory_sha),
        (OLD_RUNTIME,runtime_sha),('444d4eb915a39e69e19fe40a1fd4c26969b655009e79faf914f0dd8b515b2ec9',runtime_plan_sha)]:
        text=replace(text,old,new)
    return recovery_fragment(text,fragment_sha,fragment_count,fragment_name)

def eval_config(original, operator_sha, r8_inventory_sha, compatibility, allowed_additions):
    """Return preparation-only input; descriptors are actual pins, not success."""
    require(HEX.fullmatch(operator_sha) and HEX.fullmatch(r8_inventory_sha),'Actual new operator/inventory pins required')
    require(Path(compatibility.get('path','')).is_absolute() and HEX.fullmatch(compatibility.get('sha256','')),
        'Actual compatibility descriptor required')
    d=json.loads(json.dumps(original));r=Path(d['root']);s=r/'stage5'
    d.update(phase_id=EVAL_PHASE,source=str(s/'source/repo-r8/casmi26'),
        source_inventory=str(s/'source/stage5-source-r8.inventory.json'),source_inventory_sha256=r8_inventory_sha,
        work=str(s/'evaluation'/EVAL_PHASE),wrapper={'path':str(s/'runtime/operator_scripts'/(operator_sha+'.py')),'sha256':operator_sha})
    d['recovery']={'format':'stage5-r8-exact-context-adoption-v1','old_work':str(s/'evaluation/stage5-r6-eval-v2'),
        'historical_folds':[0,1,2,3],'recompute_folds':[4],'allowed_r8_source_additions':list(allowed_additions),
        'compatibility':compatibility,
        'historical_plan':{'path':str(s/'runtime/evaluation-plans/stage5-r6-eval-v2.json'),'sha256':OLD_EVAL_PLAN},
        'historical_wrapper':{'path':str(s/'runtime/operator_scripts'/(OLD_EVAL+'.py')),'sha256':OLD_EVAL},
        'r7_inventory':{'path':str(s/'source/stage5-source-r7.inventory.json'),'sha256':OLD_R7}}
    return d

def runtime_config(original, operator_sha, r8_inventory_sha, fragment):
    require(HEX.fullmatch(operator_sha) and HEX.fullmatch(r8_inventory_sha),'Actual new operator/inventory pins required')
    require(Path(fragment.get('path','')).is_absolute() and HEX.fullmatch(fragment.get('sha256','')),'Actual fragment descriptor required')
    d=json.loads(json.dumps(original));r=Path(d['root']);s=r/'stage5'
    d.update(phase_id=RUNTIME_PHASE,source=str(s/'source/repo-r8/casmi26'),
        source_inventory=str(s/'source/stage5-source-r8.inventory.json'),source_inventory_sha256=r8_inventory_sha,
        work=str(s/'release'/RUNTIME_PHASE),evaluation_work=str(s/'evaluation'/EVAL_PHASE),
        wrapper={'path':str(s/'runtime/operator_scripts'/(operator_sha+'.py')),'sha256':operator_sha},
        compliance_assets_fragment=fragment['path'],compliance_assets_fragment_sha256=fragment['sha256'])
    return d

def formal_config(original, operator_sha, r8_inventory_sha, runtime_operator_sha, runtime_plan,
                  finalizer, source_context, fragment):
    require(all(HEX.fullmatch(x) for x in (operator_sha,r8_inventory_sha,runtime_operator_sha)), 'Actual new formal pins required')
    for x in (runtime_plan,finalizer,source_context,fragment):
        require(Path(x.get('path','')).is_absolute() and HEX.fullmatch(x.get('sha256','')), 'Actual final artifact descriptor required')
    d=json.loads(json.dumps(original));r=Path(d['root']);s=r/'stage5'
    d.update(phase_id=FORMAL_PHASE,source=str(s/'source/repo-r8/casmi26'),work=str(s/'release'/FORMAL_PHASE),
        runtime_work=str(s/'release'/RUNTIME_PHASE),runtime_plan=runtime_plan,
        source_inventory={'path':str(s/'source/stage5-source-r8.inventory.json'),'sha256':r8_inventory_sha},
        base_operator={'path':str(s/'runtime/operator_scripts'/(runtime_operator_sha+'.py')),'sha256':runtime_operator_sha},
        evaluation_work=str(s/'evaluation'/EVAL_PHASE),wrapper={'path':str(s/'runtime/operator_scripts'/(operator_sha+'.py')),'sha256':operator_sha},
        finalizer=finalizer,source_context=source_context,compliance_assets_fragment=fragment)
    return d

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--kind',choices=('eval','runtime','formal'),required=True)
    p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--r8-inventory-sha256');p.add_argument('--runtime-sha256');p.add_argument('--runtime-plan-sha256')
    p.add_argument('--fragment-sha256');p.add_argument('--fragment-count',type=int);p.add_argument('--fragment-filename')
    a=p.parse_args(argv)
    if a.kind=='eval':text=build_eval(a.base)
    elif a.kind=='runtime':text=build_runtime(a.base,a.r8_inventory_sha256 or '',a.fragment_sha256,a.fragment_count,a.fragment_filename)
    else:text=build_formal(a.base,a.r8_inventory_sha256 or '',a.runtime_sha256 or '',a.runtime_plan_sha256 or '',
        a.fragment_sha256,a.fragment_count,a.fragment_filename)
    result=write_new(a.output,text)
    print(json.dumps({'status':'NEW_OPERATOR_PREPARED_ONLY','operator':result,'launched':False,'scientific_completion_claimed':False},sort_keys=True))
    return 0

if __name__=='__main__':raise SystemExit(main())
