import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[1]/'scripts'

def load(name):
    p=ROOT/(name+'.py');s=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

B=load('stage5_delivery30_bridge')

def manifests():
    names=list(B.rename_map())+['membership_ancestry/manifest.json','models/retriever.pt','src/inference/stage5_runtime.py']
    names += ['extra/'+str(i) for i in range(385-len(names))]
    rows=[{'path':name,'role':'source' if name.startswith('src/') else 'bulk','size_bytes':42,
        'sha256':B.OLD_ANCESTRY_SHA if name=='membership_ancestry/manifest.json' else hashlib.sha256(name.encode()).hexdigest()} for name in names]
    old={'files':rows,'layout':{'training_membership_ancestry':{'root':'membership_ancestry','manifest_sha256':B.OLD_ANCESTRY_SHA}},
        'created_at_utc':'before','candidate_count':4236694,'model_scope':'5fold_ensemble','release_stage':'development_rehearsal'}
    new=copy.deepcopy(old);new['created_at_utc']='after'
    for r in new['files']:
        r['path']=B.rename_map().get(r['path'],r['path'])
        if r['path']=='membership_ancestry/manifest.json':r['sha256']='a'*64;r['size_bytes']=43
    new['layout']['training_membership_ancestry']['manifest_sha256']='a'*64
    return old,new

def test_exact_transport_delta_is_allowed_but_not_full_execution():
    old,new=manifests();r=B.compare_manifests(old,new)
    assert r['renamed_compressed_files']==11 and r['changed_payload_files']==1
    assert 'actual_400_assertions_passed' not in r

@pytest.mark.parametrize('change',[
    lambda n:n['files'].__setitem__(-1,{**n['files'][-1],'sha256':'b'*64}),
    lambda n:n['files'].__setitem__(-1,{**n['files'][-1],'role':'model'}),
    lambda n:n['files'].__setitem__(-1,{**n['files'][-1],'size_bytes':43}),
    lambda n:n['files'].__setitem__(-1,{**n['files'][-1],'edge_digest':'unexpected'}),
    lambda n:n['files'].pop(),
    lambda n:n['files'].append(copy.deepcopy(n['files'][-1])),
    lambda n:n.__setitem__('candidate_count',4230315),
    lambda n:n.__setitem__('model_scope','single_fold'),
    lambda n:n.__setitem__('invented_approval',True),
    lambda n:n['layout'].__setitem__('catalog','changed'),
    lambda n:n['files'].__setitem__(0,{**n['files'][0],'path':'changed.gz.bin'}),
])
def test_any_non_delivery_mutation_is_rejected(change):
    old,new=manifests();change(new)
    with pytest.raises(ValueError):B.compare_manifests(old,new)

def test_ancestry_only_exact_names_may_change():
    old={'producer_source_sha256':'x','files':{},'folds':[]}
    for f in range(5):
        old['folds'].append({'fold':f,'parent_pool':f'fold_{f}/parent_pool.json.gz','child_pool':f'fold_{f}/child_pool.json.gz'})
        for kind in ('parent','child'):old['files'][f'fold_{f}/{kind}_pool.json.gz']={'sha256':str(f)*64,'size_bytes':12}
    new=copy.deepcopy(old);new['files']={k+'.bin':copy.deepcopy(v) for k,v in old['files'].items()}
    for row in new['folds']:
        for kind in ('parent','child'):row[kind+'_pool']+='.bin'
    assert B.compare_ancestry(old,new)
    new['files']['fold_0/parent_pool.json.gz.bin']['sha256']='b'*64
    with pytest.raises(ValueError):B.compare_ancestry(old,new)

def test_actual_private_old_new_manifest_contract_when_available():
    old=ROOT/'r8_v3_dev_manifest_actual_return_r1/stage5/release/stage5-r8-release-runtime-v3/dev-bundle/stage5_bundle_manifest.json'
    new=ROOT/'r8_user30_retirement_and_newdev_actual_return_r1/stage5/release/stage5-r8-release-runtime-v4/dev-bundle/stage5_bundle_manifest.json'
    if not old.exists() or not new.exists():pytest.skip('private actual manifests are not public fixtures')
    assert B.sha(old)==B.OLD_DEV_SHA
    assert B.sha(new)=='5eacf808f4b67037660147ee43ed9832b8d3d8c592ed49741b3ac7e32df72bc5'
    assert B.compare_manifests(B.read(old),B.read(new))['development_assets']==385

def test_historical400_cannot_be_relabelled_to_new_subject(tmp_path):
    p=tmp_path/'stage5-r8-release-runtime-v3/native400';p.mkdir(parents=True)
    (p/'native400_actual_proof.json').write_text(json.dumps({'status':'STAGE5_ACTUAL_400_NATIVE_OFFLINE_INFERENCE_VERIFIED',
        'actual_400_assertions_passed':True,'child_exit_code':0,'bundle_manifest_sha256':'new'}))
    for name in ('stage5_offline_inference_report.json','probe_receipt.json'):(p/name).write_text('{}')
    with pytest.raises(ValueError,match='actual_historical400_old_subject_native_proof_required'):B.verify_historical400(p)

def test_new30_may_not_claim400(tmp_path):
    p=tmp_path/'stage5-r8-opaque-deployment30-v1';p.mkdir()
    f=p/'deployment30_actual_receipt.json';f.write_text(json.dumps({'format':'casmi26-stage5-deployment30-receipt-v1',
        'status':'STAGE5_DEPLOYMENT30_REPLAY_COMPLETED','actual_molecules':400}))
    with pytest.raises(ValueError,match='actual30_scope'):B.verify_deployment30(f,'a'*64,'b'*64)

def test_formal_adapter_fresh_plan_and_three_plus_historical_scope(tmp_path):
    m=load('stage5_opaque_formal_close_after_deployment30_remote');root=Path('/root/autodl-tmp/casmi26');s=root/'stage5'
    config={'root':str(root),'phase_id':'stage5-r8-formal-close-v7-30'}
    for key in ('wrapper','finalizer','review_builder','gate','source_context','deployment30_receipt','deployment30_operator'):
        config[key]={'path':'/actual/'+key,'sha256':m.FINALIZER_SHA if key=='finalizer' else 'a'*64}
    path=tmp_path/'plan.json';m.make_plan(config,path);plan=m.load_plan(path)
    paths=m.paths(plan,'machine-gate')
    assert paths['native']==s/'release/stage5-r8-release-runtime-v3/native400'
    assert paths['dev']==s/'release/stage5-r8-release-runtime-v4/dev-bundle'
    assert m.EXTERNAL[0]=='stage5-r8-opaque-deployment30-v1'
    command=m.job_spec(plan,'machine-gate',path,'a'*64,'/actual/binding','b'*64)
    assert command['deps'][0]['exit_path'].endswith('stage5-r8-opaque-deployment30-v1.exit.json')
    config['phase_id']='stage5-r8-formal-close-v6'
    with pytest.raises(ValueError):m.make_plan(config,tmp_path/'wrong.json')
