"""Small synthetic delivery records; no science execution or API calls."""
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace
import gzip
import pytest

P=Path(__file__).resolve().parents[1]/'scripts/collect_stage5_deployment30_return_v1.py'
s=importlib.util.spec_from_file_location('_test_stage5_deployment30_return',P)
c=importlib.util.module_from_spec(s);s.loader.exec_module(c)


def thirty():
    report={'status':'STAGE5_FULL_INFERENCE_COMPLETED','test_molecules':30,'actual_inference_molecules':30,
        'fallback_molecules':0,'actual_cuda_scoring_verified':True,'public_commit_shortcut_used':False,
        'all_current_test_molecules_inferred':True,'submission_validation':{'all_passed':True,'assertions_count':10,
        'assertions':{str(i):True for i in range(10)}},'execution_environment':{'python_target_executed':'3.13',
        'system_cuda_torch_preserved':True},'submission_sha256':'c'*64}
    proof={'format':'casmi26-stage5-native-deployment30-proof-v1','status':'STAGE5_ACTUAL_30_NATIVE_DEPLOYMENT_VERIFIED',
        'actual_molecules':30,'actual_30_assertions_passed':True,'actual_400_assertions_passed':False,
        'native_network_isolation_verified':True,'bundle_manifest_sha256':'a'*64,'inference_report_sha256':'b'*64,
        'submission_sha256':'c'*64,'actual_formula_queries':30,'formula_failure_queries':0,
        'formula_ensemble_successful_models_distribution':{'5':30},
        'formula_ensemble_status_counts_by_fold':{str(i):{'ok':30} for i in range(5)},
        'fresh_learned_scores_executed_on_actual_cuda':True}
    receipt={'format':'casmi26-stage5-deployment30-receipt-v1','status':'STAGE5_DEPLOYMENT30_REPLAY_COMPLETED',
        'actual_molecules':30,'actual_child_exit_code':0,'actual_new400_inference_executed':False,
        'native_proof':{'sha256':'d'*64},'report':{'sha256':'b'*64},'manifest':{'sha256':'a'*64},
        'whole_fresh_process_wall_seconds':123.5}
    return receipt,report,proof


def validate30(triple):
    return c.validate_deployment30(*triple,manifest_sha='a'*64,report_sha='b'*64,proof_sha='d'*64)


def test_thirty_scope_is_honest_and_actual_timing_preserved():
    result=validate30(thirty())
    assert result['actual_molecules']==30 and result['actual_new400_inference_executed'] is False
    assert result['whole_wall_seconds']==123.5
    assert result['historical_full400_is_separate_old_layout_evidence'] is True


@pytest.mark.parametrize('index,key,value',[
    (0,'actual_molecules',400),(0,'actual_new400_inference_executed',True),(0,'actual_child_exit_code',143),
    (1,'actual_inference_molecules',3),(1,'test_molecules',400),(1,'fallback_molecules',27),
    (1,'actual_cuda_scoring_verified',False),(1,'all_current_test_molecules_inferred',False),
    (1,'public_commit_shortcut_used',True),(2,'actual_400_assertions_passed',True),
    (2,'actual_30_assertions_passed',False),(2,'native_network_isolation_verified',False),
    (2,'bundle_manifest_sha256','e'*64),(2,'inference_report_sha256','e'*64),
    (2,'actual_formula_queries',29),(2,'formula_failure_queries',1),
    (2,'formula_ensemble_successful_models_distribution',{'4':30}),
    (2,'formula_ensemble_status_counts_by_fold',{'0':{'ok':30}}),
    (2,'fresh_learned_scores_executed_on_actual_cuda',False),
    (0,'whole_fresh_process_wall_seconds',None),(0,'whole_fresh_process_wall_seconds',-1),
    (0,'whole_fresh_process_wall_seconds',float('nan')),(0,'whole_fresh_process_wall_seconds',True),
])
def test_thirty_proof_cannot_pass_wrong_scope_or_incomplete_execution(index,key,value):
    records=thirty();records[index][key]=value
    with pytest.raises(c.Blocked):validate30(records)


def test_ten_assertions_must_each_have_actual_true_value():
    values=thirty();values[1]['submission_validation']['assertions']['0']=1
    with pytest.raises(c.Blocked):validate30(values)


def dataset():
    mf={'format':'casmi26-stage5-loose-offline-v1','release_stage':'formal','formal_release_evidence_verified':True,
        'candidate_count':4236694,'model_scope':'5fold_ensemble',
        'files':[{'path':f'synthetic/{i}.json','size_bytes':i,'sha256':hashlib.sha256(str(i).encode()).hexdigest()} for i in range(389)]}
    inventory={'dataset_ref':c.REF,'public':False,'bundle_manifest_sha256':'a'*64,
        'assets':[*mf['files'],{'path':'stage5_bundle_manifest.json','size_bytes':1234,'sha256':'a'*64}]}
    ready={'format':'casmi26-stage5-private-dataset-ready-receipt-v2','status':'DATASET_READY_INVENTORY_VERIFIED',
        'dataset_ref':c.REF,'dataset_version':2,'expected_base_version':1,'private':True,
        'delete_old_versions':False,'server_sha256_verified':False,'server_file_sizes_verified':True,
        'source_local_full_sha256_verified_for_all_leaves':True,'independent_gcs_size_md5_verified_for_all_leaves':True,
        'original_v1_failure_and_journal_preserved':True,'bundle_manifest_sha256':'a'*64,
        'inventory_binding_sha256':hashlib.sha256(c.canonical(inventory)).hexdigest(),'files':390,
        'total_bytes':sum(r['size_bytes'] for r in inventory['assets'])}
    return ready,inventory,mf


def test_private_Dataset2_base1_and_all390_exact_inventory_required():
    result=c.validate_dataset(*dataset(),manifest_sha='a'*64,manifest_bytes=1234)
    assert result['dataset_version']==2 and result['server_leaf_SHA_claimed'] is False


@pytest.mark.parametrize('key,value',[
    ('dataset_version',1),('expected_base_version',2),('private',False),('delete_old_versions',True),
    ('server_file_sizes_verified',False),('server_sha256_verified',True),
    ('original_v1_failure_and_journal_preserved',False),('files',389),('total_bytes',1234),
    ('inventory_binding_sha256','b'*64),('bundle_manifest_sha256','b'*64),
])
def test_provider_READY_alone_or_wrong_version_never_qualifies(key,value):
    ready,inventory,mf=dataset();ready[key]=value
    with pytest.raises(c.Blocked):c.validate_dataset(ready,inventory,mf,'a'*64,1234)


def test_auto_extracted_gzip_rename_cannot_enter_exact_inventory():
    ready,inventory,mf=dataset();inventory['assets'][0]={**inventory['assets'][0],'path':'wrong_auto_extracted.json'}
    ready['inventory_binding_sha256']=hashlib.sha256(c.canonical(inventory)).hexdigest()
    with pytest.raises(c.Blocked):c.validate_dataset(ready,inventory,mf,'a'*64,1234)


def test_command_bound_exit143_and_stale_running_are_rejected():
    spec={'job_id':c.DEPLOYMENT_PHASE,'command':['python','exact.py'],'cwd':'/tmp','smoke_only':True,'deps':[]}
    command=hashlib.sha256(c.canonical([spec['command'],'/tmp',True,[]])).hexdigest()
    terminal={'job_id':spec['job_id'],'status':'SUCCEEDED','exit_code':0,'child_returncode':0,'command_sha256':command}
    running={'running':False,'status':'SUCCEEDED','command_sha256':command}
    assert c.check_job(spec,terminal,running)['actual_exit_code']==0
    bad={**terminal,'status':'CANCELLED','exit_code':143}
    with pytest.raises(c.Blocked):c.check_job(spec,bad,running)
    with pytest.raises(c.Blocked):c.check_job(spec,terminal,{**running,'running':True})


def synthetic_outer(tmp_path,*,bad_name=False,tamper=False):
    raw=b'{"synthetic":true}\n';name='../escape' if bad_name else 'delivery/small.json'
    m={'format':c.FORMAT,'collector_source_sha256':c.sha(P),'files':[{'path':'delivery/small.json',
        'size_bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}]}
    mb=c.canonical(m)+b'\n';mp=tmp_path/'manifest.json';mp.write_bytes(mb)
    a=tmp_path/'evidence.tar.gz'
    with gzip.open(a,'wb') as gz:
        with tarfile.open(fileobj=gz,mode='w|',format=tarfile.GNU_FORMAT) as tar:
            for n,b in [('return_manifest.json',mb),(name,raw if not tamper else b'{"synthetic":null}\n')]:
                ti=tarfile.TarInfo(n);ti.size=len(b);tar.addfile(ti,io.BytesIO(b))
    receipt={'format':c.FORMAT+'-pack-receipt','archive':{'sha256':c.sha(a),'size_bytes':a.stat().st_size},
        'manifest':{'sha256':c.sha(mp)}}
    rp=tmp_path/'receipt.json';rp.write_text(json.dumps(receipt));return a,mp,rp


def test_actual_archive_leaf_SHA_and_exact_inventory_roundtrip(tmp_path):
    paths=synthetic_outer(tmp_path);stage,m=c.extract_outer(*paths,tmp_path/'verified')
    assert (stage/'delivery/small.json').read_bytes()==b'{"synthetic":true}\n'


@pytest.mark.parametrize('kwargs',[{'tamper':True},{'bad_name':True}])
def test_tampered_or_traversal_archive_is_refused_before_any_extraction(tmp_path,kwargs):
    paths=synthetic_outer(tmp_path,**kwargs)
    with pytest.raises(c.Blocked):c.extract_outer(*paths,tmp_path/'verified')
    assert not list(tmp_path.glob('.verified.*'))


def test_original_0d_collector_and_90725_metrics_remain_byte_exact():
    root=P.parent
    assert c.sha(root/'collect_stage5_small_return_v5.py')==c.HISTORY_SHA
    assert c.sha(root/'stage5_return_metrics.py')==c.METRICS_SHA
    assert c.history_module(root/'collect_stage5_small_return_v5.py').FORMAL=='stage5-r8-formal-close-v5'


def test_import_and_plan_do_not_load_api_or_compute():
    result=c.main(['plan']);assert result['new_deployment_molecules']==30
    assert result['historical_actual_native_molecules']==400 and result['Dataset_version']==2
    assert result['API_or_power_performed'] is False
