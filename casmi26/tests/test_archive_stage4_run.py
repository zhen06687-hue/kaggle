"""Real artifact schemas; synthetic unit rows never claim actual GPU/CV work."""
from copy import deepcopy
import csv
import gzip
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import tarfile

import pytest

SCRIPT=Path(__file__).resolve().parents[1]/'scripts/archive_stage4_run.py'
spec=importlib.util.spec_from_file_location('archive_stage4_tests',SCRIPT)
A=importlib.util.module_from_spec(spec);sys.modules[spec.name]=A;spec.loader.exec_module(A)


def checks():return {'all_passed':True,'assertions_count':10,'molecules':400,'candidates':400,'assertions':{k:True for k in A.CHECKS}}


def parallel_execution_fixture(source):
    """Schema-valid synthetic CPU evidence bound to exact source bytes/root.

    This unit record does not execute workers or claim actual GPU/CV work. The
    real public validator checks it in assembled archives, without a test double.
    Requested capacity and the single synthetic observed worker stay distinct.
    """
    source=Path(source)
    return {'chemistry_pool':{'requested_workers':20,'max_workers':20,'start_method':'spawn',
        'tasks_submitted':2,'tasks_completed':2,'failures':0,'actual_initialized_worker_count':1,
        'worker_initializations':[{'pid':123,'readonly_mmap':True,'cuda_initialized':False,
            'python_ip_audit_guard_installed':True,'module_source_sha256':A.file_hash(source),
            'module_origin':str(source.resolve())}]},
        'cached_chemistry_execution_reports':[],
        'cached_producer_proofs_are_current_process_execution':False}


def evaluation_fixture():
    from src.pipeline.stage4_features import dataset_feature_contract
    rows=[]
    for i in range(1250):
        np=i%250<50;fold=i//250
        for view in A.VIEWS if np else ('EXPANDED',):
            for m in A.METHODS:
                rank=None if i%7==0 else i%5+1
                rows.append({'query_id':f'PRIVATE-QUERY-IDENTIFIER-{i}','fold':fold,'view':view,'method':m,
                    'novelty_class':i%3+1,'is_natural_product_example':np,'rank':rank,'rr':0 if rank is None else 1/rank})
    summary={'status':'STAGE4_OUTER_OOF_EVALUATED','full_five_fold_cv_completed':True,
        'strict_base_model_fold_exclusions_required':True,'strict_nested_fusion_completed':False,'level2_crossfit_unbiased':False,
        'lgbm_evaluation_mode':'exploratory_level2_crossfit','truth_candidate_injection':False,'validation_molecules':1250,
        'natural_product_molecules':250,'ranker_production_fitted':True,'full_pool_diagnostics_available':True,
        'feature_contract':dataset_feature_contract(),'execution':[{'fold':f,'actual_cuda':True} for f in range(5)],
        'feature_algorithm_config':{'format':'casmi26-stage4-feature-algorithm-config-v1'},'expanded':{},'np_views':{}}
    summary['feature_algorithm_config_sha256']=A.semantic_hash(summary['feature_algorithm_config'])
    for method in A.METHODS:
        expanded=[r for r in rows if r['method']==method and r['view']=='EXPANDED']
        summary['expanded'][method]={**A.metric(expanded),
            'by_fold':{str(f):A.metric([r for r in expanded if r['fold']==f]) for f in range(5)},
            'by_class':{str(c):A.metric([r for r in expanded if r['novelty_class']==c]) for c in (1,2,3)}}
        views={}
        for view in A.VIEWS[1:]:
            rr=[r for r in rows if r['method']==method and r['view']==view]
            views[view]={**A.metric(rr),'by_fold':{str(f):A.metric([r for r in rr if r['fold']==f]) for f in range(5)}}
        summary['np_views'][method]={'molecules':250,'scored_query_views':750,'weights':dict(A.WEIGHTS),
            'weights_origin':'user_hypothesis_not_verified_hidden_distribution','truth_candidate_injection':False,
            'original_molecular_folds_preserved':True,'views':views,
            **{'realistic_np_'+name:sum(A.WEIGHTS[v]*views[v][name] for v in A.WEIGHTS)
                for name in ('mrr_at_25','recall_at_1','recall_at_25')}}
    return summary,rows


def offline_fixture():
    digest=lambda text:hashlib.sha256(text.encode()).hexdigest()
    bindings={k:digest(k) for k in ('application_sha','submission_sha','test_sha','bundle_sha','entry_sha','helper_sha','wrapper_sha')}
    bindings['test_sha']=A.PUBLIC_TEST_SHA
    app={'status':'STAGE4_FULL_INFERENCE_COMPLETED','test_molecules':400,'test_spectra':1213,'actual_inference_molecules':400,
        'fallback_molecules':0,'all_current_test_molecules_inferred':True,'public_commit_shortcut_used':False,
        'actual_cuda_scoring_verified':True,'model_scope':'5fold_ensemble','production_cv_blacklist_loaded':False,
        'kaggle_submitted':False,'submission_validation':checks(),'actual_test_sha256':bindings['test_sha'],
        'submission_sha256':bindings['submission_sha'],'elapsed_seconds':1510,
        'bundle_verification':{'verified':True,'manifest_sha256':bindings['bundle_sha']},
        'execution_environment':{'fresh_python_process':True,'cuda_available':True,'system_cuda_torch_preserved':True,
            'native_cuda_probe_passed':True,'python_target_executed':'3.13','torch_provider':'system_cuda','cpu_only_torch':False,
            'inference_device':'cuda','module_origins_verified':{k:True for k in ('numpy','polars','pyarrow','rdkit','numba','llvmlite','PIL','torch','scipy','lightgbm')}}}
    guard={'format':'casmi26-stage4-native-offline-proof-v1','status':'ACTUAL_400_OS_OFFLINE_INFERENCE_VERIFIED',
        'external_guard_verified':True,'same_process_filter_reverified':True,'native_probes_bypass_python_audit_hooks':True,
        'thread_synchronized_filter_load':True,'inherited_socket_audit_verified':True,'actual_test_inference_executed':True,
        'actual_400_assertions_passed':True,'native_network_isolation_verified':True,'system_cuda_torch_preserved':True,
        'external_guard_proof_is_separate_from_application_report':True,'whole_fresh_process_within_competition_budget':True,
        'threads_before_filter':1,'scientific_modules_loaded_before_filter':[],'inherited_socket_descriptors':[],
        'child_exit_code':0,'pid':123,'observed_child_pid':123,'actual_test_molecules':400,'actual_test_spectra':1213,
        'model_scope':'5fold_ensemble','inference_device':'cuda','kaggle_submitted':False,'independent_submission_validation':checks(),
        'inference_report_sha256':bindings['application_sha'],'submission_sha256':bindings['submission_sha'],
        'actual_test_sha256':bindings['test_sha'],'bundle_manifest_sha256':bindings['bundle_sha'],
        'entrypoint_sha256':bindings['entry_sha'],'helper_source_sha256':bindings['helper_sha'],
        'wrapper_source_sha256':bindings['wrapper_sha'],'whole_fresh_process_wall_seconds':1550}
    return app,guard,bindings


def test_full_real_schema_metric_recomputation_and_private_keyed_oof():
    summary,rows=evaluation_fixture()
    metrics=A.validate_evaluation(summary,rows,feature_contract=summary['feature_contract'])
    assert set(metrics)==set(A.METHODS) and metrics['lgbm_exploratory']['expanded']['molecules']==1250
    anon=A.anonymous_csv(rows,b'a'*32)
    assert b'PRIVATE-QUERY-IDENTIFIER' not in anon and b'smiles' not in anon
    table=list(csv.DictReader(io.StringIO(anon.decode())))
    assert len(table)==24000 and len({r['query_id_hash'] for r in table})==1250
    assert A.anonymous_csv(rows,b'b'*32)!=anon
    one=[r for r in table if r['method']==A.METHODS[0] and r['view']=='EXPANDED']
    assert len({r['query_id_hash'] for r in one})==1250


@pytest.mark.parametrize('mutation',['metric','rr','short','duplicate','method','np_view','cuda','v1','nested'])
def test_incomplete_or_misreported_cv_never_passes(mutation):
    summary,rows=evaluation_fixture()
    if mutation=='metric':summary['expanded']['lgbm_exploratory']['mrr_at_25']+=.01
    if mutation=='rr':rows[1]['rr']=.7
    if mutation=='short':rows.pop()
    if mutation=='duplicate':rows[-1]=deepcopy(rows[-2])
    if mutation=='method':summary['expanded'].pop('fixed_untrained_prior')
    if mutation=='np_view':rows[0]['is_natural_product_example']=False
    if mutation=='cuda':summary['execution'][0]['actual_cuda']=False
    if mutation=='v1':summary['feature_contract']['schema_version']='casmi26-stage4-continuous-ranker-v1'
    if mutation=='nested':summary['strict_nested_fusion_completed']=True
    from src.pipeline.stage4_features import dataset_feature_contract
    with pytest.raises(A.ArchiveRejected):A.validate_evaluation(summary,rows,feature_contract=dataset_feature_contract())


def test_native_actual400_requires_separate_hash_bound_proof_not_exit_zero():
    app,guard,bindings=offline_fixture()
    result=A.validate_offline(app,guard,**bindings)
    assert result['actual_inference_molecules']==400 and not result['actual_400_under_25_minutes_including_external_guard']
    assert result['platform_internet_off_verified_by_this_archive'] is False
    guard.clear();guard['child_exit_code']=0
    with pytest.raises(A.ArchiveRejected):A.validate_offline(app,guard,**bindings)


@pytest.mark.parametrize('field,value',[('status','GUARD_SMOKE_PASSED'),('native_network_isolation_verified',False),
    ('actual_400_assertions_passed',False),('submission_sha256','0'*64),('inference_report_sha256','0'*64),
    ('whole_fresh_process_wall_seconds',32400),('pid',99)])
def test_offline_tamper_smoke_and_timeout_are_rejected(field,value):
    app,guard,bindings=offline_fixture();guard[field]=value
    with pytest.raises(A.ArchiveRejected):A.validate_offline(app,guard,**bindings)


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(A.json_bytes(value) if isinstance(value,(dict,list)) else value);return path


@pytest.fixture
def assembled(tmp_path,monkeypatch):
    """Only heavyweight completed-model/bundle validators are unit doubles.

    The rows/populations/hashes/report shapes and archive bytes are exercised;
    no fixture is represented as an actual training or GPU execution receipt.
    """
    from src.inference import stage4_bundle as helper
    from src.pipeline.stage4_features import dataset_feature_contract
    root=tmp_path;bundle=root/'bundle';evaluation=root/'evaluation';contract=dataset_feature_contract()
    parallel_source=SCRIPT.parents[1]/'src/pipeline/stage4_parallel.py'
    summary,rows=evaluation_fixture()
    for row in summary['execution']:
        row['parallel_execution']=parallel_execution_fixture(parallel_source)
    write(evaluation/'evaluation_summary.json',summary)
    write(evaluation/'private_features/rankings.json',rows)
    ranker={'model_sha256':'a'*64,'metadata_sha256':'b'*64,'feature_schema_sha256':contract['schema_sha256']}
    write(evaluation/'production_ranker/manifest.json',ranker);write(bundle/'ranker/manifest.json',ranker)
    for name in ('src/inference/stage4_bundle.py','src/utils/offline_guard.py','scripts/run_stage4_offline_guard.py'):
        write(bundle/name,b'unit fixture source bytes, not a GPU run')
    # The actual archive gate independently binds CV and application CPU source.
    # Keep that gate real: the synthetic deployment contains identical bytes.
    bundled_parallel=write(bundle/'src/pipeline/stage4_parallel.py',parallel_source.read_bytes())
    evidence={'source_evaluation_summary_sha256':A.file_hash(evaluation/'evaluation_summary.json'),
        'expanded_cv':{'overall':{k:v for k,v in summary['expanded']['lgbm_exploratory'].items() if k not in ('by_fold','by_class')}},
        'feature_algorithm_config':summary['feature_algorithm_config']}
    write(evaluation/'release_evidence.json',evidence);write(bundle/'release_evidence.json',evidence)
    manifest={'manifest_version':2,'feature_schema_version':contract['schema_version'],'feature_schema_sha256':contract['schema_sha256'],
        'source_membership_policy_sha256':contract['source_membership_policy_sha256'],'catalog_manifest_sha256':'c'*64,
        'embedding_manifest_sha256':'d'*64,'files':[], 'layout':{'ranker':'ranker','release_evidence':'release_evidence.json'}}
    for file in sorted(p for p in bundle.rglob('*') if p.is_file()):manifest['files'].append({'path':file.relative_to(bundle).as_posix()})
    write(bundle/'stage4_bundle_manifest.json',manifest);write(root/'build_spec.json',{'unit_test_fixture_not_real_training':True})
    app,guard,_=offline_fixture();app['feature_contract']=contract
    app['parallel_execution']=parallel_execution_fixture(bundled_parallel)
    app['chemistry_execution_validation']=helper.validate_chemistry_execution_report(
        app['parallel_execution'],expected_workers=20,
        expected_source_sha256=A.file_hash(parallel_source),bundle_root=bundle)
    app['learned_score_cache_scope']='fresh_per_process_for_all_current_queries'
    csv_path=write(root/'submission.csv',('molecule_id,smiles\n'+''.join(f'private-id-{i},CC\n' for i in range(400))).encode())
    test=write(root/'test.parquet',b'unit fixture input bytes')
    monkeypatch.setattr(A,'PUBLIC_TEST_SHA',A.file_hash(test)) # explicit unit input, never a deployed override
    app['actual_test_sha256']=A.file_hash(test);app['submission_sha256']=A.file_hash(csv_path)
    app['bundle_verification']['manifest_sha256']=A.file_hash(bundle/'stage4_bundle_manifest.json')
    app_path=write(root/'application.json',app)
    guard.update(actual_test_sha256=A.file_hash(test),submission_sha256=A.file_hash(csv_path),inference_report_sha256=A.file_hash(app_path),
        bundle_manifest_sha256=A.file_hash(bundle/'stage4_bundle_manifest.json'),
        entrypoint_sha256=A.file_hash(bundle/'src/inference/stage4_bundle.py'),helper_source_sha256=A.file_hash(bundle/'src/utils/offline_guard.py'),
        wrapper_source_sha256=A.file_hash(bundle/'scripts/run_stage4_offline_guard.py'))
    guard_path=write(root/'native_guard.json',guard);log=write(root/'raw-private.log',b'PRIVATE-RAW-LOG token=synthetic-sensitive\n')
    monkeypatch.setattr(helper,'verify_bundle',lambda *a,**k:{'verified':True})
    monkeypatch.setattr(helper,'_validate_ranker',lambda *a,**k:ranker)
    monkeypatch.setattr(helper,'validate_release_evidence',lambda *a,**k:evidence)
    unit_training=[];unit_paths=[(write(root/'models/unit-metadata',b'unit model metadata'),'actual_training_metadata')]
    for fold in range(5):
        pair={'fold':fold}
        for kind in ('retriever','formula'):
            directory=root/f'model-sources/fold_{fold}/{kind}'
            files={suffix:write(directory/suffix,f'unit fixture {kind} {fold} {suffix}'.encode())
                for suffix in ('checkpoint','training_report','training_audit','training_indices')}
            unit_paths.extend((p,f'{kind}_fold_{fold}_{suffix}') for suffix,p in files.items())
            pair[kind]={'checkpoint_sha256':A.file_hash(files['checkpoint']),
                'training_audit_sha256':A.file_hash(files['training_audit']),'training_report_sha256':A.file_hash(files['training_report']),
                'optimizer_steps':10,'epochs':{'pretrain':6,'domain_finetune':3} if kind=='retriever' else 5,
                'excluded_training_folds':[fold]}
        unit_training.append(pair)
    monkeypatch.setattr(A,'collect_models',lambda *a:([],unit_training,unit_paths))
    monkeypatch.setattr(A,'validate_new_index',lambda *a:{'candidate_rows':4230315,'folds':5,'dimension':256,'dtype':'float16',
        'new_weights_encoded':True,'old_learned_vectors_reused':False,'actual_cuda_producer_verified':True,
        'catalog_manifest_sha256':'c'*64,'embedding_manifest_sha256':'d'*64,'producer_manifest_sha256':'f'*64})
    kwargs=dict(root=root,output=root/'archive',run_id='unit-fixture',receipt_nonce='e'*32,evaluation_dir=evaluation,
        bundle_root=bundle,build_spec=root/'build_spec.json',application_report=app_path,guard_proof=guard_path,
        submission=csv_path,test_path=test,private_logs=[log])
    return kwargs


def test_archive_end_to_end_inventory_hmac_separation_and_return_verification(assembled):
    result=A.archive_run(**assembled);output=assembled['output']
    assert result['status']=='STAGE4_PUBLIC_EVIDENCE_VERIFIED' and not result['power_action_performed']
    manifest=A.read_json(output/'archive_manifest.json');archive=output/'stage4-public-evidence.tar.gz'
    checked=A.validate_returned_archive(archive,manifest,expected_run_id='unit-fixture',expected_nonce='e'*32)
    assert checked['anonymous_rows']==24000
    with tarfile.open(archive) as tar:
        body=b'\n'.join(tar.extractfile(member).read() for member in tar.getmembers())
        assert b'PRIVATE-QUERY-IDENTIFIER' not in body and b'PRIVATE-RAW-LOG' not in body and b'token=synthetic-sensitive' not in body
        assert b'private-id-' not in body and b'unit fixture source bytes' not in body
    assert (output/'private/oof_hmac_key').stat().st_size==32
    assert not (output/'private/oof_hmac_key').stat().st_mode&0o077
    logs=A.read_json(output/'private/private_log_manifest.json')['files'];assert len(logs)==1 and logs[0]['path']=='raw-private.log'
    source=A.read_json(output/'private/source_inventory.json')['source_artifacts']
    assert any(r['role']=='private_full_ranking_rows' for r in source)
    assert all(SHA['sha256'] and SHA['bytes']>=0 for SHA in source)


@pytest.mark.parametrize('mutation,category',[
    ('cv_worker_source','parallel_cv_current_worker_proof_invalid'),
    ('cv_cached_as_current','cached_cpu_producer_mislabelled_as_current_execution'),
    ('app_worker_origin','parallel_full400_current_worker_proof_invalid'),
    ('app_stale_learned_scores','parallel_full400_fresh_worker_validation_invalid'),
    ('guard_whole_wall','parallel_full400_performance_goal_unmet'),
])
def test_assembled_archive_keeps_real_parallel_source_and_fresh_work_gates(assembled,mutation,category):
    if mutation.startswith('cv_'):
        path=assembled['evaluation_dir']/'evaluation_summary.json';summary=A.read_json(path)
        report=summary['execution'][0]['parallel_execution']
        if mutation=='cv_worker_source':
            report['chemistry_pool']['worker_initializations'][0]['module_source_sha256']='0'*64
        else:
            report['cached_producer_proofs_are_current_process_execution']=True
        write(path,summary)
    else:
        app=A.read_json(assembled['application_report']);guard=A.read_json(assembled['guard_proof'])
        if mutation=='app_worker_origin':
            app['parallel_execution']['chemistry_pool']['worker_initializations'][0]['module_origin']=str(
                SCRIPT.parents[1]/'src/pipeline/stage4_parallel.py')
        elif mutation=='app_stale_learned_scores':
            app['learned_score_cache_scope']='previous_completed_scores'
        else:
            guard['whole_fresh_process_wall_seconds']=1800
        write(assembled['application_report'],app)
        guard['inference_report_sha256']=A.file_hash(assembled['application_report'])
        write(assembled['guard_proof'],guard)
    with pytest.raises(A.ArchiveRejected,match=category):A.archive_run(**assembled)
    assert not assembled['output'].exists()


def test_returned_archive_tampering_or_incomplete_manifest_fails(assembled):
    A.archive_run(**assembled);out=assembled['output'];manifest=A.read_json(out/'archive_manifest.json')
    archive=out/'stage4-public-evidence.tar.gz'
    wrong=deepcopy(manifest);wrong['files'].pop()
    with pytest.raises(A.ArchiveRejected):A.validate_returned_archive(archive,wrong,expected_run_id='unit-fixture',expected_nonce='e'*32)
    with archive.open('ab') as f:f.write(b'tampered')
    with pytest.raises(A.ArchiveRejected,match='sha256_mismatch'):
        A.validate_returned_archive(archive,manifest,expected_run_id='unit-fixture',expected_nonce='e'*32)


def test_missing_real_artifact_rejected_before_public_output(assembled):
    assembled['guard_proof'].unlink()
    with pytest.raises(A.ArchiveRejected,match='mandatory_artifact_missing'):A.archive_run(**assembled)
    assert not assembled['output'].exists()


def test_source_hash_cache_never_masks_post_hash_tampering(tmp_path):
    path=write(tmp_path/'report.json',b'initial');before=A.file_hash(path);path.write_bytes(b'changed')
    assert A.file_hash(path)!=before


def test_hmac_order_is_keyed_not_reversible_source_row_order():
    _,rows=evaluation_fixture();key=b'x'*32
    first=A.anonymous_csv(rows,key);second=A.anonymous_csv(list(reversed(rows)),key)
    assert first==second
    values=list(csv.DictReader(io.StringIO(first.decode())))
    assert values==sorted(values,key=lambda r:(r['query_id_hash'],r['method'],r['view']))


def test_official_test_anchor_is_not_only_three_self_consistent_file_hashes():
    app,guard,b=offline_fixture();b['test_sha']='0'*64;app['actual_test_sha256']=guard['actual_test_sha256']='0'*64
    with pytest.raises(A.ArchiveRejected,match='official_current_public'):A.validate_offline(app,guard,**b)


def test_equivalent_release_metric_ulp_roundoff_is_accepted(assembled):
    for path in (assembled['evaluation_dir']/'release_evidence.json',assembled['bundle_root']/'release_evidence.json'):
        evidence=A.read_json(path);m=evidence['expanded_cv']['overall'];m['mrr_at_25']=math.nextafter(m['mrr_at_25'],1.)
        write(path,evidence)
    assert A.archive_run(**assembled)['status']=='STAGE4_PUBLIC_EVIDENCE_VERIFIED'


def test_snapshot_change_after_verification_cannot_bind_new_bytes_to_old_metrics(assembled,monkeypatch):
    original=A.validate_returned_archive
    def changed(*a,**k):
        value=original(*a,**k);assembled['application_report'].write_text('{"changed":"after validation"}');return value
    monkeypatch.setattr(A,'validate_returned_archive',changed)
    with pytest.raises(A.ArchiveRejected,match='snapshot_changed'):A.archive_run(**assembled)
    assert not assembled['output'].exists() and not list(assembled['root'].glob('.stage4-archive-*'))


def test_failed_archive_write_is_atomic_and_only_own_staging_is_removed(assembled,monkeypatch):
    marker=write(assembled['root']/'unrelated.txt',b'preserve')
    def failed(*a,**k):raise OSError('unit disk failure')
    monkeypatch.setattr(A.tarfile,'open',failed)
    with pytest.raises(OSError):A.archive_run(**assembled)
    assert not assembled['output'].exists() and marker.read_bytes()==b'preserve'
    assert not list(assembled['root'].glob('.stage4-archive-*'))


def repack(out,manifest,name,change,*,raw=False):
    path=out/'stage4-public-evidence.tar.gz'
    with tarfile.open(path) as tar:payload={m.name:tar.extractfile(m).read() for m in tar.getmembers()}
    if raw:payload[name]=change(payload[name])
    else:
        value=json.loads(payload[name]);change(value);payload[name]=A.json_bytes(value)
    inner=json.loads(payload['payload_manifest.json'])
    inner['files']=[{'path':n,'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()} for n,b in sorted(payload.items()) if n!='payload_manifest.json']
    payload['payload_manifest.json']=A.json_bytes(inner)
    with path.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as compressed,tarfile.open(fileobj=compressed,mode='w') as tar:
        for n,b in sorted(payload.items()):
            info=tarfile.TarInfo(n);info.size=len(b);info.mode=0o644;info.uid=info.gid=info.mtime=0;tar.addfile(info,io.BytesIO(b))
    manifest['files']=[{'path':n,'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()} for n,b in sorted(payload.items())]
    manifest['archive'].update(bytes=path.stat().st_size,sha256=A.file_hash(path))
    return path


@pytest.mark.parametrize('name',['reports/training_summary.json','reports/offline400_summary.json','source_commitments.json','reports/recomputed_metrics.json'])
def test_consumer_exact_schemas_reject_arbitrary_private_text_even_with_recomputed_checksums(assembled,name):
    A.archive_run(**assembled);out=assembled['output'];manifest=A.read_json(out/'archive_manifest.json')
    archive=repack(out,manifest,name,lambda obj:obj.update(opaque_note='PRIVATE RAW STRUCTURAL OR LOG TEXT'))
    with pytest.raises(A.ArchiveRejected):A.validate_returned_archive(archive,manifest,expected_run_id='unit-fixture',expected_nonce='e'*32)


def test_consumer_recomputes_metrics_from_transport_anonymous_rows(assembled):
    A.archive_run(**assembled);out=assembled['output'];manifest=A.read_json(out/'archive_manifest.json')
    def wrong(obj):obj['methods']['lgbm_exploratory']['expanded']['mrr_at_25']+=.01
    archive=repack(out,manifest,'reports/recomputed_metrics.json',wrong)
    with pytest.raises(A.ArchiveRejected,match='does_not_recompute'):
        A.validate_returned_archive(archive,manifest,expected_run_id='unit-fixture',expected_nonce='e'*32)


def test_whole_gzip_expansion_is_bounded_before_tar_parser(assembled,monkeypatch):
    A.archive_run(**assembled);out=assembled['output'];manifest=A.read_json(out/'archive_manifest.json')
    path=out/'stage4-public-evidence.tar.gz'
    bound=4*1024*1024
    with path.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as compressed:
        compressed.write(b'0'*(bound+1024*1024+1))
    manifest['archive'].update(bytes=path.stat().st_size,sha256=A.file_hash(path))
    monkeypatch.setattr(A,'MAX_PUBLIC',bound)
    with pytest.raises(A.ArchiveRejected,match='whole_decompressed_archive_size_limit'):
        A.validate_returned_archive(path,manifest,expected_run_id='unit-fixture',expected_nonce='e'*32)


@pytest.mark.parametrize('mutation',['empty_id','extra_value','399_rows'])
def test_physical_csv_rows_are_checked_despite_self_consistent_claims(assembled,mutation):
    csv_path=assembled['submission'];text=csv_path.read_text()
    if mutation=='empty_id':text=text.replace('private-id-0,CC',',CC')
    if mutation=='extra_value':text=text.replace('private-id-0,CC','private-id-0,CC,unexpected')
    if mutation=='399_rows':text='\n'.join(text.splitlines()[:-1])+'\n'
    csv_path.write_text(text)
    app=A.read_json(assembled['application_report']);app['submission_sha256']=A.file_hash(csv_path);write(assembled['application_report'],app)
    guard=A.read_json(assembled['guard_proof']);guard.update(submission_sha256=A.file_hash(csv_path),
        inference_report_sha256=A.file_hash(assembled['application_report']));write(assembled['guard_proof'],guard)
    with pytest.raises(A.ArchiveRejected,match='submission_csv_population_invalid'):A.archive_run(**assembled)
    assert not assembled['output'].exists()


def test_actual_training_validator_does_not_accept_exit_zero_or_incomplete_epoch_reports(tmp_path):
    from src.inference import stage4_bundle as helper
    metadata=write(tmp_path/'metadata.parquet',b'unit metadata bytes')
    models=[]
    for fold in range(5):
        row={'fold':fold}
        for kind in ('retriever','formula'):
            directory=tmp_path/f'model{fold}'/kind
            row[kind]=write(directory/'weights.pt',b'not formal weights')
            row[kind+'_report']=write(directory/'report.json',{'kind':'stage4_retriever_training_completed',
                'formal_training_completed':False,'process_exit_code':0})
            name='fold_training_audit.json' if kind=='retriever' else 'formula_training_audit.json'
            write(directory/name,{})
        models.append(row)
    bundle=tmp_path/'bundle'
    write(bundle/'model_provenance.json',{'model_scope':'5fold_ensemble','folds':[{'fold':f} for f in range(5)]})
    with pytest.raises(ValueError,match='real completed Stage4 retriever'):
        A.collect_models(tmp_path,{'metadata':metadata,'models':models},bundle,helper)


def test_actual_new_index_validator_checks_five_array_headers(tmp_path,monkeypatch):
    import numpy as np
    from src.inference import stage4_bundle as helper
    bundle=tmp_path/'bundle';catalog={'rows':2,'files':{'keys.npy':{'sha256':'a'*64}}}
    write(bundle/'catalog/manifest.json',catalog)
    folds=[];pairs=[]
    for f in range(5):
        path=bundle/f'fold_embeddings/fold_{f}.npy';path.parent.mkdir(parents=True,exist_ok=True)
        np.save(path,np.zeros((2,256),dtype=np.float16))
        folds.append({'fold':f,'path':path.name,'checkpoint_sha256':str(f)*64,'normalized':True,
            'training_provenance':{'excluded_training_folds':[f]},'sha256':A.file_hash(path),'size_bytes':path.stat().st_size})
        pairs.append({'fold':f,'retriever':{'checkpoint_sha256':str(f)*64}})
    embedded={'format':'casmi26-stage4-fold-catalogue-v1','purpose':'fold_bound_cv_and_deployment','cv_use_allowed':True,
        'latent_vectors_averaged':False,'rows':2,'dimension':256,'shape':[2,256],'row_keys_sha256':'a'*64,'folds':folds,
        'complete':True,'actual_cuda':True,'new_weights_encoded':True,'old_learned_vectors_reused':False,'dtype':'float16'}
    write(bundle/'fold_embeddings/fold_embeddings_manifest.json',embedded);write(bundle/'fold_embeddings/producer_manifest.json',{})
    manifest={'layout':{'catalog':'catalog','fold_embeddings':'fold_embeddings'},
        'candidate_rows':2,
        'catalog_manifest_sha256':A.file_hash(bundle/'catalog/manifest.json'),
        'embedding_manifest_sha256':A.file_hash(bundle/'fold_embeddings/fold_embeddings_manifest.json')}
    monkeypatch.setattr(helper,'validate_embedding_producer',lambda *a,**k:{'unit_only_receipt_double':True})
    assert A.validate_new_index(tmp_path,bundle,manifest,pairs,helper)['candidate_rows']==2
    np.save(bundle/'fold_embeddings/fold_3.npy',np.zeros((2,255),dtype=np.float16))
    with pytest.raises(A.ArchiveRejected,match='bytes_mismatch'):A.validate_new_index(tmp_path,bundle,manifest,pairs,helper)
    folds[3].update(sha256=A.file_hash(bundle/'fold_embeddings/fold_3.npy'),size_bytes=(bundle/'fold_embeddings/fold_3.npy').stat().st_size)
    write(bundle/'fold_embeddings/fold_embeddings_manifest.json',embedded)
    manifest['embedding_manifest_sha256']=A.file_hash(bundle/'fold_embeddings/fold_embeddings_manifest.json')
    with pytest.raises(A.ArchiveRejected,match='header_mismatch'):A.validate_new_index(tmp_path,bundle,manifest,pairs,helper)


def test_archive_requires_explicit_private_log_inventory(assembled):
    assembled['private_logs']=[]
    with pytest.raises(A.ArchiveRejected,match='explicit_nonempty'):A.archive_run(**assembled)
    assert not assembled['output'].exists()


def test_formula_audit_without_path_reuses_same_fold_verified_nn_indices(tmp_path):
    from types import SimpleNamespace
    metadata=write(tmp_path/'metadata.parquet',b'unit metadata');metadata_sha=A.file_hash(metadata)
    models=[];provenance=[]
    for fold in range(5):
        indices=write(tmp_path/f'cv/fold_{fold}/train_indices.parquet',f'unit indices {fold}'.encode())
        pair={'fold':fold};row={'fold':fold}
        for kind in ('retriever','formula'):
            directory=tmp_path/f'models/fold_{fold}/{kind}';weight=write(directory/'weights.pt',b'unit tensor double')
            audit={'excluded_training_folds':[fold],'official_identity_overlap':0,'legacy_identity_overlap':0,'exact_spectrum_overlap':0,
                'metadata_sha256':metadata_sha,'train_indices_sha256':A.file_hash(indices)}
            if kind=='retriever':audit['training_indices_path']=str(indices)
            audit_path=write(directory/('fold_training_audit.json' if kind=='retriever' else 'formula_training_audit.json'),audit)
            bound={'training_audit_sha256':A.file_hash(audit_path),'metadata_sha256':metadata_sha,
                'train_indices_sha256':A.file_hash(indices),'raw_train_sha256':'c'*64,'observed_cache_manifest_sha256':'d'*64}
            proof={'checkpoint_sha256':A.file_hash(weight),'training_provenance':bound,'implementation_binding':{},
                'complete_molecule_epochs':{'pretrain':6,'domain_finetune':3},'completed_molecular_epochs':5}
            report_path=write(directory/'training_report.json',{'optimizer_steps':10,'unit_model_report_double':proof})
            row.update({kind:weight,kind+'_report':report_path})
            pair[kind]={'checkpoint_sha256':A.file_hash(weight),'training_provenance':bound,'source_report_sha256':A.file_hash(report_path)}
            write(tmp_path/f'bundle/models/fold_{fold}/{kind}.pt',weight.read_bytes())
        models.append(row);provenance.append(pair)
    write(tmp_path/'bundle/model_provenance.json',{'model_scope':'5fold_ensemble','folds':provenance})
    helper=SimpleNamespace(validate_retriever_report=lambda report,**kwargs:report['unit_model_report_double'],
        validate_formula_report=lambda report,**kwargs:report['unit_model_report_double'],_validate_checkpoint=lambda *a:True)
    pairs,public,paths=A.collect_models(tmp_path,{'models':models,'metadata':metadata},tmp_path/'bundle',helper)
    assert len(pairs)==len(public)==5
    selected={role:path for path,role in paths}
    for fold in range(5):
        assert selected[f'formula_fold_{fold}_training_indices']==selected[f'retriever_fold_{fold}_training_indices']
        audit=A.read_json(models[fold]['formula'].parent/'formula_training_audit.json')
        assert 'training_indices_path' not in audit # original audit bytes were preserved


def test_returned_csv_rejects_opaque_extra_value_on_any_row(assembled):
    A.archive_run(**assembled);out=assembled['output'];manifest=A.read_json(out/'archive_manifest.json')
    def inject(raw):
        lines=raw.splitlines();lines[13]+=b',PRIVATE RAW STRUCTURE';return b'\n'.join(lines)+b'\n'
    archive=repack(out,manifest,'anonymous_oof.csv',inject,raw=True)
    with pytest.raises(A.ArchiveRejected,match='anonymous_row_invalid'):
        A.validate_returned_archive(archive,manifest,expected_run_id='unit-fixture',expected_nonce='e'*32)


def test_returned_json_rejects_shadow_duplicate_even_after_all_checksum_updates(assembled):
    A.archive_run(**assembled);out=assembled['output'];manifest=A.read_json(out/'archive_manifest.json')
    archive=repack(out,manifest,'reports/training_summary.json',
        lambda raw:raw.replace(b'{\n',b'{\n  "model_scope": "PRIVATE RAW LOG",\n',1),raw=True)
    with pytest.raises(A.ArchiveRejected,match='noncanonical_or_duplicate'):
        A.validate_returned_archive(archive,manifest,expected_run_id='unit-fixture',expected_nonce='e'*32)


def test_returned_container_rejects_hidden_member_padding_and_second_gzip_metadata(assembled):
    A.archive_run(**assembled);out=assembled['output'];manifest=A.read_json(out/'archive_manifest.json')
    path=out/'stage4-public-evidence.tar.gz';original=path.read_bytes();expanded=bytearray(gzip.decompress(original))
    with tarfile.open(fileobj=io.BytesIO(expanded),mode='r:') as tar:
        member=next(m for m in tar if m.size%512)
    expanded[member.offset_data+member.size]=ord('P')
    def compressed(value):
        stream=io.BytesIO()
        with gzip.GzipFile(filename='',mode='wb',fileobj=stream,mtime=0) as z:z.write(value)
        return stream.getvalue()
    path.write_bytes(compressed(expanded));manifest['archive'].update(bytes=path.stat().st_size,sha256=A.file_hash(path))
    with pytest.raises(A.ArchiveRejected,match='nonzero_tar_member_padding'):
        A.validate_returned_archive(path,manifest,expected_run_id='unit-fixture',expected_nonce='e'*32)
    second=io.BytesIO()
    with gzip.GzipFile(filename='PRIVATE RAW METADATA',mode='wb',fileobj=second,mtime=0):pass
    path.write_bytes(original+second.getvalue());manifest['archive'].update(bytes=path.stat().st_size,sha256=A.file_hash(path))
    with pytest.raises(A.ArchiveRejected,match='single_complete_gzip_stream'):
        A.validate_returned_archive(path,manifest,expected_run_id='unit-fixture',expected_nonce='e'*32)
