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
spec=importlib.util.spec_from_file_location('stage5_return_collector_test',PROJECT/'scripts/collect_stage5_small_return.py')
M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)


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
    files=[];layout={};formalbase='private/stage5/release/'+M.FORMAL+'/formal-bundle/'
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
    add('derived/source_commitments.json',{'plans':planbind,'actual_job_success_closure':jobs})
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
