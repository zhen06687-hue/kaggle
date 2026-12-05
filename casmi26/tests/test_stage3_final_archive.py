"""Small synthetic evidence documents test privacy/protocol, not actual training or inference."""
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import tarfile
import zipfile
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

PROJECT = Path(__file__).resolve().parents[1]

def load(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT / 'scripts' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

A, W = load('archive_stage3_run'), load('watch_stage3_archive')


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


@pytest.fixture
def completed_evidence(tmp_path, monkeypatch):
    """Tiny private files + fabricated unit reports exercise assembly only."""
    root = tmp_path / 'remote_data'
    raw = root / 'raw/train.parquet'; raw.parent.mkdir(parents=True)
    raw.write_bytes(b'PRIVATE_RAW_SPECTRA')
    metadata = root / 'processed/clean_train_meta.parquet'; metadata.parent.mkdir()
    metadata.write_bytes(b'PRIVATE_STRUCTURAL_METADATA')
    test = root / 'raw/test.parquet'; test.write_bytes(b'PRIVATE_TEST_DATA_AND_IDENTIFIERS')
    meta_sha, raw_sha = A.sha256(metadata), A.sha256(raw)
    observed = put(root / 'stage3/observed_cache/manifest.json', {'rows': 2500, 'raw_sha256': raw_sha})
    put(root / 'identity_cache/manifest.json', {'rows': 100, 'metadata_sha256': meta_sha, 'identities_sha256': 'b' * 64, 'smiles': 'CCO_PRIVATE'})
    put(root / 'mechanical_graph_cache/prebuild_manifest.json', {'unique_inputs': 100, 'metadata_sha256': meta_sha, 'learned_features': False})
    key_file=root/'candidate_db/keys.npy';key_file.parent.mkdir(parents=True);key_file.write_bytes(b'PRIVATE_CATALOG_KEYS')
    keys_sha=A.sha256(key_file)
    candidate = put(root / 'candidate_db/manifest.json', {'rows': 4230017, 'smiles': 'CCO_PRIVATE',
        'files': {'masses.npy': {'sha256': 'f'*64, 'bytes': 800}, 'keys.npy': {'sha256':keys_sha,'bytes':key_file.stat().st_size}}})
    preserved=root/'release/candidate_db_cv_manifest.json';preserved.parent.mkdir(parents=True);shutil.copy2(candidate,preserved)
    index = put(root / 'stage2/index/manifest.json', {'rows': 2500})
    configs=put(root/'stage2/fold_configs.json',{})
    put(root / 'stage2/stage2_restore_report.json', {'status': 'STAGE2_ASSETS_RESTORED',
        'full_frozen_inputs_verified': True, 'index_payloads_identical_to_historical': True,
        'baseline_verified': False, 'index_manifest_sha256': A.sha256(index), 'fold_configs_sha256': A.sha256(configs)})
    weights, bindings = {}, {}
    def model(context, folds, kind, cv_sha=None):
        directory = root / 'stage3/models' / context / kind
        checkpoint = directory / (kind + '_weights.pt')
        directory.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(('PRIVATE_WEIGHT_BYTES_' + context + kind).encode())
        audit_path = directory / ('production_training_audit.json' if not folds else
            'fold_training_audit.json' if kind == 'retriever' else 'formula_training_audit.json')
        audit = {'excluded_training_folds': list(folds), 'metadata_sha256': meta_sha,
                 'train_indices_sha256': 'c' * 64, 'train_spectra': 2000,
                 'official_identity_overlap': 0, 'legacy_identity_overlap': 0, 'exact_spectrum_overlap': 0,
                 'truth_formula': 'C6H6_PRIVATE'}
        put(audit_path, audit)
        bound = {'excluded_training_folds': list(folds), 'metadata_sha256': meta_sha, 'raw_train_sha256': raw_sha,
                 'train_indices_sha256': 'c' * 64, 'training_audit_sha256': A.sha256(audit_path),
                 'observed_cache_manifest_sha256': A.sha256(observed)}
        if not folds:
            bound.update(purpose='production_all_clean', training_scope='all_clean_release', cv_selection_report_sha256=cv_sha)
        report = {'kind': ('production_retriever_training' if kind == 'retriever' else 'formula_production_training')
            if not folds else kind + '_training', 'checkpoint_sha256': A.sha256(checkpoint), 'precision': 'bf16',
            'gpu_name': 'NVIDIA A40', 'training_provenance': bound, 'elapsed_seconds': 1.,
            'history': [{'step': 0, 'loss': .5, 'truth_formula': 'C6H6_PRIVATE'}]}
        if kind == 'retriever':
            report.update(config={'smoke_seconds': None, 'pretrain_steps': 2, 'finetune_steps': 1},
                          completed_phases=['pretrain','domain_finetune'], optimizer_steps=3)
        else:
            cache = put(directory / 'examples/formula_examples_manifest.json', {'rows': 10, 'truth_formula': 'C6H6_PRIVATE'})
            report.update(config={'smoke_seconds': None, 'steps': 2}, formal_training_completed=True,
                          optimizer_steps=2, formula_examples_manifest_sha256=A.sha256(cache))
        put(directory / ('training_report.json' if kind == 'retriever' else 'formula_training_report.json'), report)
        weights[(kind, tuple(folds))] = A.sha256(checkpoint)
        bindings[(kind, tuple(folds))] = bound
    for folds in A.expected_exclusions():
        context = 'fold_' + str(folds[0]) if len(folds) == 1 else 'pair_' + '_'.join(map(str,folds))
        for kind in ('retriever','formula'): model(context, folds, kind)
    details = [{'fold': fold, 'molecule_id': 'PRIVATE_QUERY_' + str(fold) + '_' + str(i),
        'novelty_class': 1 + i % 3, 'is_natural_product_example': i < 50, 'rank': 1, 'rr': 1.,
        'truth_smiles': 'CCO_PRIVATE', 'truth_formula': 'C6H6_PRIVATE'} for fold in range(5) for i in range(250)]
    metrics = {'overall': {'molecules': 1250, 'mrr_at_25': 1.},
        'natural_products': {'molecules': 250, 'mrr_at_25': 1.},
        'by_class': {str(c): {'molecules': sum(row['novelty_class']==c for row in details), 'mrr_at_25': 1.} for c in (1,2,3)},
        'by_fold': {str(fold): {'molecules': 250, 'mrr_at_25': 1.} for fold in range(5)},
        'details': details}
    contexts=[]
    for outer, inner in [(None,i) for i in range(5)]:
        folds = tuple(sorted({inner} | ({outer} if outer is not None else set())))
        base={'excluded_training_folds':list(folds),'metadata_sha256':meta_sha,'raw_train_sha256':raw_sha}
        contexts.append({'outer_fold':outer,'query_fold':inner,
            'retriever':{**base,**bindings[('retriever',folds)],'checkpoint_sha256':weights[('retriever',folds)]},
            'formula':{**base,**bindings[('formula',folds)],'checkpoint_sha256':weights[('formula',folds)],'formal_training_completed':True,'optimizer_steps':2}})
    report={'status':A.EVALUATION_STATUS,'full_five_fold_cv_completed':True,'nested_fusion_completed':False,
        'strict_nested_fusion_completed':False,'fusion_method':'level2_crossfit_other_four_outer_folds',
        'candidate_db_rows':4230017,'validation_protocol':{'name':'five_outer_folds_level2_crossfit',
            'strict_nested':False,'level2_crossfit_unbiased':False,'target_fold_labels_used_for_its_fusion_fit':0},
        'formula_model_included':True,'metadata_sha256':meta_sha,'raw_train_sha256':raw_sha,
        'candidate_db_manifest_sha256':A.sha256(candidate),'stage2_index_manifest_sha256':A.sha256(index),
        'checkpoints':contexts,'candidate_contrasts':{contrast:{
            'ablations':{name:copy.deepcopy(metrics) for name in
                list(A.ABLATIONS)},
            'tuning':{str(fold):{'outer_labels_used':0,'required_model_exclusions_verified':True} for fold in range(5)}}
            for contrast in ('original','expanded')}}
    cv = put(root / 'stage3/oof/stage3_oof_results.json', report)
    formula=put(root / 'stage3/formula_cv/five_fold_formula_recall.json', {
        'full_five_fold_formula_cv_completed':True,'truth_candidate_injection':False,'enumeration_failures_counted_as_misses':True,
        'metrics':{'molecules':1250,'top_1':1.,'top_5':1.,'top_10':1.},'per_fold':{str(i):{'molecules':250} for i in range(5)},
        'checkpoint_provenance_by_fold':{str(row['query_fold']):row['formula'] for row in contexts if row['outer_fold'] is None}})
    current=json.loads(candidate.read_text())
    bundle=root / 'release/stage3_bundle'
    put(bundle/'catalog/manifest.json',current)
    entry=bundle / 'src/inference/stage3_bundle.py'; entry.parent.mkdir(parents=True)
    entry.write_text('# Unit fixture entrypoint; never executed')
    bundle_manifest=put(bundle / 'stage3_bundle_manifest.json', {'format':'casmi26-stage3-offline-v1',
        'status':'STAGE3_BUNDLE_PREPARED','model_scope':'5fold_ensemble','torch_provider':'system_cuda','cuda_required':True, 'files':[{'path':'src/inference/stage3_bundle.py',
            'size_bytes':entry.stat().st_size,'sha256':A.sha256(entry)}]})
    put(bundle / 'model_provenance.json', {'model_scope':'5fold_ensemble','folds':[
        {'fold':fold, **{kind:{**bindings[(kind,(fold,))],'checkpoint_sha256':weights[(kind,(fold,))]}
                         for kind in ('retriever','formula')}} for fold in range(5)]})
    embedding_root=bundle/'fold_embeddings'; embedding_root.mkdir()
    embedding_folds=[]
    for fold in range(5):
        path=embedding_root/f'fold_{fold}/embeddings.npy';path.parent.mkdir();path.write_bytes(b'PRIVATE_EMBEDDING_BYTES'+str(fold).encode())
        bound=bindings[('retriever',(fold,))]
        embedding_folds.append({'fold':fold,'checkpoint_sha256':weights[('retriever',(fold,))],
            'training_audit_sha256':bound['training_audit_sha256'],'training_provenance':bound,
            'path':f'fold_{fold}/embeddings.npy','sha256':A.sha256(path),'size_bytes':path.stat().st_size,
            'row_keys_sha256':keys_sha,'shape':[4230017,256],'dtype':'float16','normalized':True})
    fp=embedding_root/'mechanical_fingerprints.npy';fp.write_bytes(b'PRIVATE_FP_BYTES')
    put(embedding_root/'fold_embeddings_manifest.json',{'format':'casmi26-fold-ensemble-catalogue-embeddings-v1',
        'purpose':'test_deployment_only','cv_use_allowed':False,'fusion':'mean_scores','rows':4230017,
        'row_keys_sha256':keys_sha,'candidate_db_cv_manifest_sha256':A.sha256(preserved),
        'shape':[4230017,256],'dtype':'float16','normalized':True,'folds':embedding_folds,
        'mechanical_fingerprints':{'path':'mechanical_fingerprints.npy','sha256':A.sha256(fp),
            'size_bytes':fp.stat().st_size,'shape':[4230017,533],'dtype':'uint8','bitorder':'little','bits':4263}})
    zipped=root / 'release/stage3_attachment/casmi26-stage3-runtime.zip'; zipped.parent.mkdir(parents=True)
    with zipfile.ZipFile(zipped,'w') as archive:
        archive.write(entry,'src/inference/stage3_bundle.py')
        archive.write(bundle_manifest,'stage3_bundle_manifest.json')
    put(zipped.parent/'stage3_runtime_archive.json', {'format':'casmi26-stage3-upload-v1','archive':zipped.name,
        'sha256':A.sha256(zipped),'size_bytes':zipped.stat().st_size,'bundle_manifest_sha256':A.sha256(bundle_manifest),
        'uncompressed_bytes':entry.stat().st_size+bundle_manifest.stat().st_size})
    submission=root / 'release/submission.csv'; submission.write_text('PRIVATE_QUERY,CCO_PRIVATE')
    assertions={'all_passed':True,'molecules':400,'assertions_count':10,
                'assertions':{name:True for name in A.ASSERTION_NAMES}, 'expected_ids':['PRIVATE_QUERY_LIST']}
    application=put(root / 'release/stage3_offline_inference_report.json', {
        'status':'STAGE3_OFFLINE_INFERENCE_COMPLETED','test_molecules':400,'test_spectra':600,'elapsed_seconds':10.,
        'submission_validation':assertions,'kaggle_submitted':False,'production_cv_blacklist_loaded':False,
        'python_socket_network_blocked':True,'network_isolation_verified':False,
        'bundle_verification':{'verified':True,'bundle_manifest_sha256':A.sha256(bundle_manifest)},
        'model_scope':'5fold_ensemble','inference_device':'cuda',
        'execution_environment':{'python_target_executed':'3.13','cpu_only_torch':False,'fresh_python_process':True,
            'inference_device':'cuda','cuda_available':True,'torch_provider':'system_cuda','system_cuda_torch_preserved':True,
            'module_origins_verified':{name:True for name in ('numpy','polars','pyarrow','rdkit','numba','llvmlite','PIL','torch')}}})
    guard=put(root / 'release/stage3_offline_guard_proof.json', {
        'status':'ACTUAL_400_OS_OFFLINE_INFERENCE_VERIFIED','external_guard_verified':True,'same_process_filter_reverified':True,
        'native_probes_bypass_python_audit_hooks':True,'thread_synchronized_filter_load':True,
        'inherited_socket_audit_verified':True,'threads_before_filter':1,'scientific_modules_loaded_before_filter':[],
        'inherited_socket_descriptors':[],'actual_test_inference_executed':True,'actual_400_assertions_passed':True,
        'model_scope':'5fold_ensemble','inference_device':'cuda','system_cuda_torch_preserved':True,
        'actual_test_molecules':400,'actual_test_spectra':600,'child_exit_code':0,'pid':123,'observed_child_pid':123,
        'independent_submission_validation':assertions,'inference_report_sha256':A.sha256(application),
        'actual_test_sha256':A.sha256(test),'bundle_manifest_sha256':A.sha256(bundle_manifest),
        'submission_sha256':A.sha256(submission),'entrypoint_sha256':A.sha256(entry),
        'whole_fresh_process_wall_seconds':12.,'kaggle_submitted':False})
    logs=root / 'runtime/session';logs.mkdir(parents=True)
    (logs / 'train.log').write_text('Traceback CCO_PRIVATE C6H6_PRIVATE secret-token-fixture\n' +
        json.dumps({'optimizer_steps':3,'loss':.2,'truth_formula':'C6H6_PRIVATE','url':'secret-token-fixture'})+'\n')
    monkeypatch.setenv('AUTODL_SSH_PASSWORD','secret-token-fixture')
    monkeypatch.setattr(A,'hardware_facts',lambda:{'devices':[{'name':'NVIDIA A40','memory_mib':49140}], 'gpu_query_succeeded':True})
    return root


@pytest.fixture
def public_return(completed_evidence):
    root=completed_evidence; output=root / 'final_return'
    manifest=A.archive_run(root,output,run_id='unit-run',receipt_nonce='a'*32)
    return root,output,manifest


def test_complete_archive_is_small_hash_only_and_excludes_all_structural_payloads(public_return):
    root,output,manifest=public_return
    archive=output / manifest['archive']['name']
    assert A.validate_returned_archive(archive,manifest,expected_run_id='unit-run',expected_nonce='a'*32)['verified']
    assert manifest['archive']['bytes'] <20*1024*1024
    with tarfile.open(archive,'r:gz') as handle:
        payload=b'\n'.join(handle.extractfile(member).read() for member in handle)
    for private in [b'CCO_PRIVATE',b'C6H6_PRIVATE',b'PRIVATE_QUERY_',b'PRIVATE_QUERY_LIST',b'PRIVATE_WEIGHT_BYTES',
                    b'PRIVATE_RAW_SPECTRA',b'secret-token-fixture',b'PRIVATE_FULL_RELEASE_ZIP']:
        assert private not in payload
    assert b'optimizer_steps' in payload and b'query_id_hash' in payload
    assert not any(path.suffix in {'.pt','.parquet','.sqlite'} for path in output.iterdir())
    assert (output / '.private/oof_hmac_key').stat().st_mode & 0o777 == 0o600
    assert manifest['actual_training_checkpoints']==30 and manifest['production_checkpoints']==0
    assert manifest['deployment_checkpoints']==10 and manifest['unused_historical_checkpoints']==20
    assert manifest['strict_nested_fusion_completed'] is False and manifest['model_scope']=='5fold_ensemble'
    assert manifest['candidate_scale_user_approved']['actual_candidate_rows'] == 4230017
    assert manifest['candidate_scale_user_approved']['ten_million_target_superseded'] is True
    assert not (root/'stage3/models/production').exists()
    with tarfile.open(archive,'r:gz') as handle:
        run=json.load(handle.extractfile('run_inventory.json'))
        evaluation=json.load(handle.extractfile('reports/evaluation_aggregate.json'))
        offline=json.load(handle.extractfile('reports/offline400_aggregate.json'))
    assert sum(row['used_for_deployment'] for row in run['checkpoints']) == 10
    assert sum(not row['used_for_deployment'] for row in run['checkpoints']) == 20
    assert evaluation['status'] == A.EVALUATION_STATUS
    assert evaluation['validation_protocol']['level2_crossfit_unbiased'] is False
    assert set(evaluation['candidate_contrasts']['expanded']) == set(A.ABLATIONS)
    assert offline['fresh_python313_cuda'] is True and offline['system_cuda_torch_preserved'] is True


def test_missing_training_or_actual400_proof_rejects_completion(completed_evidence):
    root=completed_evidence
    (root / 'stage3/models/pair_3_4/formula/formula_weights.pt').unlink()
    with pytest.raises(A.ArchiveRejected):
        A.archive_run(root,root/'rejected',run_id='reject',receipt_nonce='b'*32)
    assert not (root/'rejected/archive_manifest.json').exists()


def test_strict_nested_or_unbiased_claims_cannot_relabel_new_crossfit_contract(completed_evidence):
    report=json.loads((completed_evidence/'stage3/oof/stage3_oof_results.json').read_text())
    for key in ('strict_nested','level2_crossfit_unbiased'):
        wrong=copy.deepcopy(report);wrong['validation_protocol'][key]=True
        with pytest.raises(A.ArchiveRejected,match='honest five-outer'):
            A.validation_protocol(wrong)
    report['nested_fusion_completed']=True
    with pytest.raises(A.ArchiveRejected,match='honest five-outer'):
        A.validation_protocol(report)


def test_cpu_rehearsal_cannot_satisfy_new_gpu_ensemble_acceptance(completed_evidence):
    root=completed_evidence;path=root/'release/stage3_offline_inference_report.json'
    value=json.loads(path.read_text());value['execution_environment']['cpu_only_torch']=True
    value['execution_environment']['cuda_available']=False;put(path,value)
    with pytest.raises(A.ArchiveRejected,match='GPU fold-ensemble'):
        A.verify_offline400(root,path,root/'release/stage3_offline_guard_proof.json',
            root/'release/stage3_bundle/stage3_bundle_manifest.json',root/'release/submission.csv')


def test_release_cannot_substitute_a_pair_model_for_a_deployed_fold(completed_evidence):
    root=completed_evidence;path=root/'release/stage3_bundle/model_provenance.json'
    value=json.loads(path.read_text())
    value['folds'][0]['formula']['checkpoint_sha256']=A.sha256(root/'stage3/models/pair_0_1/formula/formula_weights.pt')
    put(path,value)
    with pytest.raises(A.ArchiveRejected,match='ten inventoried fold-ensemble'):
        A.archive_run(root,root/'wrong-model',run_id='wrong-model',receipt_nonce='b'*32)


def test_test_only_fold_embeddings_cannot_be_claimed_as_cv_embeddings(completed_evidence):
    root=completed_evidence;path=root/'release/stage3_bundle/fold_embeddings/fold_embeddings_manifest.json'
    value=json.loads(path.read_text());value['cv_use_allowed']=True;put(path,value)
    with pytest.raises(A.ArchiveRejected,match='deployment embeddings'):
        A.archive_run(root,root/'cv-embedding',run_id='cv-embedding',receipt_nonce='b'*32)


def test_returned_scale_contract_does_not_accept_arbitrary_new_metadata(public_return):
    _,output,manifest=public_return
    wrong=copy.deepcopy(manifest);wrong['candidate_scale_user_approved']['unreviewed_text']='not-public'
    with pytest.raises(A.ArchiveRejected,match='unallowlisted'):
        A.validate_returned_archive(output/manifest['archive']['name'],wrong)


def test_guard_smoke_or_false_named_assertion_never_counts_as_actual400(completed_evidence):
    root=completed_evidence
    guard=root/'release/stage3_offline_guard_proof.json'
    value=json.loads(guard.read_text());value['status']='GUARD_SMOKE_PASSED';put(guard,value)
    with pytest.raises(A.ArchiveRejected,match='actual400'):
        A.verify_offline400(root,root/'release/stage3_offline_inference_report.json',guard,
            root/'release/stage3_bundle/stage3_bundle_manifest.json',root/'release/submission.csv')


def test_pseudonym_key_is_not_returned_and_different_keys_break_external_linkage(completed_evidence,tmp_path):
    report=json.loads((completed_evidence/'stage3/oof/stage3_oof_results.json').read_text())
    A.pseudonymized_oof(report,tmp_path/'a',b'a'*32)
    A.pseudonymized_oof(report,tmp_path/'b',b'b'*32)
    a=(tmp_path/'a/oof_metrics/original_level2_crossfit.csv').read_text()
    b=(tmp_path/'b/oof_metrics/original_level2_crossfit.csv').read_text()
    assert a!=b and 'PRIVATE_QUERY_' not in a
    report['candidate_contrasts']['original']['ablations']['level2_crossfit']['details'][0]['rr']=.3
    with pytest.raises(A.ArchiveRejected,match='inconsistent'):
        A.pseudonymized_oof(report,tmp_path/'invalid',b'a'*32)


class FakeRemote:
    def __init__(self,archive,manifest,queue):
        self.archive,self.manifest,self.queue=archive,manifest,queue
        self.events=[]
    def connect(self):self.events.append('connect');return 'fixture'
    def close(self):self.events.append('close')
    def run(self,command,**kwargs):
        assert command.startswith('cat -- ')
        self.events.append('manifest')
        return SimpleNamespace(stdout=json.dumps(self.manifest))
    def download(self,source,target):
        assert json.loads(self.queue.read_text())['finish'] is False
        self.events.append('download');shutil.copy2(self.archive,target)
    def shutdown_and_verify(self,**kwargs):raise AssertionError('Receiver cannot power off')
    def start_job(self,*args,**kwargs):raise AssertionError('Receiver cannot dispatch work')


def local_control(tmp_path):
    session=put(tmp_path/'session.json',{'started_at_utc':'2026-12-04T01:00:00+00:00','active_phases':{},
        'phases':[{'id':'archive-final','exit_code':0,'completed_at_utc':'2026-12-04T03:00:00+00:00'}]})
    queue=put(tmp_path/'queue.json',{'phases':[{'id':'archive-final','command':'archive'}],'finish':False})
    return session,queue


def receive(remote,session,queue,output,**kwargs):
    return W.receive(remote,project=PROJECT,session_path=session,queue=queue,
        remote_manifest='/root/autodl-tmp/casmi26/final_return/archive_manifest.json',output=output,
        run_id='unit-run',receipt_nonce='a'*32,retry_delay=0,poll_seconds=0,**kwargs)


def test_verified_download_precedes_atomic_finish_and_never_claims_power(public_return,tmp_path):
    root,output,manifest=public_return;session,queue=local_control(tmp_path)
    remote=FakeRemote(output/manifest['archive']['name'],manifest,queue)
    record=receive(remote,session,queue,tmp_path/'returned')
    assert record['queue_finish_written'] and record['shutdown_action_performed'] is False
    assert remote.events==['connect','manifest','download','close']
    plan=json.loads(queue.read_text());assert plan['finish'] is True
    assert plan['verified_archive_receipt']['archive_sha256']==manifest['archive']['sha256']
    assert Path(record['local_archive']).is_file()


def test_bad_nonce_or_corrupt_archive_keeps_queue_open(public_return,tmp_path):
    root,output,manifest=public_return;session,queue=local_control(tmp_path)
    wrong=copy.deepcopy(manifest);wrong['receipt_nonce']='b'*32
    remote=FakeRemote(output/manifest['archive']['name'],wrong,queue)
    assert receive(remote,session,queue,tmp_path/'returned')['status']=='ARCHIVE_RECEIPT_FAILED'
    assert 'download' not in remote.events and json.loads(queue.read_text())['finish'] is False
    remote.manifest=manifest
    remote.download=lambda source,target:target.write_bytes(b'corrupt fixture')
    assert receive(remote,session,queue,tmp_path/'returned2')['status']=='ARCHIVE_RECEIPT_FAILED'
    assert json.loads(queue.read_text())['finish'] is False


def test_five_exhausted_receipt_reads_signal_existing_guardian_only_after_archive_success(public_return,tmp_path):
    root,output,manifest=public_return;session,queue=local_control(tmp_path)
    remote=FakeRemote(output/manifest['archive']['name'],manifest,queue)
    remote.download=Mock(side_effect=OSError('<html>private service credential</html>'))
    record=receive(remote,session,queue,tmp_path/'returned',shutdown_on_receipt_failure=True)
    assert remote.download.call_count==5 and record['guardian_failure_phase_queued']
    plan=json.loads(queue.read_text());assert plan['finish'] is False
    assert plan['phases'][-1]['command']=='exit 1' and plan['phases'][-1]['depends_on']==['archive-final']
    assert record['shutdown_action_performed'] is False
    assert 'private service credential' not in json.dumps(record)


def test_waiting_deadline_never_stops_long_training_or_connects(tmp_path):
    session=put(tmp_path/'session.json',{'started_at_utc':'current','active_phases':{'train':{}},'phases':[]})
    queue=put(tmp_path/'queue.json',{'phases':[{'id':'train','command':'training'}],'finish':False})
    remote=FakeRemote(None,{},queue)
    record=receive(remote,session,queue,tmp_path/'returned',timeout_seconds=.001,shutdown_on_receipt_failure=True)
    assert record['status']=='ARCHIVE_RECEIPT_FAILED' and not remote.events
    assert len(json.loads(queue.read_text())['phases'])==1


def test_queue_append_during_download_is_preserved_and_prevents_finish(public_return,tmp_path):
    root,output,manifest=public_return;session,queue=local_control(tmp_path)
    remote=FakeRemote(output/manifest['archive']['name'],manifest,queue)
    download=remote.download
    def changed(source,target):
        download(source,target)
        plan=json.loads(queue.read_text());plan['phases'].append({'id':'new-work','command':'work'});put(queue,plan)
    remote.download=changed
    record=receive(remote,session,queue,tmp_path/'returned')
    assert record['status']=='ARCHIVE_RECEIPT_FAILED'
    plan=json.loads(queue.read_text());assert plan['finish'] is False and plan['phases'][-1]['id']=='new-work'


def test_changed_current_training_bytes_or_cache_binding_rejects_old_reports(completed_evidence):
    root=completed_evidence
    (root/'raw/train.parquet').write_bytes(b'changed after training')
    with pytest.raises(A.ArchiveRejected,match='Current training inputs'):
        A.archive_run(root,root/'stale',run_id='stale',receipt_nonce='c'*32)
    assert not (root/'stale/archive_manifest.json').exists()


def test_same_size_zip_manifest_substitution_is_rejected(completed_evidence):
    root=completed_evidence
    path=root/'release/stage3_attachment/casmi26-stage3-runtime.zip'
    bundle=root/'release/stage3_bundle/stage3_bundle_manifest.json'
    with zipfile.ZipFile(path,'r') as source:
        content={item.filename:source.read(item) for item in source.infolist()}
    original=content['stage3_bundle_manifest.json']
    content['stage3_bundle_manifest.json']=original.replace(b'STAGE3_BUNDLE_PREPARED',b'STAGE3_BUNDLE_FORGED__')
    assert len(content['stage3_bundle_manifest.json'])==len(original)
    with zipfile.ZipFile(path,'w') as target:
        for name,data in content.items():target.writestr(name,data)
    wrapper=path.parent/'stage3_runtime_archive.json'
    value=json.loads(wrapper.read_text());value['sha256']=A.sha256(path);value['size_bytes']=path.stat().st_size;put(wrapper,value)
    with pytest.raises(A.ArchiveRejected,match='embedded bundle manifest'):
        A.verify_release_zip(path,bundle,A.inventory(root,path,'private_zip'))


def test_all_oof_contrasts_must_use_same_queries_and_allowed_strata(completed_evidence,tmp_path):
    report=json.loads((completed_evidence/'stage3/oof/stage3_oof_results.json').read_text())
    report['candidate_contrasts']['expanded']['ablations']['stage2_only']['details'][0]['molecule_id']='DIFFERENT_PRIVATE_QUERY'
    with pytest.raises(A.ArchiveRejected,match='different actual queries'):
        A.pseudonymized_oof(report,tmp_path/'mismatch',b'a'*32)


def test_negative_inventory_size_is_rejected_before_any_decompression(public_return,monkeypatch):
    root,output,manifest=public_return
    altered=copy.deepcopy(manifest);altered['files'][0]['bytes']=-1
    decompression=Mock(side_effect=AssertionError('must reject before gzip'))
    monkeypatch.setattr(A,'expanded_public_tar',decompression)
    with pytest.raises(A.ArchiveRejected,match='inventory entry'):
        A.validate_returned_archive(output/manifest['archive']['name'],altered)
    decompression.assert_not_called()


def test_expanded_tar_budget_blocks_compression_bombs_and_trailing_members(tmp_path):
    import gzip
    compressed=tmp_path/'bomb.tar.gz';compressed.write_bytes(gzip.compress(b'\0'*50000,mtime=0))
    with pytest.raises(A.ArchiveRejected,match='expanded budget'):
        with A.expanded_public_tar(compressed,1000):pass
    compressed.write_bytes(gzip.compress(b'content',mtime=0)+gzip.compress(b'private trailing member',mtime=0))
    with pytest.raises(A.ArchiveRejected,match='trailing gzip'):
        with A.expanded_public_tar(compressed,1000):pass


def test_transient_receipt_read_recovers_without_dispatch_or_failure_phase(public_return,tmp_path):
    root,output,manifest=public_return;session,queue=local_control(tmp_path)
    remote=FakeRemote(output/manifest['archive']['name'],manifest,queue)
    fetch=remote.run
    attempts=[]
    def flaky(command,**kwargs):
        attempts.append(1)
        if len(attempts)==1:raise OSError('private transient service response')
        return fetch(command,**kwargs)
    remote.run=flaky
    record=receive(remote,session,queue,tmp_path/'returned',shutdown_on_receipt_failure=True)
    assert record['queue_finish_written'] and len(attempts)==2
    assert len(json.loads(queue.read_text())['phases'])==1
    assert 'private transient service response' not in json.dumps(record)


def test_corrupted_download_is_retried_with_integrity_check_before_finish(public_return,tmp_path):
    root,output,manifest=public_return;session,queue=local_control(tmp_path)
    remote=FakeRemote(output/manifest['archive']['name'],manifest,queue)
    download=remote.download;attempts=[]
    def partial(source,target):
        attempts.append(1)
        if len(attempts)==1:target.write_bytes(b'partial transfer')
        else:download(source,target)
    remote.download=partial
    record=receive(remote,session,queue,tmp_path/'returned')
    assert record['queue_finish_written'] and len(attempts)==2
    assert record['read_retry_journal'][0]['operation']=='archive_download'


def test_controller_session_replacement_after_download_prevents_queue_finish(public_return,tmp_path):
    root,output,manifest=public_return;session,queue=local_control(tmp_path)
    remote=FakeRemote(output/manifest['archive']['name'],manifest,queue)
    download=remote.download
    def replaced(source,target):
        download(source,target)
        value=json.loads(session.read_text());value['started_at_utc']='new-session';put(session,value)
    remote.download=replaced
    record=receive(remote,session,queue,tmp_path/'returned',shutdown_on_receipt_failure=True)
    assert record['status']=='ARCHIVE_RECEIPT_FAILED' and json.loads(queue.read_text())['finish'] is False
    assert len(json.loads(queue.read_text())['phases'])==1


def test_archive_submission_assertion_contract_matches_actual_validator():
    from src.inference.submission import ASSERTION_NAMES
    assert A.ASSERTION_NAMES == ASSERTION_NAMES


def test_nested_formula_schedule_logs_are_projected_without_structures_or_raw_text(completed_evidence):
    root = completed_evidence
    nested = root / 'runtime/session/formula_schedule/pair_0_1/formula.log'
    nested.parent.mkdir(parents=True)
    nested.write_text('PRIVATE_NESTED_TRACE CCO_PRIVATE C6H6_PRIVATE\n' + json.dumps({
        'optimizer_steps': 17, 'loss': .125, 'truth_smiles': 'CCO_PRIVATE',
        'truth_formula': 'C6H6_PRIVATE', 'authorization': 'PRIVATE_NESTED_CREDENTIAL'}) + '\n')
    output = root / 'nested_return'
    manifest = A.archive_run(root, output, run_id='nested-run', receipt_nonce='c' * 32)
    with tarfile.open(output / manifest['archive']['name'], 'r:gz') as archive:
        payloads = {member.name: archive.extractfile(member).read() for member in archive}
    inventory = json.loads(payloads['run_inventory.json'])
    record = next(item for item in inventory['logs'] if item['path'].endswith('formula_schedule/pair_0_1/formula.log'))
    assert record['sha256'] == A.sha256(nested)
    assert record['bytes'] == nested.stat().st_size
    assert record['lines'] == 2 and record['retained_records'] == 1
    projected = [json.loads(line) for name, content in payloads.items() if name.startswith('logs/')
                 for line in content.splitlines()]
    assert any(row['progress'].get('optimizer_steps') == 17 and row['progress'].get('loss') == .125 for row in projected)
    joined = b'\n'.join(payloads.values())
    assert b'PRIVATE_NESTED' not in joined and b'CCO_PRIVATE' not in joined and b'C6H6_PRIVATE' not in joined


@pytest.mark.parametrize('kind', ['file', 'directory', 'ancestor', 'dangling'])
def test_recursive_log_scan_rejects_symlink_files_and_directories(tmp_path, kind):
    root, outside = tmp_path / 'run', tmp_path / 'outside'
    root.mkdir(); outside.mkdir()
    if kind == 'ancestor':
        (root / 'runtime').symlink_to(outside, target_is_directory=True)
    else:
        session = root / 'runtime/session'
        session.mkdir(parents=True)
        if kind == 'directory':
            (outside / 'nested').mkdir()
            (outside / 'nested/private.log').write_text('private external log')
            (session / 'linked').symlink_to(outside / 'nested', target_is_directory=True)
        elif kind == 'dangling':
            (session / 'dangling.log').symlink_to(outside / 'absent.log')
        else:
            (outside / 'private.log').write_text('private external log')
            (session / 'linked.log').symlink_to(outside / 'private.log')
    with pytest.raises(A.ArchiveRejected, match='symlink'):
        A.source_logs(root)


def test_log_scan_rejects_explicit_path_escape_before_reading(tmp_path):
    root, outside = tmp_path / 'run', tmp_path / 'outside'
    root.mkdir(); outside.mkdir()
    (outside / 'private.log').write_text('external private input')
    for path in (outside, root / '../outside'):
        with pytest.raises(A.ArchiveRejected, match='escapes'):
            A.source_logs(root, path)


def test_recursive_log_scan_enforces_entry_count_including_nonlogs(tmp_path):
    root = tmp_path / 'run'
    session = root / 'runtime/session'
    session.mkdir(parents=True)
    for name in ('a.log', 'b.pid', 'c.exit'):
        (session / name).touch()
    with pytest.raises(A.ArchiveRejected, match='entry limit'):
        A.source_logs(root, max_entries=2)


def test_recursive_log_scan_enforces_depth_and_total_log_count(tmp_path):
    root = tmp_path / 'run'
    session = root / 'runtime/session'
    (session / 'formula_schedule').mkdir(parents=True)
    for name in ('one.log', 'two.log', 'three.log'):
        (session / 'formula_schedule' / name).touch()
    with pytest.raises(A.ArchiveRejected, match='depth limit'):
        A.source_logs(root, max_depth=0)
    with pytest.raises(A.ArchiveRejected, match='log count'):
        A.source_logs(root, max_logs=2)
    assert len(A.source_logs(root, max_depth=1, max_logs=3)) == 3


def test_oversized_log_line_is_drained_with_bounded_reads_before_next_record(tmp_path, monkeypatch):
    source = tmp_path / 'runtime/session/nested/formula.log'
    source.parent.mkdir(parents=True)
    # A small limit exercises many chunks without allocating a huge test line.
    monkeypatch.setattr(A, 'MAX_LOG_LINE_BYTES', 64)
    source.write_bytes(b'PRIVATE_STRUCTURAL_LINE_' * 1000 + b'\n' + b'{"optimizer_steps": 9, "loss": 0.25}\n')
    summary = A.progress_log(tmp_path, source, tmp_path / 'projected.jsonl')
    assert summary['lines'] == 2 and summary['retained_records'] == 1
    assert summary['omitted_freeform_or_private_lines'] == 1
    assert summary['sha256'] == A.sha256(source) and summary['bytes'] == source.stat().st_size
    assert json.loads((tmp_path / 'projected.jsonl').read_text()) == {
        'source_line': 2, 'progress': {'optimizer_steps': 9, 'loss': .25}}
    class BoundedReader:
        def __init__(self): self.remaining = 1000
        def readline(self, size):
            assert 0 < size <= 65
            count = min(size, self.remaining)
            self.remaining -= count
            return b'x' * count
    digest = hashlib.sha256()
    assert list(A._bounded_log_lines(BoundedReader(), 1000, digest)) == [None]
    assert digest.hexdigest() == hashlib.sha256(b'x' * 1000).hexdigest()
