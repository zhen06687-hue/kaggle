"""Synthetic contract fixtures only; these tests never claim actual GPU/CV runs."""
import copy
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import polars as pl
import pytest

from src.inference import stage3_bundle as bundle
from src.inference import stage3_ensemble as ensemble


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def reports(tmp_path, *, hashes=None, checkpoints=None):
    hashes = hashes or {name: chr(97 + i) * 64 for i, name in enumerate((
        'raw_train_sha256', 'metadata_sha256', 'candidate_db_manifest_sha256', 'stage2_index_manifest_sha256'))}
    metric = {'overall': {'molecules': 1250, 'mrr_at_25': .2},
        'natural_products': {'molecules': 250, 'mrr_at_25': .25},
        'by_class': {str(i): {'molecules': n, 'mrr_at_25': .2} for i, n in ((1,416),(2,417),(3,417))},
        'by_fold': {str(i): {'molecules': 250, 'mrr_at_25': .2} for i in range(5)}, 'coverage': {}}
    contexts = []
    for fold in range(5):
        row = {'outer_fold': None, 'query_fold': fold}
        for kind in ('retriever', 'formula'):
            digest = checkpoints[(fold, kind)] if checkpoints else hashlib.sha256(f'{fold}{kind}'.encode()).hexdigest()
            row[kind] = {'checkpoint_sha256': digest, 'excluded_training_folds': [fold],
                'raw_train_sha256': hashes['raw_train_sha256'], 'metadata_sha256': hashes['metadata_sha256']}
            if kind == 'formula': row[kind].update(formal_training_completed=True, optimizer_steps=10)
        contexts.append(row)
    cv = {'status': ensemble.OUTER_STATUS, 'full_five_fold_cv_completed': True, 'nested_fusion_completed': False,
        'strict_nested_fusion_completed': False, 'fusion_method': 'level2_crossfit_other_four_outer_folds', **hashes,
        'validation_protocol': {'name': 'five_outer_folds_level2_crossfit', 'strict_nested': False,
            'level2_crossfit_unbiased': False, 'target_fold_labels_used_for_its_fusion_fit': 0},
        'checkpoints': contexts, 'candidate_contrasts': {name: {
            'ablations': {'fixed_prior': metric, 'level2_crossfit': metric},
            'fusion_weights': {str(i): {name: .2 for name in ensemble.FEATURES} for i in range(5)}}
            for name in ('original', 'expanded')}}
    formula = {'full_five_fold_formula_cv_completed': True, 'truth_candidate_injection': False,
        'enumeration_failures_counted_as_misses': True, 'metrics': {'molecules': 1250,'top_1':.2,'top_5':.4,'top_10':.5},
        'per_fold': {str(i): {'molecules':250} for i in range(5)},
        'checkpoint_provenance_by_fold': {str(row['query_fold']): row['formula'] for row in contexts}}
    return write(tmp_path/'cv.json',cv), write(tmp_path/'formula.json',formula)


def test_outer_proof_retains_exploratory_scope_and_exact_five_models(tmp_path):
    cv, formula = reports(tmp_path)
    proof = bundle.validate_evaluation_reports(cv, formula)
    assert proof['model_scope'] == '5fold_ensemble' and not proof['level2_crossfit_unbiased']
    assert len(proof['checkpoint_contexts']) == 5 and not proof['strict_nested_fusion_completed']
    assert bundle.production_fusion_config(cv)['weights'] == pytest.approx(dict.fromkeys(ensemble.FEATURES,.2))
    value = json.loads(cv.read_text());value['validation_protocol']['strict_nested']=True;write(cv,value)
    with pytest.raises(ValueError,match='limitations'): bundle.validate_evaluation_reports(cv,formula)


def test_formula_ensemble_keeps_failed_models_in_fixed_denominator(monkeypatch):
    from src.pipeline import stage3_batched_formula as batched
    prepared = object(); prepare = Mock(return_value=prepared)
    monkeypatch.setattr(batched,'prepare_formula_many',prepare)
    predictors=[SimpleNamespace(config='same',provenance={'fold':i},fold=i) for i in range(5)]
    def predict(p,groups,**kwargs):
        assert kwargs['prepared'] is prepared
        return [{'status':'ok','probabilities':{'C6H12O6':.9}} if p.fold==0 else
                {'status':'budget_exceeded','probabilities':{}} for group in groups]
    monkeypatch.setattr(batched,'predict_formula_many',predict)
    result=ensemble.EnsembleFormula(predictors).predict_many([[{'observed':1}], [{'observed':2}]])
    assert prepare.call_count==1 and len(result)==2
    assert result[0]['probabilities']['C6H12O6']==pytest.approx(.18)
    assert result[0]['diagnostics']['successful_models']==1 and result[0]['diagnostics']['ensemble_denominator']==5


def test_retrieval_ensemble_averages_aligned_scores_from_all_towers(monkeypatch):
    from src.pipeline import stage3_gpu_scoring as scoring
    predictors=[SimpleNamespace(provenance={'fold':i},fold=i) for i in range(5)]
    providers=list(range(5));seen=[]
    def score(p,groups,candidates,**kwargs):
        seen.append((p.fold,kwargs['molecular_provider']))
        return [np.full((len(rows),2),p.fold,dtype=np.float64) for rows in candidates]
    monkeypatch.setattr(scoring,'score_retriever_many',score)
    result=ensemble.EnsembleRetriever(predictors,providers).score_many([[],[]],[[1,2],[]])
    assert np.array_equal(result[0],np.full((2,2),2.)) and result[1].shape==(0,2)
    assert seen==[(i,i) for i in range(5)]


def test_gpu_bootstrap_only_selects_missing_dependencies_and_exact_rdkit(tmp_path,monkeypatch):
    names=['numpy','polars','polars-runtime-32','pyarrow','rdkit','pillow','numba','llvmlite']
    files=[]
    for name in names:
        path=tmp_path/'wheels'/(name.replace('-','_')+'-1.0-py3-none-any.whl')
        path.parent.mkdir(exist_ok=True);path.write_bytes(name.encode())
        files.append({'name':path.name,'sha256':bundle.file_sha256(path)})
    write(tmp_path/'wheel_proof.json',{'requirements':[name+'==1.0' for name in names],'files':files})
    monkeypatch.setattr(importlib.util,'find_spec',lambda name: None if name=='polars' else object())
    monkeypatch.setattr(importlib.metadata,'version',lambda name:'2025.9.1')
    plan=bundle.select_gpu_dependency_wheels(tmp_path)
    assert set(plan['requirements'])=={'rdkit==1.0','polars==1.0','polars-runtime-32==1.0'}
    assert plan['torch_installation_allowed'] is False and all('torch' not in name for name in plan['wheel_paths'])


def test_gpu_bootstrap_rejects_a_cpu_torch_wheel_in_selected_proof(tmp_path):
    path=tmp_path/'wheels/torch-2.15.0+cpu-cp313-cp313-manylinux_2_28_x86_64.whl'
    path.parent.mkdir();path.write_bytes(b'unit fixture')
    write(tmp_path/'wheel_proof.json',{'requirements':[], 'files':[{'name':path.name,'sha256':bundle.file_sha256(path)}]})
    with pytest.raises(ValueError,match='CUDA Torch'):bundle.select_gpu_dependency_wheels(tmp_path)


def test_five_fold_bundle_packages_actual_index_layout_without_production_gates(tmp_path,monkeypatch):
    """Real tiny arrays, mocked training gates; never an actual trained release."""
    from email.message import EmailMessage
    import shutil,zipfile
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from src.pipeline import stage3_evaluation,stage3_formula
    from src.retrieval.candidate_db import SourceSpec,build_candidate_db,CandidateDB
    from src.retrieval.catalog_embeddings import ENSEMBLE_FORMAT
    project=tmp_path/'repository/casmi26';assets=tmp_path/'assets';assets.mkdir()
    actual_project=Path(__file__).resolve().parents[1]
    for name in bundle.SOURCE_ALLOWLIST:
        target=project/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(actual_project/name,target)
    for name in ('requirements_stage2_lock.txt','requirements_stage3_models.txt'):shutil.copy2(actual_project/name,project/name)
    raw,metadata=assets/'raw',assets/'metadata';raw.write_bytes(b'raw fixture');metadata.write_bytes(b'metadata fixture')
    observed=write(assets/'observed.json',{'raw_sha256':bundle.file_sha256(raw)})
    source_file=assets/'authored.smi';smiles=['Cn1c(=O)c2c(ncn2C)n(C)c1=O','OCC1OC(O)C(O)C(O)C1O']
    source_file.write_text('\n'.join(smiles)+'\n')
    source=SourceSpec(name='coconut',path=str(source_file),sha256=bundle.file_sha256(source_file),
        provenance_url='https://example.org/authored-unit-fixture',license_id='CC0-1.0',license_url='https://example.org/cc0',
        license_reviewed=True,training_allowed=True,redistribution_allowed=True,review_date='2026-12-04')
    catalog=assets/'catalog';build_candidate_db([source],catalog);db=CandidateDB(catalog)
    preserved=assets/'cv_catalog.json';shutil.copy2(catalog/'manifest.json',preserved)
    index=assets/'index';index.mkdir()
    for name in bundle.INDEX_FILES:
        if name=='manifest.json':continue
        if name=='metadata.parquet':pl.DataFrame({'row_id':[0,1]}).write_parquet(index/name)
        else:np.save(index/name,np.arange(2))
    write(index/'manifest.json',{'status':'complete','files':[{'name':p.name,
        'size_bytes':p.stat().st_size,'sha256':bundle.file_sha256(p)} for p in sorted(index.iterdir())]})
    hashes={'raw_train_sha256':bundle.file_sha256(raw),'metadata_sha256':bundle.file_sha256(metadata),
        'candidate_db_manifest_sha256':bundle.file_sha256(preserved),'stage2_index_manifest_sha256':bundle.file_sha256(index/'manifest.json')}
    entries=[];checkpoint_hashes={};proofs={}
    for fold in range(5):
        entry={'fold':fold}
        for kind in ('retriever','formula'):
            folder=assets/'models'/f'fold_{fold}';folder.mkdir(parents=True,exist_ok=True)
            checkpoint=folder/(kind+'.pt');checkpoint.write_bytes(f'not-trained-{fold}-{kind}'.encode())
            audit=folder/(kind+'_audit.json');audit.write_bytes(f'audit-fixture-{fold}-{kind}'.encode())
            ids=folder/(kind+'_ids');ids.write_bytes(str(fold).encode())
            entry.update({kind+'_checkpoint':str(checkpoint),kind+'_training_audit':str(audit),kind+'_train_indices':str(ids)})
            checkpoint_hashes[(fold,kind)]=bundle.file_sha256(checkpoint)
            proofs[(fold,kind)]={'checkpoint_sha256':bundle.file_sha256(checkpoint),'training_audit_sha256':bundle.file_sha256(audit),
                'train_indices_sha256':bundle.file_sha256(ids),'excluded_training_folds':[fold],
                'raw_train_sha256':hashes['raw_train_sha256'],'metadata_sha256':hashes['metadata_sha256'],
                'observed_cache_manifest_sha256':bundle.file_sha256(observed),'training_rows':2}
        entries.append(entry)
    cv,formula_cv=reports(assets,hashes=hashes,checkpoints=checkpoint_hashes)
    def validated(checkpoint,audit,**kwargs):
        fold=kwargs['excluded_folds'][0];kind=Path(checkpoint).stem
        return proofs[(fold,kind)]
    monkeypatch.setattr(stage3_evaluation,'validate_checkpoint_provenance',validated)
    monkeypatch.setattr(stage3_evaluation,'validate_release_checkpoint_provenance',Mock(side_effect=AssertionError('all-clean gate prohibited')))
    loads=[]
    def load(path,**kwargs):
        assert kwargs['allow_production'] is False;loads.append(Path(path));return object()
    monkeypatch.setattr(stage3_evaluation.RetrieverPredictor,'from_checkpoint',load)
    monkeypatch.setattr(stage3_formula.FormulaPredictor,'from_checkpoint',load)
    embedding_root=assets/'fold_embeddings';embedding_root.mkdir()
    fp_path=embedding_root/'mechanical_fingerprints.npy';np.save(fp_path,np.asarray(db.fingerprints))
    def details(path,shape,dtype):return {'path':path.relative_to(embedding_root).as_posix(),
        'sha256':bundle.file_sha256(path),'size_bytes':path.stat().st_size,'shape':shape,'dtype':dtype}
    fold_records=[]
    for fold in range(5):
        path=embedding_root/f'fold_{fold}/embeddings.npy';path.parent.mkdir()
        values=np.zeros((2,256),dtype=np.float16);values[:,fold]=1;np.save(path,values)
        fold_records.append({'fold':fold,**details(path,[2,256],'float16'),
            'checkpoint_sha256':proofs[(fold,'retriever')]['checkpoint_sha256'],
            'training_audit_sha256':proofs[(fold,'retriever')]['training_audit_sha256'],
            'training_provenance':proofs[(fold,'retriever')], 'row_keys_sha256':bundle.file_sha256(catalog/'keys.npy'),'normalized':True})
    write(embedding_root/'fold_embeddings_manifest.json',{'format':ENSEMBLE_FORMAT,'purpose':'test_deployment_only',
        'cv_use_allowed':False,'latent_vectors_averaged':False,'rows':2,
        'candidate_db_cv_manifest_sha256':hashes['candidate_db_manifest_sha256'],
        'row_keys_sha256':bundle.file_sha256(catalog/'keys.npy'),'folds':fold_records,
        'mechanical_fingerprints':details(fp_path,[2,533],'uint8')})
    original=assets/'original.parquet';pl.DataFrame({'normalized_smiles':smiles,
        'exact_neutral_mass':[rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(s)) for s in smiles]}).write_parquet(original)
    stage2=write(assets/'stage2.json',{})
    wheels=assets/'wheels';wheels.mkdir()
    for pin in bundle.runtime_requirements(project):
        name,version=pin.split('==');normalized=name.replace('-','_');tag='py3-none-any'
        path=wheels/f'{normalized}-{version}-{tag}.whl';meta=EmailMessage()
        meta['Metadata-Version']='2.1';meta['Name']=name;meta['Version']=version
        with zipfile.ZipFile(path,'w') as z:
            z.writestr(f'{normalized}-{version}.dist-info/METADATA',meta.as_bytes())
            z.writestr(f'{normalized}-{version}.dist-info/WHEEL','Wheel-Version: 1.0\nTag: '+tag+'\n')
    license_path=assets/'license';license_path.write_text('CC0 unit fixture evidence')
    spec={'model_scope':'5fold_ensemble','folds':entries,'cv_root':str(assets/'cv_root'),
        'candidate_db':str(catalog),'candidate_db_cv_manifest':str(preserved),'fold_embeddings_root':str(embedding_root),
        'raw_train':str(raw),'metadata':str(metadata),'observed_cache_manifest':str(observed),
        'cv_selection_report':str(cv),'formula_cv_report':str(formula_cv),'stage2_index':str(index),
        'stage2_config':str(stage2),'original_candidates':str(original),'wheelhouse':str(wheels),
        'license_evidence':{'coconut':str(license_path)}}
    output=tmp_path/'release/bundle';result=bundle.prepare_bundle(spec,output,project=project)
    assert result['model_scope']=='5fold_ensemble' and len(loads)==10
    assert bundle.verify_bundle(output)['verified']
    assert not (output/'catalog/embeddings.npy').exists()
    assert len(list((output/'models').glob('fold_*/*.pt')))==10
    assert not any(path.name.startswith('torch-') for path in (output/'wheels').iterdir())
    assert all(row[kind]['excluded_training_folds']==[row['fold']] for row in json.loads((output/'model_provenance.json').read_text())['folds'] for kind in ('retriever','formula'))
    assert bundle.locate_bundle(output)==output


def test_batched_runner_reads_current_ids_and_retains_ten_checks_without_label_fields(tmp_path,monkeypatch):
    """Only the GPU numerical adapters are mocked; no GPU execution is claimed."""
    import torch
    from src.pipeline.stage3_evaluation import OriginalCandidateCatalogue
    from src.chemistry.official_identity import canonicalize_smiles_to_ik14
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    smiles='Cn1c(=O)c2c(ncn2C)n(C)c1=O';mass=float(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(smiles)))
    path=tmp_path/'original.parquet';pl.DataFrame({'normalized_smiles':[smiles],'exact_neutral_mass':[mass]}).write_parquet(path)
    originals=OriginalCandidateCatalogue(path);seen=[]
    class Neural:
        provenance={'model_scope':'5fold_ensemble'}
        def score_many(self,groups,candidates):
            seen.append(len(groups))
            assert all(not {'molecule_id','normalized_smiles','molecular_formula'} & set(row) for group in groups for row in group)
            return [np.asarray([[.8,.6] for _ in rows]).reshape(-1,2) for rows in candidates]
    class Formula:
        provenance={'model_scope':'5fold_ensemble'}
        def predict_many(self,groups):
            return [{'status':'ok','probabilities':{originals.candidates[0].formula:1.},
                'diagnostics':{'model_statuses':['ok']*5}} for _ in groups]
    test=tmp_path/'test.parquet';pl.DataFrame({'molecule_id':['arbitrary:α','007','third'],
        'precursor_mz':[mass+1.007276452]*3,'adduct':['[M+H]+']*3,
        'ms2_mzs':[[20.,30.]]*3,'ms2_normalized_intensities':[[.4,1.]]*3,
        'normalized_smiles':['poison-label']*3,'molecular_formula':['poison']*3}).write_parquet(test)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'get_device_name',lambda:'mock-device-not-real-GPU-evidence')
    monkeypatch.setattr(torch.cuda,'max_memory_allocated',lambda:0)
    output=tmp_path/'submission.csv'
    report=ensemble.run_ensemble_offline_inference(test,output,originals,Neural(),Formula(),
        weights=dict.fromkeys(ensemble.FEATURES,.2),expanded_database=None,
        stage2_predictor=lambda observed:[{'smiles':smiles,'fused_score':.7}],query_batch_size=2,expected_molecules=3)
    assert seen==[2,1] and report['query_batches']==2 and report['test_molecules']==3
    assert report['submission_validation']['all_passed'] and report['submission_validation']['assertions_count']==10
    assert set(pl.read_csv(output)['molecule_id'])=={'arbitrary:α','007','third'}
    assert all(value=={'ok':3} for value in report['formula_ensemble_status_counts_by_fold'].values())


def test_device_memory_caps_batches_and_explicit_overrides_are_reported(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'current_device',lambda:0)
    monkeypatch.setattr(torch.cuda,'get_device_name',lambda:'mock-memory-device')
    for key in ('QUERY_BATCH_SIZE','CANDIDATE_BATCH_SIZE','FORMULA_BATCH_SIZE'):
        monkeypatch.delenv('CASMI_STAGE3_'+key,raising=False)
    config={'query_batch_size':32,'candidate_batch_size':4096,'formula_batch_size':16}
    monkeypatch.setattr(torch.cuda,'get_device_properties',lambda device:SimpleNamespace(total_memory=16*2**30))
    small=bundle._gpu_execution_settings(config)
    assert [small[key] for key in config]==[8,512,8]
    monkeypatch.setattr(torch.cuda,'get_device_properties',lambda device:SimpleNamespace(total_memory=96*2**30))
    large=bundle._gpu_execution_settings(config)
    assert [large[key] for key in config]==[32,4096,16]
    monkeypatch.setenv('CASMI_STAGE3_QUERY_BATCH_SIZE','4')
    override=bundle._gpu_execution_settings(config)
    assert override['query_batch_size']==4 and override['batch_source']['query_batch_size']=='explicit_environment_or_cli'


def test_retrieval_oom_only_splits_batches_without_losing_models_or_candidates(monkeypatch):
    import torch
    from src.pipeline import stage3_gpu_scoring as scoring
    predictors=[SimpleNamespace(provenance={'fold':i},fold=i) for i in range(5)]
    def score(p,groups,candidates,**kwargs):
        if kwargs['query_batch_size']>2 or kwargs['candidate_batch_size']>2:
            raise torch.cuda.OutOfMemoryError('synthetic numerical adapter failure')
        return [np.asarray([[p.fold+value,p.fold+value] for value in rows],dtype=np.float64).reshape(-1,2) for rows in candidates]
    monkeypatch.setattr(scoring,'score_retriever_many',score)
    clear=Mock();monkeypatch.setattr(torch.cuda,'empty_cache',clear)
    model=ensemble.EnsembleRetriever(predictors,list(range(5)),query_batch_size=4,candidate_batch_size=4)
    candidates=[[10],[20,21],[],[30],[40]]
    result=model.score_many([[] for _ in candidates],candidates)
    for rows,values in zip(candidates,result):
        assert np.allclose(values,np.asarray([[2+v,2+v] for v in rows]).reshape(-1,2))
    assert model.runtime['oom_retries']==clear.call_count>0 and model.candidate_batch_size<=2
    retries=model.runtime['oom_retries'];model.score_many([[]],[[99]])
    assert model.runtime['oom_retries']==retries


def test_formula_oom_reuses_same_observed_universe_and_all_five_models(monkeypatch):
    import torch
    from src.pipeline import stage3_batched_formula as batched
    prepared=object();prepare=Mock(return_value=prepared)
    monkeypatch.setattr(batched,'prepare_formula_many',prepare)
    def predict(p,groups,**kwargs):
        assert kwargs['prepared'] is prepared
        if kwargs['batch_size']>1:raise torch.cuda.OutOfMemoryError('synthetic formula batch OOM')
        return [{'status':'ok','probabilities':{'CH4':.5}} for _ in groups]
    monkeypatch.setattr(batched,'predict_formula_many',predict)
    monkeypatch.setattr(torch.cuda,'empty_cache',Mock())
    model=ensemble.EnsembleFormula([SimpleNamespace(config='same',provenance={}) for _ in range(5)],batch_size=4)
    result=model.predict_many([[{}],[{}]])
    assert prepare.call_count==1 and model.batch_size==1 and model.runtime['oom_retries']==2
    assert all(row['probabilities']['CH4']==pytest.approx(.5) for row in result)


def test_deployment_preparation_id_mismatch_closes_the_owned_generator(monkeypatch):
    from src.inference import stage3_deployment_preparation as preparation
    closed=[]
    def malformed(*args,**kwargs):
        try:yield ('wrong-current-id',object())
        finally:closed.append(True)
    monkeypatch.setattr(preparation,'iter_deployment_prepared_queries',malformed)
    groups=[pl.DataFrame({'molecule_id':['actual-id'],'precursor_mz':[100.]})]
    with pytest.raises(ValueError,match='IDs or ordering'):
        list(ensemble._prepared_batches(groups,None,None,expanded_database=None,stage2_predictor=None,
            identity_cache=None,query_batch_size=1,preparation_root='/unit-fixture-only'))
    assert closed==[True]
