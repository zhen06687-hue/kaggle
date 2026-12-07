"""Authored tiny CPU producer fixtures are never evidence of formal training."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.retrieval import stage4_embeddings as E


def formal_fixture():
    implementation={name:hashlib.sha256(name.encode()).hexdigest() for name in ('training','loss','graph')}
    sha='a'*64
    provenance={k:sha for k in ('training_audit_sha256','train_indices_sha256','metadata_sha256','raw_train_sha256','observed_cache_manifest_sha256')}
    provenance['excluded_training_folds']=[0]
    cfg={'batch_size':256,'pretrain_epochs':6,'finetune_epochs':3,'pretrain_steps':6,'finetune_steps':3,
         'fingerprint_pos_weight':20.,'fingerprint_bce_weight':1.,'fingerprint_tanimoto_weight':1.,'fingerprint_cosine_weight':1.,
         'smoke_seconds':None,'smoke_steps':None,'d_model':512,'spectrum_layers':6}
    targets={'pretrain':{'molecules':3,'spectra':9,'windows':3},'domain_finetune':{'molecules':2,'spectra':4,'windows':2}}
    coverage=[]
    for phase,n in [('pretrain',6),('domain_finetune',3)]:
        for i in range(1,n+1):
            target=targets[phase]
            coverage.append({'phase':phase,'epoch':i,'molecules_covered':target['molecules'],
                'spectra_covered':target['spectra'],'training_windows':target['windows'],
                'expected':target.copy(),'all_molecules_covered':True,'all_spectra_covered':True})
    payload={'formal_training_completed':True,'completed_phases':['pretrain','domain_finetune'],'config':cfg,
        'training_provenance':provenance,'implementation_binding':implementation,'stage4_epoch_coverage':coverage}
    report={'kind':'stage4_retriever_training_completed','formal_training_completed':True,'completed_phases':payload['completed_phases'],
        'checkpoint_sha256':sha,'training_provenance':provenance,'implementation_binding':implementation,'config':cfg.copy(),
        'epoch_coverage':copy.deepcopy(coverage),'complete_molecule_epochs':{'pretrain':6,'domain_finetune':3},
        'phase_targets':targets,'optimizer_steps':9,'training_progress':{'phase_index':2},
        'training_pool_verification':{'formal_full_pool_verified':True,'provided_molecules':3,'provided_spectra':9}}
    audit={'train_molecules':3,'train_spectra':9}
    return payload,report,audit,implementation


def validate(payload,report,audit,implementation):
    return E.validate_formal_epoch_evidence(payload,report,audit,fold=0,checkpoint_sha256='a'*64,implementation_binding=implementation)


def test_formal_acceptance_requires_complete_audited_molecule_spectrum_epochs_not_old_steps():
    p,r,a,i=formal_fixture();result=validate(p,r,a,i)
    assert result['pretrain_epochs']==6 and result['domain_finetune_epochs']==3
    old={'completed_phases':['pretrain','domain_finetune'],'config':{'pretrain_steps':10000,'finetune_steps':2000}}
    with pytest.raises(ValueError):validate(old,r,a,i)


@pytest.mark.parametrize('change',[lambda p,r:p.update(formal_training_completed=False),
    lambda p,r:p['config'].update(smoke_steps=4),lambda p,r:p['config'].update(pretrain_epochs=5),
    lambda p,r:p['config'].update(finetune_epochs=2),lambda p,r:p['config'].update(batch_size=16),
    lambda p,r:p['config'].update(fingerprint_pos_weight=1.),
    lambda p,r:r.update(optimizer_steps=8),lambda p,r:r['training_progress'].update(phase_index=1),
    lambda p,r:p['training_provenance'].update(excluded_training_folds=[1]),
    lambda p,r:r['training_pool_verification'].update(formal_full_pool_verified=False),
    lambda p,r:r.update(kind='stage4_retriever_gpu_smoke'),lambda p,r:p['stage4_epoch_coverage'][0].update(spectra_covered=8)])
def test_incomplete_smoke_wrong_fold_or_weakened_head_recipe_is_not_relabelled_formal(change):
    p,r,a,i=formal_fixture();change(p,r)
    with pytest.raises(ValueError):validate(p,r,a,i)


@pytest.mark.parametrize('text',[
    'CC(=O)Oc1ccccc1C(=O)O', 'Cn1c(=O)c2c(ncn2C)n(C)c1=O',
    'C[N+](C)(C)CC(=O)[O-]', '[13CH3]C(=O)O',
    'N[C@@H](C)C(=O)O', 'OC1OC(O)C(O)C(O)C1O', 'CC(O)=CC(=O)c1ccccc1'])
def test_split_numeric_graph_and_reused_fp_are_byte_identical_to_literal_helper(text):
    from src.models.jestr_mist_retriever import _immutable_molecular_features,GRAPH_FEATURE_SCHEMA_VERSION
    original=_immutable_molecular_features.__wrapped__(text,False,True,GRAPH_FEATURE_SCHEMA_VERSION)
    result=E.catalogue_graph_record(text,original[-1],canonicalize=True)
    assert result==original


def test_canonicalization_cannot_be_declared_a_key_only_noop():
    from src.models.jestr_mist_retriever import _immutable_molecular_features,GRAPH_FEATURE_SCHEMA_VERSION
    text='CC(O)=CC(=O)c1ccccc1'
    old=_immutable_molecular_features.__wrapped__(text,False,True,GRAPH_FEATURE_SCHEMA_VERSION)
    fast=E.catalogue_graph_record(text,old[-1],canonicalize=False)
    assert fast!=old


@pytest.fixture
def fixture_inputs(tmp_path,monkeypatch):
    from src.retrieval.candidate_db import SourceSpec,build_candidate_db,sha256_file
    from src.models.jestr_mist_retriever import molecular_graph_batch,MolecularGraphEncoder
    from src.data.stage3_graph_cache import source_bindings
    torch.set_num_threads(2)
    text=tmp_path/'authored.smi';text.write_text('\n'.join(['CC(=O)Oc1ccccc1C(=O)O','Cn1c(=O)c2c(ncn2C)n(C)c1=O','OCC1OC(O)C(O)C(O)C1O'])+'\n')
    spec=SourceSpec(name='coconut',path=str(text),sha256=sha256_file(text),provenance_url='https://example.org/unit-fixture',
        license_id='CC0-1.0',license_url='https://creativecommons.org/publicdomain/zero/1.0/',license_reviewed=True,
        training_allowed=True,redistribution_allowed=True,review_date='2026-12-05')
    catalog=tmp_path/'catalog';build_candidate_db([spec],catalog)
    rows=E._Rows(catalog);graph=molecular_graph_batch([r[2] for r in rows.rows(0,len(rows))])
    old=tmp_path/'old';old.mkdir();fp=old/'mechanical_fingerprints.npy';np.save(fp,np.packbits(graph['fingerprints'].numpy().astype(np.uint8),axis=1,bitorder='little'))
    # An unreadable-quality old latent file cannot be used by this new producer.
    np.save(old/'old_teacher_vectors.npy',np.full((len(rows),256),np.nan,dtype='<f2'))
    meta={'format':'casmi26-fold-ensemble-catalogue-embeddings-v1','purpose':'test_deployment_only','cv_use_allowed':False,
        'rows':len(rows),'row_keys_sha256':rows.manifest['files']['keys.npy']['sha256'],
        'candidate_db_cv_manifest_sha256':rows.sha,'mechanical_graph':source_bindings(),
        'mechanical_fingerprints':{'path':fp.name,'sha256':E._sha(fp),'size_bytes':fp.stat().st_size,
            'shape':[len(rows),533],'bits':4263,'bitorder':'little','dtype':'uint8'}}
    manifest=old/'fold_embeddings_manifest.json';manifest.write_text(json.dumps(meta))
    models,proofs={},[]
    for fold in range(5):
        torch.manual_seed(710+fold);models[fold]=MolecularGraphEncoder(hidden=16,layers=1).eval()
        proofs.append({'fold':fold,'checkpoint_sha256':hashlib.sha256(f'authored-model-{fold}'.encode()).hexdigest(),
            'training_audit_sha256':'a'*64,'training_report_sha256':'b'*64,
            'training_provenance':{'excluded_training_folds':[fold]},'stage4_formal_evidence':{'fixture_only':True}})
    model_spec=tmp_path/'models.json';model_spec.write_text(json.dumps({'folds':[{'fold':f,'checkpoint':'authored-not-formal.pt'} for f in range(5)]}))
    monkeypatch.setattr(E,'_formal_models',lambda *a,**kw:(models,copy.deepcopy(proofs)))
    options=dict(candidate_db=catalog,fold_models=model_spec,mechanical_manifest=manifest,cv_root=tmp_path/'cv',
        raw_train=tmp_path/'raw',metadata=tmp_path/'metadata',observed_cache_manifest=tmp_path/'observed',output=tmp_path/'new',
        workers=1,cpu_task_rows=1,batch_size=2,shard_rows=2,max_pending=2,device='cpu',precision='fp32',reserve_bytes=0)
    return options,models,proofs,rows,graph,meta


def test_new_weights_reencode_five_spaces_hardlink_fp_prune_only_new_shards_and_resume(fixture_inputs):
    options,models,_,rows,graph,old_meta=fixture_inputs
    old_manifest=Path(options['mechanical_manifest']).read_bytes();catalog_manifest=(Path(options['candidate_db'])/'manifest.json').read_bytes()
    report=E.embed_stage4_catalogue(**options,prune_shards=True)
    assert report['format']==E.FORMAT and report['cv_use_allowed'] is True and report['formal_cv_completed'] is False
    assert report['old_learned_vectors_reused'] is False and report['new_weights_encoded'] is True
    assert report['canonicalization_elided'] is False and report['statistics_this_run']['literal_canonicalization_calls']==len(rows)
    assert report['mechanical_fingerprints']['hardlink_verified'] is True and report['fingerprints_recomputed'] is False
    assert report['statistics_this_run']['max_actual_rows']<=2
    output=Path(options['output'])
    assert (output/'mechanical_fingerprints.npy').samefile(Path(options['mechanical_manifest']).parent/'mechanical_fingerprints.npy')
    vectors=[]
    for fold in range(5):
        actual=np.load(output/f'fold_{fold}/embeddings.npy');vectors.append(actual)
        with torch.inference_mode():expected=models[fold](**graph).numpy()
        assert actual.dtype==np.float16 and np.allclose(actual,expected,atol=4e-4)
    assert not np.allclose(vectors[0],vectors[1])
    receipts=list((output/'shards').glob('*/complete.json'))
    assert len(receipts)==2 and all(json.loads(p.read_text())['files_pruned'] for p in receipts)
    assert not list((output/'shards').glob('*/fold_*.npy'))
    resumed=E.embed_stage4_catalogue(**options,resume=True,prune_shards=True)
    assert resumed['completion_receipt_reused'] is True and resumed['current_run_final_arrays_verified'] is True
    assert Path(options['mechanical_manifest']).read_bytes()==old_manifest
    assert (Path(options['candidate_db'])/'manifest.json').read_bytes()==catalog_manifest


def test_corrupt_completed_final_array_after_prune_is_never_called_success(fixture_inputs):
    options,*_=fixture_inputs;E.embed_stage4_catalogue(**options,prune_shards=True)
    target=Path(options['output'])/'fold_0/embeddings.npy';b=target.read_bytes();target.write_bytes(b[:-1]+bytes([b[-1]^1]))
    with pytest.raises(ValueError,match='final learned assets changed'):E.embed_stage4_catalogue(**options,resume=True)


def test_complete_shard_corruption_is_not_hidden_by_valid_final_indices(fixture_inputs):
    options,*_=fixture_inputs;E.embed_stage4_catalogue(**options)
    target=next((Path(options['output'])/'shards').glob('*/fold_0.npy'));b=target.read_bytes();target.write_bytes(b[:-1]+bytes([b[-1]^1]))
    with pytest.raises(ValueError,match='shard bytes changed'):E.embed_stage4_catalogue(**options,resume=True)


def test_changed_model_binding_cannot_resume_old_new_weight_shards(fixture_inputs):
    options,_,proofs,*_=fixture_inputs;E.embed_stage4_catalogue(**options)
    proofs[0]['checkpoint_sha256']='f'*64
    with pytest.raises(ValueError,match='another source/model'):E.embed_stage4_catalogue(**options,resume=True)


def test_interrupted_partial_encoding_resumes_only_complete_source_bound_shards(fixture_inputs,monkeypatch):
    options,*_=fixture_inputs
    original=E._encode_shard
    def stop_after_first(*args,**kwargs):
        if args[2]>0:raise RuntimeError('authored crash between complete shards')
        return original(*args,**kwargs)
    monkeypatch.setattr(E,'_encode_shard',stop_after_first)
    with pytest.raises(RuntimeError,match='authored crash'):E.embed_stage4_catalogue(**options)
    output=Path(options['output']);receipt=next((output/'shards').glob('*/complete.json'))
    first_before=receipt.read_bytes()
    assert not (output/'fold_embeddings_manifest.json').exists()
    monkeypatch.setattr(E,'_encode_shard',original)
    report=E.embed_stage4_catalogue(**options,resume=True)
    assert report['resumed_complete_rows']==2
    assert report['statistics_this_run']['literal_canonicalization_calls']==1
    assert receipt.read_bytes()==first_before


def test_interrupted_owned_shard_pruning_requires_verified_finals_and_preserves_receipts(fixture_inputs):
    options,*_=fixture_inputs;E.embed_stage4_catalogue(**options)
    folder=next((Path(options['output'])/'shards').iterdir());receipt=folder/'complete.json'
    proof=json.loads(receipt.read_text());proof['prune_intent']=True;E._atomic(receipt,proof)
    (folder/'fold_0.npy').unlink()
    report=E.embed_stage4_catalogue(**options,resume=True,prune_shards=True)
    assert report['current_run_final_arrays_verified'] is True
    assert json.loads(receipt.read_text())['files_pruned'] is True
    assert receipt.exists() and not list(folder.glob('fold_*.npy'))


def test_oom_retry_keeps_every_row_and_every_independent_fold(fixture_inputs):
    options,models,_,rows,_,_=fixture_inputs
    from src.models.jestr_mist_retriever import _immutable_molecular_features,GRAPH_FEATURE_SCHEMA_VERSION
    features=[_immutable_molecular_features.__wrapped__(text,False,True,GRAPH_FEATURE_SCHEMA_VERSION)
              for _,_,text in rows.rows(0,len(rows))]
    class FailLarge(torch.nn.Module):
        def __init__(self,inner):super().__init__();self.inner=inner
        def forward(self,**graph):
            if graph['batch'].max().item()>0:raise torch.cuda.OutOfMemoryError('authored batch limit')
            return self.inner(**graph)
    limited={f:(FailLarge(m) if f==1 else m) for f,m in models.items()}
    stats={'oom_retries':0,'max_actual_rows':0,'max_actual_nodes':0}
    pieces=list(E._encode(features,limited,'cpu','fp32',750000,2000000,stats))
    assert stats['oom_retries']>0
    assert [(a,b) for a,b,_ in pieces]==[(0,1),(1,2),(2,3)]
    assert all(set(vectors)==set(range(5)) and all(v.shape==(1,256) for v in vectors.values())
               for _,_,vectors in pieces)


def test_no_low_disk_or_overlapping_path_workaround_deletes_old_assets(fixture_inputs):
    options,*_=fixture_inputs
    with pytest.raises(OSError,match='Insufficient'):E.embed_stage4_catalogue(**{**options,'reserve_bytes':2**100})
    assert not (Path(options['output'])/'fold_embeddings_manifest.json').exists()
    with pytest.raises(ValueError,match='separate'):E.embed_stage4_catalogue(**{**options,'output':Path(options['candidate_db'])/'illegal'})


def test_cli_has_no_zero_canonicalization_or_old_cv_report_escape_hatch(tmp_path):
    path=Path(__file__).resolve().parents[1]/'scripts/embed_stage4_catalog.py';s=importlib.util.spec_from_file_location('embed_stage4_cli',path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    p=m.parser();args=[]
    for name in ('candidate-db','fold-models','mechanical-manifest','cv-root','raw-train','metadata','observed-cache-manifest','output'):
        args.extend(['--'+name,str(tmp_path/name)])
    cfg=p.parse_args(args);assert cfg.batch_size==4096 and cfg.cpu_task_rows==256 and cfg.precision=='bf16'
    assert cfg.prune_shards is False and cfg.device=='cuda'
    with pytest.raises(SystemExit):p.parse_args(args+['--skip-formal-proof'])
