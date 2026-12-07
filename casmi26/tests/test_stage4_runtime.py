"""Mechanical row binding, scalar score oracles and mask/oom coverage fixtures.

The authored vectors and synthetic timing examples are NOT trained-model or
real400 performance evidence. CUDA control-flow tests deliberately raise a
synthetic OOM on CPU; no GPU success is inferred from them.
"""
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torch import nn

from src.retrieval.stage4_catalog import Stage4Catalog, OnceSHA256Verifier, STAGE4_EMBEDDING_FORMAT
from src.inference.stage4_runtime import (BatchedStage4Retriever, IndexedCandidate,
    CHANNELS, fingerprint_score_matrices, estimate_full_inference)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def details(path):
    return {'sha256': sha(path), 'size_bytes': path.stat().st_size}


@pytest.fixture
def assets(tmp_path):
    root, embedded = tmp_path/'catalog', tmp_path/'embeddings'
    root.mkdir(); embedded.mkdir()
    n = 4
    values = {'masses': np.array([140., 160., 180., 200.], dtype='<f8'),
        'keys': np.array([c*14 for c in 'ABCD'], dtype='S14'),
        'source_flags': np.array([3, 66, 12, 128], dtype='<u4'),
        'np_likeness': np.array([1., 2., 3., -1.], dtype='<f2'),
        'formula_hashes': np.array([101, 102, 103, 104], dtype='<u8')}
    smiles = ['CC', 'CO', 'CN', 'CCC']
    encoded = [s.encode() for s in smiles]
    values['smiles_offsets'] = np.r_[0, np.cumsum(list(map(len, encoded)))].astype('<u8')
    for name, value in values.items(): np.save(root/(name+'.npy'), value)
    (root/'smiles.utf8').write_bytes(b''.join(encoded))
    pq.write_table(pa.table({'tautomer_inchikey14':[c*14 for c in 'ABCD'],'molecular_formula': ['C2H6', 'CH4O', 'CH5N', 'C3H8']}),root/'structures.parquet', row_group_size=2)
    manifest = {'format_version': 1, 'rows': n,
        'source_flags': {'train':1, 'coconut':2, 'lotus':4, 'npatlas':8, 'hmdb':16, 'chebi':32, 'massspecgym':64, 'pubchem':128},
        'files': {p.name: details(p) for p in root.iterdir()}}
    (root/'manifest.json').write_text(json.dumps(manifest))
    bits = np.zeros((n, 4263), dtype=np.uint8)
    for i in range(n): bits[i, [i, i+7, i+100]] = 1
    np.save(embedded/'mechanical_fingerprints.npy', np.packbits(bits, axis=1, bitorder='little'))
    hashes = {f:hashlib.sha256(f'authored-fold-{f}'.encode()).hexdigest() for f in range(5)}
    entries = []
    for f in range(5):
        vector = np.zeros((n,256),dtype='<f2')
        vector[np.arange(n),np.arange(n)+f] = 1
        path = embedded/f'fold_{f}.npy'; np.save(path,vector)
        entries.append({'fold':f,'path':path.name,'checkpoint_sha256':hashes[f],
            'normalized':True, 'training_provenance':{'excluded_training_folds':[f]}, **details(path)})
    meta = {'format':'casmi26-fold-ensemble-catalogue-embeddings-v1','purpose':'test_deployment_only','cv_use_allowed':False,
        'rows':n,'dimension':256,'latent_vectors_averaged':False,
        'candidate_db_cv_manifest_sha256':sha(root/'manifest.json'),'row_keys_sha256':sha(root/'keys.npy'),
        'folds':entries,'mechanical_fingerprints':{'path':'mechanical_fingerprints.npy',**details(embedded/'mechanical_fingerprints.npy')}}
    (embedded/'fold_embeddings_manifest.json').write_text(json.dumps(meta))
    return root,embedded,hashes,values,bits


def catalog(assets, **kwargs):
    root, embedded, hashes, _, _ = assets
    return Stage4Catalog(root,embedded,hashes,**kwargs)


class Spectrum(nn.Module):
    def __init__(self, fold, *, oom_above=None):
        super().__init__();self.fold=fold;self.oom_above=oom_above
        z=torch.zeros(3,256)
        for q in range(3):z[q,(fold + fold%2 + q)%256]=1
        self.register_buffer('z',z)
        self.register_buffer('fp', torch.linspace(-2,4,4263).repeat(3,1)+(fold+torch.arange(3))[:,None]*.1)
    def forward(self,index):
        if self.oom_above is not None and len(index)>self.oom_above:
            raise torch.cuda.OutOfMemoryError('synthetic CPU control-flow fixture')
        return {'embedding':self.z[index], 'fingerprint_logits':self.fp[index]}


class Molecular(nn.Module):
    def __init__(self, *, forbidden=False):
        super().__init__();self.forbidden=forbidden;self.calls=0
        basis=torch.zeros(256);basis[250]=1;self.register_buffer('basis',basis)
    def forward(self, fingerprints, **kwargs):
        assert not self.forbidden,'Library rows must never enter the molecular tower'
        self.calls+=1;return self.basis.expand(len(fingerprints),-1)


def predictors(hashes, **kwargs):
    return {f:SimpleNamespace(spectrum=Spectrum(f,**kwargs).eval(),molecular=Molecular().eval(),
        device='cpu',provenance={'checkpoint_sha256':h,'excluded_training_folds':[f]}) for f,h in hashes.items()}


def collate(groups, device):
    return {'index':torch.tensor([g['index'] for g in groups],device=device)}


def known(row):
    return IndexedCandidate(key='ABCD'[row]*14,catalog_row_id=row)


def graph_records(strings):
    records=[]
    for text in strings:
        packed=np.zeros(533,dtype=np.uint8);packed[0]=1
        records.append((1,np.zeros((1,32),dtype='<f4').tobytes(),0,
            np.zeros((0,2),dtype='<i8').tobytes(),np.zeros((0,8),dtype='<f4').tobytes(),packed.tobytes()))
    return records


def oracle(logits,target,pos_weight,temp):
    calibrated=(logits-np.log(pos_weight))/temp
    p=1/(1+np.exp(-calibrated));overlap=p@target
    return np.array([calibrated@target,((calibrated@target)-np.logaddexp(0,calibrated).sum())/len(p),
        overlap/(p.sum()+target.sum()-overlap),overlap/max(1e-12,np.linalg.norm(p)*np.linalg.norm(target))])


def test_direct_rows_are_read_only_and_keep_order_sources_formulas(assets,monkeypatch):
    table=catalog(assets)
    import src.chemistry.official_identity as identity
    monkeypatch.setattr(identity,'canonicalize_smiles_to_ik14',lambda *a:pytest.fail('No chemistry allowed for known rows'))
    got=table.rows([3,0,3],expected_keys=['D'*14,'A'*14,'D'*14],include_smiles=True,unpack_fingerprints=True)
    assert got['catalog_row_id'].tolist()==[3,0,3]
    assert got['source_flags'].tolist()==[128,3,128]
    assert got['smiles']==['CCC','CC','CCC']
    assert table.formulas([3,0,2,1])==['C3H8','C2H6','CH5N','CH4O']
    assert np.array_equal(got['fingerprints'],assets[-1][[3,0,3]])
    assert all(isinstance(a,np.memmap) and not a.flags.writeable for a in table.arrays.values())
    assert not table.embeddings[0].flags.writeable and table.report()['integrity']['asset_bytes_copied']==0


@pytest.mark.parametrize('ids',[[-1],[4],[1.],[True],[[1]]])
def test_invalid_row_ids_never_silently_fallback(assets,ids):
    with pytest.raises((ValueError,IndexError)):catalog(assets).rows(ids)


def test_row_key_mismatch_checkpoint_and_mask_rejected(assets):
    table=catalog(assets,denied_catalog_keys=['A'*14])
    with pytest.raises(ValueError,match='Masked'):table.rows([0])
    with pytest.raises(ValueError,match='binding'):table.rows([1],expected_keys=['A'*14])
    assert table.search_mass(140,0).tolist()==[]
    assert table.search_mass(160,0).tolist()==[1]
    with pytest.raises(ValueError,match='Masked'):table.vectors(0,[2],denied_row_ids=[2])
    with pytest.raises(ValueError,match='checkpoint'):Stage4Catalog(assets[0],assets[1],{**assets[2],0:'f'*64})


def test_full_sha_once_is_real_and_changed_entity_is_rehashed(tmp_path):
    p=tmp_path/'x';p.write_bytes(b'original');v=OnceSHA256Verifier();want=sha(p)
    assert v.verify(p,want)['hash_read_this_call'] is True
    assert v.verify(p,want)['same_process_proof_reused'] is True
    assert v.hash_reads==1 and v.bytes_hashed==8 and v.cache_hits==1
    before=p.stat();p.write_bytes(b'corrupt!')
    import os;os.utime(p,ns=(before.st_atime_ns,before.st_mtime_ns))
    with pytest.raises(ValueError,match='SHA-256'):v.verify(p,want)
    assert v.report()['persistent_receipt_used_to_skip_hashes'] is False


def test_mutation_symlink_and_manifest_binding_fail_closed(assets,tmp_path):
    root,embedded,hashes,_,_=assets
    with pytest.raises(ValueError,match='Manifest'):Stage4Catalog(root,embedded,hashes,expected_catalog_manifest_sha256='a'*64)
    path=root/'source_flags.npy';original=path.read_bytes();path.unlink();(root/'private.npy').write_bytes(original);path.symlink_to(root/'private.npy')
    with pytest.raises(ValueError,match='symlink'):catalog(assets)


def test_same_verifier_avoids_rehashing_for_another_bound_view(assets):
    verifier=OnceSHA256Verifier();a=catalog(assets,verifier=verifier);reads=verifier.hash_reads
    b=catalog(assets,verifier=verifier)
    assert verifier.hash_reads==reads and verifier.cache_hits==reads
    assert b.report()['integrity']['hash_reads']==reads


def cv_assets(assets, *, excluded=True):
    p=assets[1]/'fold_embeddings_manifest.json';j=json.loads(p.read_text());j.update(format=STAGE4_EMBEDDING_FORMAT,purpose='fold_bound_cv_and_deployment',cv_use_allowed=True)
    j['folds'][0]['training_provenance']['excluded_training_folds']=[0] if excluded else []
    p.write_text(json.dumps(j));return Stage4Catalog(assets[0],assets[1],{0:assets[2][0]},usage='cv',query_fold=0)


def test_cv_cannot_relabel_old_deployment_assets_and_requires_query_exclusion(assets):
    with pytest.raises(ValueError,match='prohibited in CV'):Stage4Catalog(assets[0],assets[1],{0:assets[2][0]},usage='cv',query_fold=0)
    with pytest.raises(ValueError,match='exclude'):cv_assets(assets,excluded=False)
    table=cv_assets(assets);p=predictors({0:assets[2][0]});p[0].provenance['excluded_training_folds']=[]
    with pytest.raises(ValueError,match='exclude'):BatchedStage4Retriever(table,p,device='cpu',collate=collate)


def test_vectorized_calibrated_channels_match_scalar_oracle():
    logits=torch.tensor([[1.,-2.,3.,.1],[-1.,2.,.3,4.]])
    target=torch.tensor([[1.,0.,1.,0.],[0.,0.,0.,0.]])
    result=fingerprint_score_matrices(logits,target,pos_weight=20.,temperature=2.)
    names=CHANNELS[1:]
    for q in range(2):
        for c in range(2):
            actual=np.array([result[n][q,c] for n in names]);expected=oracle(logits[q].numpy(),target[c].numpy(),20.,2.)
            assert np.allclose(actual,expected,atol=2e-7)


def test_all_known_batched_scores_preserve_independent_spaces_without_graphs(assets):
    table=catalog(assets);p=predictors(assets[2]);
    for x in p.values():x.molecular.forbidden=True
    def forbidden(*a):pytest.fail('Known candidates must not build graphs')
    runtime=BatchedStage4Retriever(table,p,device='cpu',candidate_batch_size=2,query_batch_size=1,
        graph_builder=forbidden,collate=collate,pos_weight=20.,temperature=2.)
    groups=[[known(0),known(1),known(0)],[known(3),known(1)]]
    out=runtime.score_many([{'index':0},{'index':1}],groups)
    for q,candidates in enumerate(groups):
        for at,c in enumerate(candidates):
            expected=[]
            for fold in range(5):
                z=p[fold].spectrum.z[q].numpy();v=table.vectors(fold,[c.catalog_row_id])[0]
                expected.append(np.r_[z@v,oracle(p[fold].spectrum.fp[q].numpy(),assets[-1][c.catalog_row_id],20.,2.)])
            assert np.allclose(out[q][at],np.mean(expected,axis=0),atol=2e-5)
    assert out[0][0,0]==pytest.approx(.6)
    assert np.array_equal(out[0][0],out[0][2])
    profile=runtime.last_profile
    assert profile['unique_candidates']==3 and profile['candidate_occurrences']==5
    assert profile['candidate_row_evaluations']==3 and profile['external_graph_preparations']==0
    assert profile['catalogue_graph_preparations']==0 and profile['actual_cuda'] is False


def test_virtual_product_matching_a_masked_key_remains_dynamic_and_deduplicated(assets):
    table=catalog(assets,denied_catalog_keys=['A'*14]);p=predictors(assets[2]);calls=[]
    def build(strings):calls.extend(strings);return graph_records(strings)
    runtime=BatchedStage4Retriever(table,p,device='cpu',graph_builder=build,collate=collate)
    virtual=IndexedCandidate('A'*14,None,'CNC',origin='virtual_np',parent_key='B'*14)
    out=runtime.score_many([{'index':0},{'index':1}],[[known(1),virtual],[virtual]])
    assert calls==['CNC'] and all(x.molecular.calls==1 for x in p.values())
    assert out[0].shape==(2,5) and out[1].shape==(1,5)
    assert runtime.last_profile['external_graph_preparations']==1
    with pytest.raises(ValueError,match='Masked'):runtime.score_many([{'index':0}],[[known(0)]])
    with pytest.raises(ValueError,match='Generated'):runtime.score_many([{'index':0}],[[IndexedCandidate('B'*14,1,'CO',origin='virtual_np')]])


@pytest.mark.parametrize('change',[{'key':'A'*14},{'smiles':'alias'},{'exact_mass':161.}])
def test_false_known_row_binding_never_turns_into_graph_fallback(assets,change):
    runtime=BatchedStage4Retriever(catalog(assets),predictors(assets[2]),device='cpu',collate=collate)
    c={'key':'B'*14,'catalog_row_id':1,'origin':'catalog',**change}
    with pytest.raises(ValueError,match='binding'):runtime.score_many([{'index':0}],[[c]])


def test_query_and_candidate_oom_retries_keep_every_query_and_candidate_once(assets,monkeypatch):
    table=catalog(assets);p=predictors(assets[2],oom_above=1);calls=[]
    runtime=BatchedStage4Retriever(table,p,device='cpu',query_batch_size=3,candidate_batch_size=4,
        collate=collate,graph_builder=lambda s:(calls.extend(s) or graph_records(s)))
    original=runtime._score_block
    def limited(block,*args):
        if len(block)>1:raise torch.cuda.OutOfMemoryError('synthetic CPU control-flow fixture')
        return original(block,*args)
    monkeypatch.setattr(runtime,'_score_block',limited)
    virtual=IndexedCandidate('Z'*14,None,'CNC',origin='external')
    groups=[[known(0),known(1),virtual],[known(2)],[known(3),virtual]]
    out=runtime.score_many([{'index':q} for q in range(3)],groups)
    assert [x.shape for x in out]==[(3,5),(1,5),(2,5)] and all(np.isfinite(x).all() for x in out)
    assert calls==['CNC'] and runtime.last_profile['external_graph_preparations']==1
    assert runtime.last_profile['candidate_row_evaluations']==5
    assert runtime.last_profile['candidate_oom_retries']>0 and runtime.last_profile['query_oom_retries']>0


def test_predictor_binding_and_training_mode_are_not_silently_accepted(assets):
    p=predictors(assets[2]);p[0].provenance['checkpoint_sha256']='f'*64
    with pytest.raises(ValueError,match='binding'):BatchedStage4Retriever(catalog(assets),p,device='cpu')
    p=predictors(assets[2]);p[0].spectrum.train()
    with pytest.raises(ValueError,match='eval-mode'):BatchedStage4Retriever(catalog(assets),p,device='cpu')


def test_cold_and_measured_fixed_costs_are_not_scaled_400_times():
    value=estimate_full_inference(cold_start_seconds=100.,measured_inference_seconds=13.,
        measured_molecules=3,one_time_inference_seconds=10.)
    assert value['estimated_total_seconds']==510. and value['warm_seconds_per_molecule']==1.
    assert value['is_full_run_measurement'] is False and value['under_25_minutes'] is True
    full=estimate_full_inference(cold_start_seconds=10.,measured_inference_seconds=700.,measured_molecules=400)
    assert full['is_full_run_measurement'] is True and full['estimated_total_seconds']==710.


@pytest.mark.parametrize('change',[{'cold_start_seconds':float('nan')},{'measured_molecules':True},
    {'one_time_inference_seconds':14.},{'expected_molecules':2},{'measured_inference_seconds':-1.}])
def test_invalid_or_invented_timing_components_are_rejected(change):
    args=dict(cold_start_seconds=1.,measured_inference_seconds=13.,measured_molecules=3)
    with pytest.raises(ValueError):estimate_full_inference(**{**args,**change})


def test_real_gnn_mechanical_indices_match_original_stage3_cosine_and_tanimoto(assets,monkeypatch):
    """Independent original GNN scoring versus the new no-graph known-row path."""
    from src.models import jestr_mist_retriever as model
    from src.pipeline import stage3_gpu_scoring as old
    from src.pipeline.stage3_evaluation import Candidate
    root,embedded,hashes,_,_=assets
    texts=['CC','CO','CN','CCC']
    torch.set_num_threads(2)
    graph=model.molecular_graph_batch(texts,device='cpu')
    packed=np.packbits(graph['fingerprints'].numpy().astype(np.uint8),axis=1,bitorder='little')
    np.save(embedded/'mechanical_fingerprints.npy',packed)
    meta=json.loads((embedded/'fold_embeddings_manifest.json').read_text());p={}
    for fold in range(5):
        torch.manual_seed(510+fold)
        molecular=model.MolecularGraphEncoder(hidden=16,layers=1).eval()
        with torch.inference_mode():z=molecular(**graph).numpy()
        path=embedded/f'fold_{fold}.npy';np.save(path,z.astype('<f2'))
        meta['folds'][fold].update(details(path))
        p[fold]=SimpleNamespace(spectrum=Spectrum(fold).eval(),molecular=molecular,device='cpu',
            provenance={'checkpoint_sha256':hashes[fold],'excluded_training_folds':[fold]})
    meta['mechanical_fingerprints'].update(details(embedded/'mechanical_fingerprints.npy'))
    (embedded/'fold_embeddings_manifest.json').write_text(json.dumps(meta))
    candidates=[Candidate(texts[i],'ABCD'[i]*14,float(140+20*i),'fixture') for i in range(4)]
    groups=[{'index':0},{'index':1}]
    monkeypatch.setattr(old,'collate_retriever_groups',lambda rows,device='cpu':collate(rows,device))
    reference=[]
    for fold in range(5):
        reference.append(old.score_retriever_many(p[fold],groups,[candidates,candidates[::-1]],query_batch_size=2,candidate_batch_size=2))
    def forbidden(*a,**kw):pytest.fail('A catalogue integer row must never invoke molecular_graph_batch')
    monkeypatch.setattr(model,'molecular_graph_batch',forbidden)
    runtime=BatchedStage4Retriever(catalog(assets),p,device='cpu',collate=collate,pos_weight=1.,temperature=1.,candidate_batch_size=3)
    actual=runtime.score_many(groups,[[known(i) for i in range(4)],[known(i) for i in reversed(range(4))]])
    for query in range(2):
        expected=np.mean([row[query] for row in reference],axis=0)
        assert np.allclose(actual[query][:,0],expected[:,0],atol=3e-4)
        assert np.allclose(actual[query][:,3],expected[:,1],atol=2e-6)
    assert runtime.last_profile['catalogue_graph_preparations']==0


def test_identity_export_does_not_invent_a_producer_semantics_proof(assets):
    result=catalog(assets).identity_records([1,3])
    assert result['records'][0]=={'catalog_row_id':1,'smiles':'CO','official_key':'B'*14}
    assert result['identity_semantics_binding_independently_verified'] is False
    assert result['producer_identity_semantics_sha256'] is None
    assert result['mechanical_assets_sha256']['keys.npy']==sha(assets[0]/'keys.npy')


def test_true_hash_read_rejects_a_file_entity_changed_during_the_read(tmp_path,monkeypatch):
    import src.retrieval.stage4_catalog as module
    p=tmp_path/'source';p.write_bytes(b'fixed asset');original=module._entity;calls=[]
    def changed(path):
        result=original(path);calls.append(1)
        return result if len(calls)==1 else (*result[:-1],result[-1]+1)
    monkeypatch.setattr(module,'_entity',changed)
    verifier=OnceSHA256Verifier()
    with pytest.raises(ValueError,match='changed during'):verifier.verify(p,sha(p))
    assert verifier.hash_reads==0 and verifier.cache_hits==0


def test_single_completed_fold_cv_index_does_not_claim_all_folds_complete(assets):
    table=cv_assets(assets)
    path=assets[1]/'fold_embeddings_manifest.json';j=json.loads(path.read_text());j['folds']=[j['folds'][0]];path.write_text(json.dumps(j))
    table=Stage4Catalog(assets[0],assets[1],{0:assets[2][0]},usage='cv',query_fold=0)
    assert table.report()['folds']==[0] and len(table.vectors(0,[1]))==1
    with pytest.raises(ValueError,match='required fold'):catalog(assets)


def test_runtime_fingerprint_features_match_independent_ranker_oracle():
    from src.pipeline.stage4_features import fingerprint_channels
    rng=np.random.default_rng(731);logits=rng.normal(0,7,(3,4263)).astype(np.float32)
    targets=(rng.random((7,4263))<.02).astype(np.uint8)
    outputs=fingerprint_score_matrices(torch.from_numpy(logits),torch.from_numpy(targets),pos_weight=20.,temperature=.91)
    for q in range(3):
        reference=fingerprint_channels(logits[q],targets,pos_weight=20.,temperature=.91)
        for name in CHANNELS[1:]:assert np.allclose(outputs[name][q].numpy(),reference[name],rtol=1e-5,atol=2e-4)


def test_sparse_query_blocks_do_not_compute_unrequested_cross_query_pairs(assets):
    runtime=BatchedStage4Retriever(catalog(assets),predictors(assets[2]),device='cpu',candidate_batch_size=1,collate=collate)
    runtime.score_many([{'index':q} for q in range(3)],[[known(q)] for q in range(3)])
    assert runtime.last_profile['successful_matrix_query_candidate_pairs']==3
    assert runtime.last_profile['candidate_row_evaluations']==3


def test_formula_rows_require_key_order_not_just_a_same_length_parquet(assets):
    root=assets[0]
    pq.write_table(pa.table({'tautomer_inchikey14':[c*14 for c in 'BACD'],
        'molecular_formula':['C2H6','CH4O','CH5N','C3H8']}),root/'structures.parquet')
    manifest=json.loads((root/'manifest.json').read_text());manifest['files']['structures.parquet']=details(root/'structures.parquet');(root/'manifest.json').write_text(json.dumps(manifest))
    embedded=assets[1]/'fold_embeddings_manifest.json';m=json.loads(embedded.read_text());m['candidate_db_cv_manifest_sha256']=sha(root/'manifest.json');embedded.write_text(json.dumps(m))
    with pytest.raises(ValueError,match='row identities'):catalog(assets).formulas([0])


@pytest.mark.parametrize('origin,parent',[('external','B'*14),('virtual_np',None),('virtual_np','A'*14),('test_network','C'*14)])
def test_masked_external_truth_cannot_masquerade_as_a_new_unsupported_candidate(assets,origin,parent):
    table=catalog(assets,denied_catalog_keys=['A'*14,'C'*14]);runtime=BatchedStage4Retriever(table,predictors(assets[2]),device='cpu',collate=collate)
    candidate=IndexedCandidate('A'*14,None,'CNC',origin=origin,parent_key=parent)
    with pytest.raises(ValueError,match='different unmasked parent'):runtime.score_many([{'index':0}],[[candidate]])


def test_fold_reduction_order_is_stable_if_a_caller_reverses_mapping_order(assets):
    p=predictors(assets[2]);a=BatchedStage4Retriever(catalog(assets),p,device='cpu',collate=collate)
    b=BatchedStage4Retriever(catalog(assets),dict(reversed(list(p.items()))),device='cpu',collate=collate)
    groups=[{'index':0}];candidates=[[known(0),known(1)]]
    assert np.array_equal(a.score_many(groups,candidates)[0],b.score_many(groups,candidates)[0])
    assert list(b.predictors)==list(range(5))


def cached_observations(index):
    return [{'molecule_id': 'same-public-fixture-' + str(index), 'spectrum_id': str(index),
             'index': index, 'precursor_mz': 100. + index, 'ms2_mzs': [10., 20.],
             'ms2_normalized_intensities': [.25, .75], 'adduct': '[M+H]+',
             'collision_energy_ev': 20., 'instrument_type': 'fixture'}]


def cached_collate(groups, device):
    return {'index': torch.tensor([group[0]['index'] for group in groups], device=device)}


def test_persisted_pairs_match_dense_and_second_network_pass_scores_only_missing(assets, tmp_path):
    from src.inference.stage4_mechanical_cache import QueryCandidateScoreCache
    groups = [cached_observations(0), cached_observations(1)]
    initial = [[known(0), known(1), known(0)], [known(1)]]
    runtime = BatchedStage4Retriever(catalog(assets), predictors(assets[2]), device='cpu',
        collate=cached_collate, score_cache=QueryCandidateScoreCache(tmp_path / 'scores'), candidate_batch_size=2)
    reference = BatchedStage4Retriever(catalog(assets), predictors(assets[2]), device='cpu', collate=cached_collate)
    cold = runtime.score_many(groups, initial)
    dense = reference.score_many(groups, initial)
    assert all(np.allclose(a, b, rtol=1e-6, atol=2e-4) for a, b in zip(cold, dense))
    assert runtime.last_profile['actual_unique_scored_pairs'] == 3
    assert runtime.last_profile['dense_unused_pairs_computed'] == 0
    expanded = [[known(0), known(2)], [known(1)]]
    warm = runtime.score_many(groups, expanded)
    assert all(np.allclose(a, b, rtol=1e-6, atol=2e-4)
               for a, b in zip(warm, reference.score_many(groups, expanded)))
    assert runtime.last_profile['actual_unique_scored_pairs'] == 1
    assert runtime.last_profile['successful_matrix_query_candidate_pairs'] == 1
    assert runtime.last_profile['score_cache_hits'] == 2
    assert runtime.last_profile['query_forward_batches'] == 0
    assert runtime.last_profile['query_state_cache_hits'] == 1
    again = runtime.score_many(groups, expanded)
    assert all(np.array_equal(a, b) for a, b in zip(warm, again))
    assert runtime.last_profile['actual_unique_scored_pairs'] == 0
    assert runtime.last_profile['actual_model_inference_this_call'] is False
    assert runtime.last_profile['query_forward_batches'] == 0
    assert runtime.last_profile['candidate_row_evaluations'] == 0
    runtime.score_cache.close()


@pytest.mark.parametrize('field,value', [('ms2_mzs', [10., 21.]), ('adduct', '[M+Na]+'),
    ('collision_energy_ev', 40.), ('instrument_type', 'other')])
def test_same_query_id_with_changed_actual_observation_misses(assets, tmp_path, field, value):
    from src.inference.stage4_mechanical_cache import QueryCandidateScoreCache
    runtime = BatchedStage4Retriever(catalog(assets), predictors(assets[2]), device='cpu',
        collate=cached_collate, score_cache=QueryCandidateScoreCache(tmp_path / 'scores'))
    group = cached_observations(0)
    runtime.score_many([group], [[known(0)]])
    changed = copy.deepcopy(group); changed[0][field] = value
    runtime.score_many([changed], [[known(0)]])
    assert runtime.last_profile['score_cache_misses'] == 1
    assert runtime.last_profile['query_state_cache_misses'] == 1
    assert runtime.last_profile['query_forward_batches'] == 5
    runtime.score_cache.close()


def test_cached_catalog_and_dynamic_same_key_keep_distinct_scores_and_denials(assets, tmp_path, monkeypatch):
    from src.inference.stage4_mechanical_cache import MechanicalGraphCache, QueryCandidateScoreCache
    mechanical = MechanicalGraphCache(tmp_path / 'graphs')
    mechanical.prepare_many(['CNC'])
    table = catalog(assets)
    runtime = BatchedStage4Retriever(table, predictors(assets[2]), device='cpu', collate=cached_collate,
        mechanical_cache=mechanical, score_cache=QueryCandidateScoreCache(tmp_path / 'scores'))
    group = [cached_observations(0)]
    original = runtime.score_many(group, [[known(0)]])[0]
    old_vectors = table.vectors
    def prohibited(fold, rows, **kwargs):
        assert 0 not in rows, 'A masked catalogue route must not be used for a dynamic same-key product'
        return old_vectors(fold, rows, **kwargs)
    monkeypatch.setattr(table, 'vectors', prohibited)
    dynamic = IndexedCandidate('A' * 14, None, 'CNC', origin='virtual_np', parent_key='B' * 14)
    masked = runtime.score_many(group, [[dynamic]], denied_catalog_keys=['A' * 14])[0]
    assert original[0, 0] != masked[0, 0]
    assert runtime.last_profile['actual_unique_scored_pairs'] == 1
    assert runtime.last_profile['graph_records_from_persistent_cache'] == 1
    assert runtime.last_profile['external_chemistry_recomputed_in_gpu_parent'] == 0
    repeat = runtime.score_many(group, [[dynamic]], denied_catalog_keys=['A' * 14])[0]
    assert np.array_equal(masked, repeat)
    assert runtime.last_profile['actual_unique_scored_pairs'] == 0
    with pytest.raises(ValueError, match='Masked'):
        runtime.score_many(group, [[known(0)]], denied_catalog_keys=['A' * 14])
    runtime.score_cache.close(); mechanical.close()


def test_score_cache_model_scope_invalidation_does_not_rebuild_graphs(assets, tmp_path):
    from src.inference.stage4_mechanical_cache import MechanicalGraphCache, QueryCandidateScoreCache
    mechanical = MechanicalGraphCache(tmp_path / 'graphs'); mechanical.prepare_many(['CNC'])
    score_cache = QueryCandidateScoreCache(tmp_path / 'scores')
    candidates = [[IndexedCandidate('Z' * 14, None, 'CNC', origin='external')]]
    full = BatchedStage4Retriever(catalog(assets), predictors(assets[2]), device='cpu', collate=cached_collate,
        mechanical_cache=mechanical, score_cache=score_cache)
    full.score_many([cached_observations(0)], candidates)
    namespace = score_cache.namespace
    one = BatchedStage4Retriever(cv_assets(assets), predictors({0: assets[2][0]}), device='cpu', collate=cached_collate,
        mechanical_cache=mechanical, score_cache=score_cache)
    one.score_many([cached_observations(0)], candidates)
    assert score_cache.namespace != namespace
    assert one.last_profile['actual_unique_scored_pairs'] == 1
    assert mechanical.report()['prepared'] == 1
    assert mechanical.report()['loaded'] == 2
    score_cache.close(); mechanical.close()


def test_paired_oom_halves_without_dropping_or_duplicating_requested_pairs(assets, tmp_path, monkeypatch):
    from src.inference.stage4_mechanical_cache import QueryCandidateScoreCache
    runtime = BatchedStage4Retriever(catalog(assets), predictors(assets[2]), device='cpu', collate=cached_collate,
        score_cache=QueryCandidateScoreCache(tmp_path / 'scores'), candidate_batch_size=4)
    original = runtime._paired_score_block
    def limited(block, *args):
        if len(block) > 1:
            raise torch.cuda.OutOfMemoryError('isolated CPU control-flow fixture')
        return original(block, *args)
    monkeypatch.setattr(runtime, '_paired_score_block', limited)
    out = runtime.score_many([cached_observations(0), cached_observations(1)],
                             [[known(0), known(1)], [known(1), known(2)]])
    assert [value.shape for value in out] == [(2, 5), (2, 5)]
    assert all(np.isfinite(value).all() for value in out)
    assert runtime.last_profile['actual_unique_scored_pairs'] == 4
    assert runtime.last_profile['successful_matrix_query_candidate_pairs'] == 4
    assert runtime.last_profile['candidate_oom_retries'] > 0
    runtime.score_cache.close()


def test_paired_random_dense_fp_scores_match_independent_ranker_oracle(assets, tmp_path):
    from src.inference.stage4_mechanical_cache import QueryCandidateScoreCache
    from src.pipeline.stage4_features import fingerprint_channels
    rng = np.random.default_rng(9719)
    bits = (rng.random((4, 4263)) < .17).astype(np.uint8)
    packed = np.packbits(bits, axis=1, bitorder='little')
    path = assets[1] / 'mechanical_fingerprints.npy'; np.save(path, packed)
    manifest_path = assets[1] / 'fold_embeddings_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['mechanical_fingerprints'].update(details(path)); manifest_path.write_text(json.dumps(manifest))
    models = predictors(assets[2])
    for model in models.values():
        model.spectrum.fp.copy_(torch.from_numpy(rng.normal(0, 7, (3, 4263)).astype(np.float32)))
    runtime = BatchedStage4Retriever(catalog(assets), models, device='cpu', collate=cached_collate,
        score_cache=QueryCandidateScoreCache(tmp_path / 'scores'), temperature=.91, candidate_batch_size=3)
    dense = BatchedStage4Retriever(catalog(assets), models, device='cpu', collate=cached_collate, temperature=.91)
    groups = [cached_observations(0), cached_observations(1)]
    pools = [[known(0), known(1), known(3)], [known(2), known(0)]]
    result = runtime.score_many(groups, pools)
    reference = dense.score_many(groups, pools)
    for query, rows in enumerate(pools):
        target = bits[[row.catalog_row_id for row in rows]]
        individual = [fingerprint_channels(model.spectrum.fp[query].numpy(), target, pos_weight=20., temperature=.91)
                      for model in models.values()]
        for index, name in enumerate(CHANNELS[1:], start=1):
            expected = np.mean([entry[name] for entry in individual], axis=0)
            assert np.allclose(result[query][:, index], expected, rtol=1e-5, atol=2e-4)
        assert np.allclose(result[query], reference[query], rtol=1e-5, atol=2e-4)
    assert runtime.last_profile['successful_matrix_query_candidate_pairs'] == 5
    runtime.score_cache.close()


def test_actual_stage3_index_manifest_shape_layout_is_accepted_without_relabelling_scope(assets):
    """Actual returned Stage3 ZIP has shape/dtype fields, no dimension field."""
    path=assets[1]/'fold_embeddings_manifest.json';meta=json.loads(path.read_text())
    meta.pop('dimension');meta.update(shape=[4,256],dtype='float16')
    path.write_text(json.dumps(meta))
    table=catalog(assets)
    assert table.report()['usage']=='test_deployment_only'
    assert table.embedding_manifest['cv_use_allowed'] is False
    with pytest.raises(ValueError,match='prohibited in CV'):
        Stage4Catalog(assets[0],assets[1],{0:assets[2][0]},usage='cv',query_fold=0)


@pytest.mark.parametrize('dimension,shape',[(512,[4,256]),(256,[4,128]),(None,[5,256]),(None,None),(256.,[4,256])])
def test_shape_compatibility_never_accepts_conflicting_or_missing_layout(assets,dimension,shape):
    path=assets[1]/'fold_embeddings_manifest.json';meta=json.loads(path.read_text())
    meta['dimension']=dimension;meta['shape']=shape;path.write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='dimension/shape'):catalog(assets)


def test_identity_mass_check_uses_correction_but_remains_strict(assets):
    table=catalog(assets)
    table.mass_overlay=SimpleNamespace(values=lambda ids,original:np.asarray([
        150. if int(row)==0 else float(mass) for row,mass in zip(ids,original)]),
        np_likeness=lambda ids,original:original,
        fingerprints=lambda ids,original:original,
        fold_vectors=lambda fold,ids,original:original)
    runtime=BatchedStage4Retriever(table,predictors(assets[2]),device='cpu',collate=collate)
    groups=[{'index':0}]
    fixed=IndexedCandidate(key='A'*14,catalog_row_id=0,exact_mass=150.)
    scores=runtime.score_many(groups,[[fixed]])
    assert scores[0].shape==(1,5)
    assert table.arrays['masses'][0]==140.  # The frozen source array was not mutated.
    wrong=IndexedCandidate(key='A'*14,catalog_row_id=0,exact_mass=150.1)
    with pytest.raises(ValueError,match='row ID/mass binding'):
        runtime.score_many(groups,[[wrong]])
