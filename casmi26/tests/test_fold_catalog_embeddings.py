"""Five independent tiny model spaces; fixtures are never evidence of training/CV."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.models.jestr_mist_retriever import MolecularGraphEncoder, molecular_graph_batch
from src.retrieval.candidate_db import SourceSpec, build_candidate_db, CandidateDB, sha256_file
from src.retrieval import catalog_embeddings as embedding


@pytest.fixture
def catalogue(tmp_path):
    path = tmp_path / 'authored.smi'
    path.write_text('\n'.join(['CC(=O)Oc1ccccc1C(=O)O',
        'Cn1c(=O)c2c(ncn2C)n(C)c1=O', 'OCC1OC(O)C(O)C(O)C1O']) + '\n')
    source = SourceSpec(name='coconut', path=str(path), sha256=sha256_file(path),
        provenance_url='https://example.org/authored-unit-fixture', license_id='CC0-1.0',
        license_url='https://creativecommons.org/publicdomain/zero/1.0/', license_reviewed=True,
        training_allowed=True, redistribution_allowed=True, review_date='2026-12-04')
    database = tmp_path / 'catalogue'
    build_candidate_db([source], database)
    cv = tmp_path / 'cv.json'
    cv.write_text(json.dumps({'candidate_db_manifest_sha256': sha256_file(database / 'manifest.json')}))
    specification = tmp_path / 'fold_models.json'
    specification.write_text(json.dumps({'folds': [{'fold': i, 'checkpoint': 'authored.pt',
                                                   'training_audit': 'fixture.json'} for i in range(5)]}))
    return database, cv, specification


def fake_models():
    models, proofs = {}, []
    torch.set_num_threads(2)
    for fold in range(5):
        torch.manual_seed(200 + fold)
        models[fold] = MolecularGraphEncoder(hidden=16, layers=1).eval()
        checkpoint = hashlib.sha256(f'authored-model-{fold}'.encode()).hexdigest()
        audit = hashlib.sha256(f'authored-audit-{fold}'.encode()).hexdigest()
        proofs.append({'fold': fold, 'checkpoint_sha256': checkpoint, 'training_audit_sha256': audit,
                       'training_provenance': {'checkpoint_sha256': checkpoint,
                                               'excluded_training_folds': [fold]}})
    return models, proofs


def options(catalogue, tmp_path):
    directory, cv, specification = catalogue
    return dict(candidate_db=directory, fold_models=specification, cv_root=tmp_path / 'cv_root',
                raw_train=tmp_path / 'raw', metadata=tmp_path / 'metadata', cv_selection_report=cv,
                observed_cache_manifest=tmp_path / 'observed', cv_manifest=tmp_path / 'preserved_cv.json',
                output=tmp_path / 'ensemble', workers=1, batch_size=2, shard_rows=2, device='cpu',
                precision='fp32', max_nodes=1, max_edges=1, progress_rows=1)


def test_five_distinct_indices_reuse_exact_graphs_and_leave_cv_catalogue_unchanged(catalogue, tmp_path, monkeypatch):
    models, proofs = fake_models()
    monkeypatch.setattr(embedding, '_load_fold_models', lambda *args, **kwargs: (models, proofs))
    configuration = options(catalogue, tmp_path)
    original = (configuration['candidate_db'] / 'manifest.json').read_bytes()
    report = embedding.embed_fold_ensemble_catalogue(**configuration)
    assert report['purpose'] == 'test_deployment_only' and report['cv_use_allowed'] is False
    assert report['latent_vectors_averaged'] is False and report['all_clean_training_performed'] is False
    assert report['rows'] == 3 and [item['fold'] for item in report['folds']] == list(range(5))
    assert report['max_actual_batch']['rows'] == 1
    assert (configuration['candidate_db'] / 'manifest.json').read_bytes() == original
    db = CandidateDB(configuration['candidate_db'])
    graph = molecular_graph_batch([db.smiles(i) for i in range(3)])
    outputs = []
    for fold in range(5):
        actual = np.load(configuration['output'] / report['folds'][fold]['path'])
        with torch.inference_mode():
            expected = models[fold](**graph).numpy()
        assert actual.shape == (3, 256) and actual.dtype == np.float16
        assert np.allclose(actual, expected, atol=3e-4)
        outputs.append(actual)
    assert not np.allclose(outputs[0], outputs[1])
    packed = np.load(configuration['output'] / report['mechanical_fingerprints']['path'])
    assert np.array_equal(np.unpackbits(packed, axis=1, bitorder='little')[:, :4263], graph['fingerprints'].numpy())
    resumed = embedding.embed_fold_ensemble_catalogue(**configuration, resume=True)
    assert resumed['folds'][0]['sha256'] == report['folds'][0]['sha256']
    # A corrupted completed shard cannot be silently skipped by a row counter.
    shard = next((configuration['output'] / 'shards').glob('*/fold_0.npy'))
    shard.write_bytes(shard.read_bytes()[:-1] + b'X')
    with pytest.raises(ValueError, match='hash mismatch'):
        embedding.embed_fold_ensemble_catalogue(**configuration, resume=True)


def test_provider_requires_exact_smiles_key_mass_and_matching_fold_checkpoint(catalogue, tmp_path, monkeypatch):
    models, proofs = fake_models()
    monkeypatch.setattr(embedding, '_load_fold_models', lambda *args, **kwargs: (models, proofs))
    configuration = options(catalogue, tmp_path)
    embedding.embed_fold_ensemble_catalogue(**configuration)
    db = CandidateDB(configuration['candidate_db'])
    provider = embedding.FoldCatalogueEmbeddingProvider(db, configuration['output'], 0, proofs[0]['checkpoint_sha256'])
    candidate = SimpleNamespace(smiles=db.smiles(0), key=db.keys[0].decode(), exact_mass=float(db.masses[0]))
    wrong_key = SimpleNamespace(**{**vars(candidate), 'key': 'X' * 14})
    wrong_string = SimpleNamespace(**{**vars(candidate), 'smiles': candidate.smiles + ' alias'})
    wrong_mass = SimpleNamespace(**{**vars(candidate), 'exact_mass': candidate.exact_mass + .001})
    lookup = provider.lookup_many([candidate, wrong_key, wrong_string, wrong_mass])
    assert lookup['found'].tolist() == [True, False, False, False]
    assert lookup['embeddings'].shape == (4, 256) and lookup['fingerprints'].shape == (4, 4263)
    assert provider.checkpoint_sha256 == proofs[0]['checkpoint_sha256']
    with pytest.raises(ValueError, match='prohibited in CV'):
        embedding.FoldCatalogueEmbeddingProvider(db, configuration['output'], 0, proofs[0]['checkpoint_sha256'], usage='cv')
    with pytest.raises(ValueError, match='checkpoint provenance'):
        embedding.FoldCatalogueEmbeddingProvider(db, configuration['output'], 0, proofs[1]['checkpoint_sha256'])


def test_graph_byte_cache_hit_avoids_recomputing_immutable_features(catalogue, tmp_path, monkeypatch):
    from src.data.stage3_graph_cache import GraphByteCache, source_bindings
    from src.models import jestr_mist_retriever as model_module
    db = CandidateDB(catalogue[0])
    text = db.smiles(0)
    schema = model_module.GRAPH_FEATURE_SCHEMA_VERSION
    value = model_module._immutable_molecular_features.__wrapped__(text, False, True, schema)
    folder = tmp_path / 'graph_cache'
    with GraphByteCache(folder) as cache:
        cache.put(text, False, True, schema, value)
    cache = GraphByteCache(folder, read_only=True)
    monkeypatch.setattr(embedding, '_WORKER_GRAPH_CACHE', cache)
    monkeypatch.setattr(embedding, '_WORKER_BINDING', 'test-binding')
    def forbidden(*args):
        raise AssertionError('A cache hit must not rerun chemistry')
    monkeypatch.setattr(model_module._immutable_molecular_features, '__wrapped__', forbidden)
    try:
        rows = [(0, bytes(db.keys[0]), text)]
        result = embedding._graph_worker(rows)
        assert embedding.verify_worker_result(result, rows, 'test-binding') == [value]
        assert cache.hits == 1
    finally:
        cache.close()


def test_invalid_gpu_precision_and_resource_configuration_fail_before_work(tmp_path):
    minimal = dict(candidate_db=tmp_path / 'db', fold_models=tmp_path / 'models', cv_root=tmp_path / 'cv',
        raw_train=tmp_path / 'raw', metadata=tmp_path / 'meta', cv_selection_report=tmp_path / 'report',
        observed_cache_manifest=tmp_path / 'observed', cv_manifest=tmp_path / 'preserved', output=tmp_path / 'out')
    with pytest.raises(ValueError, match='CPU fixture'):
        embedding.embed_fold_ensemble_catalogue(**minimal, device='cpu', precision='bf16')
    with pytest.raises(ValueError, match='resource'):
        embedding.embed_fold_ensemble_catalogue(**minimal, workers=0)
