"""Exact graph/row contracts and tiny packaging fixtures, never real CV claims."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.data.stage3_graph_cache import source_bindings
from src.models.jestr_mist_retriever import (
    GRAPH_FEATURE_SCHEMA_VERSION, MolecularGraphEncoder, _immutable_molecular_features, molecular_graph_batch,
)
from src.retrieval import catalog_embeddings as embedding
from src.retrieval.candidate_db import CandidateDB, SourceSpec, build_candidate_db, sha256_file

SMILES = ['C[C@H](O)C(=O)O', 'CC(=O)CC', 'C=C(O)CC', '[Na+].[Cl-]', '[He]']


def test_parallel_bytes_assembler_is_bit_exact_to_frozen_graph_and_model():
    torch.set_num_threads(2)
    expected = molecular_graph_batch(SMILES)
    binding = source_bindings()
    rows = [(index, (str(index) * 14).encode(), text) for index, text in enumerate(SMILES)]
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn'),
            initializer=embedding._worker_init, initargs=(binding,)) as executor:
        result = executor.submit(embedding._graph_worker, rows).result(timeout=60)
    features = embedding.verify_worker_result(result, rows, embedding._digest(binding))
    actual = embedding.assemble_graph_bytes(features)
    assert actual.keys() == expected.keys()
    for key in expected:
        assert torch.equal(actual[key], expected[key]), key
    torch.manual_seed(32)
    model = MolecularGraphEncoder(hidden=32, layers=2).eval()
    with torch.inference_mode():
        assert torch.equal(model(**actual), model(**expected))


def test_worker_results_cannot_swap_rows_keys_or_exact_input_strings():
    text = SMILES[0]
    rows = [(7, b'A' * 14, text)]
    features = _immutable_molecular_features.__wrapped__(text, False, True, GRAPH_FEATURE_SCHEMA_VERSION)
    valid = ('binding', [(7, b'A' * 14, hashlib.sha256(text.encode()).hexdigest(), features)])
    assert embedding.verify_worker_result(valid, rows, 'binding') == [features]
    for row in [(8, b'A' * 14, valid[1][0][2], features),
                (7, b'B' * 14, valid[1][0][2], features),
                (7, b'A' * 14, '0' * 64, features)]:
        with pytest.raises(ValueError, match='row/key/input'):
            embedding.verify_worker_result(('binding', [row]), rows, 'binding')
    with pytest.raises(ValueError, match='source/count'):
        embedding.verify_worker_result(valid, rows, 'different-helper')


class TinyDatabase:
    keys = np.asarray([b'A' * 14, b'B' * 14, b'C' * 14, b'D' * 14, b'E' * 14], dtype='S14')
    def __len__(self):
        return len(self.keys)
    def smiles(self, index):
        return SMILES[index]


class ImmediateExecutor:
    def __init__(self):
        self.active = self.peak = 0
    def submit(self, function, rows):
        self.active += 1
        self.peak = max(self.peak, self.active)
        executor = self
        class Future:
            def result(self):
                executor.active -= 1
                return function(rows)
        return Future()


def test_feature_submission_stays_bounded_and_consumption_stays_ordered(monkeypatch):
    monkeypatch.setattr(embedding, '_WORKER_BINDING', 'binding')
    executor = ImmediateExecutor()
    batches = list(embedding._feature_batches(TinyDatabase(), 0, 5, 1, executor, 2, 'binding'))
    assert [rows[0][0] for rows, _ in batches] == list(range(5))
    assert executor.peak == 2 and executor.active == 0


def _committed_shard(path, database, start, stop, binding):
    name = embedding._shard_name(start, stop)
    data = path / (name + '.npy')
    values = np.zeros((stop - start, 256), dtype='<f2')
    values[:, 0] = 1
    np.save(data, values, allow_pickle=False)
    embedding._atomic_json(path / (name + '.json'), {
        **embedding._shard_proof(database, start, stop, binding), 'sha256': sha256_file(data)})
    return data


def test_resume_accepts_only_complete_bound_contiguous_shards(tmp_path):
    db = TinyDatabase()
    first = _committed_shard(tmp_path, db, 0, 2, 'binding')
    # A renamed data file without the atomic proof is not committed and cannot
    # cause any row to be skipped. Its partial pending neighbor is discarded.
    orphan = tmp_path / (embedding._shard_name(2, 4) + '.npy')
    orphan.write_bytes(b'not a committed array')
    pending = tmp_path / ('.' + embedding._shard_name(2, 4) + '.pending.npy')
    pending.write_bytes(b'partial')
    partial_proof = tmp_path / ('.' + embedding._shard_name(2, 4) + '.json12345678.pending')
    partial_proof.write_bytes(b'partial atomic proof')
    assert embedding.validated_shards(tmp_path, db, 'binding', 2, resume=True) == [(0, 2, first)]
    assert not orphan.exists() and not pending.exists() and not partial_proof.exists()
    with pytest.raises(ValueError, match='hash/source/row'):
        embedding.validated_shards(tmp_path, db, 'other-checkpoint', 2, resume=True)
    first.write_bytes(first.read_bytes()[:-1] + b'X')
    with pytest.raises(ValueError, match='hash/source/row'):
        embedding.validated_shards(tmp_path, db, 'binding', 2, resume=True)


def test_resume_symlinks_never_modify_an_external_target(tmp_path):
    output = tmp_path / 'job'
    output.mkdir()
    external = tmp_path / 'external-canary'
    external.write_bytes(b'keep this unrelated content')
    (output / '.embeddings.pending.npy').symlink_to(external)
    with pytest.raises(ValueError, match='symlink'):
        embedding._assemble_shards([], output, 1, 'binding')
    assert external.read_bytes() == b'keep this unrelated content'
    shards = tmp_path / 'shards'
    shards.mkdir()
    (shards / 'anything.npy').symlink_to(external)
    with pytest.raises(ValueError, match='symlink'):
        embedding.validated_shards(shards, TinyDatabase(), 'binding', 2, resume=True)


@pytest.fixture
def catalogue(tmp_path):
    source = tmp_path / 'authored.smi'
    source.write_text('\n'.join(['CC(=O)Oc1ccccc1C(=O)O',
        'Cn1c(=O)c2c(ncn2C)n(C)c1=O', 'OCC1OC(O)C(O)C(O)C1O']) + '\n')
    spec = SourceSpec(name='coconut', path=str(source), sha256=sha256_file(source),
        provenance_url='https://example.org/authored-unit-fixture', license_id='CC0-1.0',
        license_url='https://creativecommons.org/publicdomain/zero/1.0/', license_reviewed=True,
        training_allowed=True, redistribution_allowed=True, review_date='2026-12-04')
    directory = tmp_path / 'candidate_db'
    build_candidate_db([spec], directory)
    cv = tmp_path / 'cv.json'
    cv.write_text(json.dumps({'candidate_db_manifest_sha256': sha256_file(directory / 'manifest.json')}))
    return directory, cv


def test_preserved_catalogue_manifest_is_exact_and_bound_to_real_cv(catalogue, tmp_path):
    database, cv = catalogue
    preserved = tmp_path / 'candidate_db_cv_manifest.json'
    before = (database / 'manifest.json').read_bytes()
    digest, attached = embedding.preserve_cv_manifest(database, preserved, cv)
    assert preserved.read_bytes() == before and digest == sha256_file(preserved) and not attached
    with pytest.raises(ValueError, match='separate regular file'):
        embedding.preserve_cv_manifest(database, database / 'manifest.json', cv)
    value = json.loads(cv.read_text())
    value['candidate_db_manifest_sha256'] = '0' * 64
    cv.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='completed evaluation'):
        embedding.preserve_cv_manifest(database, preserved, cv)


@pytest.mark.parametrize('overlap', ['database', 'work'])
def test_preserved_cv_manifest_cannot_overlap_mutable_job_outputs(tmp_path, overlap):
    directory, output = tmp_path / 'db', tmp_path / 'job'
    preserved = (directory / 'manifest.json') if overlap == 'database' else (output / 'binding.json')
    with pytest.raises(ValueError, match='outside the candidate DB and embedding work'):
        embedding.embed_production_catalogue(candidate_db=directory, checkpoint=tmp_path / 'weights',
            training_audit=tmp_path / 'audit', raw_train=tmp_path / 'raw', metadata=tmp_path / 'meta',
            train_indices=tmp_path / 'ids', cv_selection_report=tmp_path / 'cv',
            observed_cache_manifest=tmp_path / 'cache', cv_manifest=preserved, output=output, device='cpu')


def test_small_stream_attaches_actual_row_aligned_vectors_and_recovers_publication(catalogue, tmp_path, monkeypatch):
    """Mock provenance gates only: this is never evidence of production CV/training."""
    from src.pipeline import stage3_evaluation
    from src.retrieval import candidate_db as catalog_module
    directory, cv = catalogue
    audit = tmp_path / 'audit.json'
    audit.write_text('unit fixture; no actual training audit')
    checkpoint, observed = tmp_path / 'not-real-weights.pt', tmp_path / 'observed'
    checkpoint.write_bytes(b'unit fixture model bytes; no trained checkpoint')
    observed.write_text('unit fixture observed cache manifest')
    proof = {'purpose': 'production_all_clean', 'training_scope': 'all_clean_release',
             'checkpoint_sha256': sha256_file(checkpoint), 'training_audit_sha256': sha256_file(audit),
             'cv_selection_report_sha256': sha256_file(cv), 'observed_cache_manifest_sha256': sha256_file(observed)}
    calls = []
    monkeypatch.setattr(stage3_evaluation, 'validate_release_checkpoint_provenance',
                        lambda *args, **kwargs: proof)
    model = MolecularGraphEncoder(hidden=32, layers=2).eval()
    def load(*args, **kwargs):
        assert kwargs['allow_production'] is True
        return SimpleNamespace(molecular=model)
    monkeypatch.setattr(stage3_evaluation.RetrieverPredictor, 'from_checkpoint', load)
    attach = catalog_module.attach_embeddings
    def attach_spy(*args, **kwargs):
        calls.append(kwargs)
        return attach(*args, **kwargs)
    monkeypatch.setattr(catalog_module, 'attach_embeddings', attach_spy)
    options = dict(candidate_db=directory, checkpoint=checkpoint, training_audit=audit,
        raw_train=tmp_path / 'raw', metadata=tmp_path / 'metadata', train_indices=tmp_path / 'ids',
        cv_selection_report=cv, observed_cache_manifest=observed,
        cv_manifest=tmp_path / 'preserved.json', output=tmp_path / 'job', workers=2,
        batch_size=2, shard_rows=2, device='cpu', progress_rows=1)
    report = embedding.embed_production_catalogue(**options)
    database = CandidateDB(directory)
    assert report['rows'] == 3 and report['row_order_verified']
    assert database.embeddings.shape == (3, 256) and database.embeddings.dtype == np.float16
    assert calls == [{'row_keys_path': directory / 'keys.npy', 'checkpoint_sha256': sha256_file(checkpoint),
                      'training_manifest_sha256': sha256_file(audit)}]
    with torch.inference_mode():
        expected = model(**molecular_graph_batch([database.smiles(index) for index in range(3)])).numpy()
    assert np.allclose(database.embeddings, expected, atol=3e-4)
    # Recovery after attach but before the final report never reattaches or
    # trusts a next_row counter; every complete source-bound shard is checked.
    (options['output'] / 'embedding_report.json').unlink()
    resumed = embedding.embed_production_catalogue(**options, resume=True)
    assert resumed['resumed_rows'] == 3 and len(calls) == 1
    proof['checkpoint_sha256'] = 'b' * 64
    with pytest.raises(ValueError, match='resume checkpoint/catalogue/source/config'):
        embedding.embed_production_catalogue(**options, resume=True)


def test_formal_checkpoint_gate_cannot_be_bypassed_by_release_audit(tmp_path, monkeypatch):
    from src.pipeline import stage3_evaluation
    checkpoint = tmp_path / 'smoke.pt'
    torch.save({'config': {'smoke_seconds': 120}, 'completed_phases': [],
                'training_provenance': {'purpose': 'production_all_clean'}}, checkpoint)
    monkeypatch.setattr(stage3_evaluation, 'validate_release_checkpoint_provenance', lambda *a, **k: {
        'training_scope': 'all_clean_release', 'checkpoint_sha256': sha256_file(checkpoint)})
    with pytest.raises(ValueError, match='smoke or incomplete'):
        embedding.embed_production_catalogue(candidate_db=tmp_path / 'db', checkpoint=checkpoint,
            training_audit=tmp_path / 'audit', raw_train=tmp_path / 'raw', metadata=tmp_path / 'meta',
            train_indices=tmp_path / 'indices', cv_selection_report=tmp_path / 'cv',
            observed_cache_manifest=tmp_path / 'cache', cv_manifest=tmp_path / 'preserved',
            output=tmp_path / 'job', device='cpu')
