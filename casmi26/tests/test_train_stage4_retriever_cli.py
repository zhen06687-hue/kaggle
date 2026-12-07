"""Lightweight CLI dispatch tests; all heavy data/GPU operations are mocked."""
from importlib import util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


PROJECT = Path(__file__).resolve().parents[1]
spec = util.spec_from_file_location('stage4_retriever_cli_under_test', PROJECT/'scripts/train_stage4_retriever.py')
C = util.module_from_spec(spec)
spec.loader.exec_module(C)


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    output = tmp_path/'output';output.mkdir()
    cache = tmp_path/'cache';cache.mkdir()
    raw = tmp_path/'train.parquet';raw.touch()
    old = tmp_path/'old-fold-model.pt';old.touch()
    metadata = tmp_path/'metadata.parquet';metadata.touch()
    cv = tmp_path/'cv';cv.mkdir()
    identity = tmp_path/'identity';identity.mkdir()
    graph = tmp_path/'graph';graph.mkdir()
    captured = []
    monkeypatch.setattr(C, 'sha256_file', lambda path: 'a'*64)
    monkeypatch.setattr(C, 'ObservedSpectrumStore', lambda *a,**k: SimpleNamespace(manifest={'raw_sha256':'a'*64}))
    monkeypatch.setattr(C, 'audit_training_exclusions', lambda *a,**k: ([SimpleNamespace(key='allowed')],
        {'train_indices_sha256':'a'*64,'metadata_sha256':'a'*64}))
    monkeypatch.setattr(C, 'load_fold_fingerprint_diagnostics', lambda *a,**k: [])
    def train(*args, **kwargs):
        captured.append(kwargs)
        assert not (kwargs['init_checkpoint'] is not None and kwargs['resume_path'] is not None)
        return {'formal_training_completed':False,'status':'SYNTHETIC_DISPATCH_TEST'}
    monkeypatch.setattr(C, 'train_stage4_retriever_fold', train)
    argv = ['--raw-train',str(raw),'--metadata',str(metadata),'--cv-root',str(cv),
        '--cache',str(cache),'--identity-cache',str(identity),'--graph-cache',str(graph),
        '--output',str(output),'--fold','1','--init-checkpoint',str(old),'--auto-resume']
    return argv,output,old,captured


def test_first_launch_initializes_from_its_own_fold_model(fixture):
    argv,output,old,captured = fixture
    C.main(argv)
    assert captured[0]['init_checkpoint']==old and captured[0]['resume_path'] is None


def test_existing_state_resumes_optimizer_without_reinitializing_weights(fixture):
    argv,output,old,captured = fixture
    state=output/'training_state.pt';state.write_text('synthetic-state-presence')
    C.main(argv)
    assert captured[0]['init_checkpoint'] is None and captured[0]['resume_path']==state


def test_state_is_not_implicitly_resumed_without_explicit_flag(fixture):
    argv,output,old,captured = fixture
    (output/'training_state.pt').write_text('synthetic-state-presence')
    C.main([a for a in argv if a!='--auto-resume'])
    assert captured[0]['init_checkpoint']==old and captured[0]['resume_path'] is None
