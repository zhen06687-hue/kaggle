"""Synthetic accepted-event and rename continuation checks; no API/network."""
import copy
import importlib.util
import json
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.inference import stage4_public3_accepted_v2 as A
from src.inference import stage4_public3_control as BASE


def isolated_original():
    path = Path(BASE.__file__)
    name = '_FAKE_TEST_ISOLATED_EA5_' + uuid.uuid4().hex
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module; spec.loader.exec_module(module)
    return module


def accepted_fixture(tmp_path, monkeypatch):
    C = isolated_original()
    notebook = {'cells': [{'cell_type': 'code', 'source': 'FAKE_UNIT_ONLY = True'}]}
    code = C.S.code_sha(notebook); monkeypatch.setattr(A, 'CODE_SHA', code)
    state = {'format': C.FORMAT, 'binding_sha256': 'b' * 64, 'push': {'status': 'PUSH_STARTED',
        'kernel_id': A.KERNEL_ID, 'dataset_version': 1, 'expected_base_version': 1, 'expected_version': 2}}
    original = SimpleNamespace(binding_sha='b' * 64, binding={'code_sha256': code}, timeout=7200)
    original._load = lambda: copy.deepcopy(state)
    request = {'code_sha256': code, 'kernel_execution_type_numeric': 1, 'native_call_retried': False,
        'request': {'slug': A.OLD_REF, 'kernelExecutionType': 'SAVE_AND_RUN_ALL', 'kernelType': 'notebook',
            'language': 'python', 'isPrivate': True, 'enableGpu': True, 'enableTpu': False, 'enableInternet': False,
            'datasetDataSources': [C.S.DATASET + '/1'], 'competitionDataSources': [C.S.COMPETITION],
            'kernelDataSources': [], 'modelDataSources': [], 'sessionTimeoutSeconds': 7200, 'text': json.dumps(notebook)}}
    response = {'kernelId': A.KERNEL_ID, 'versionNumber': 2, 'ref': A.ACTUAL_RAW_REF, 'url': A.ACTUAL_URL,
        'error': None, **{key: [] for key in ('invalidDatasetSources','invalidCompetitionSources',
            'invalidKernelSources','invalidModelSources','invalidTags')}}
    metadata = {'metadata': {'ref': A.ACTUAL_REF, 'id': A.KERNEL_ID, 'currentVersionNumber': 2,
        'kernelType': 'notebook', 'language': 'python', 'isPrivate': True, 'enableGpu': True, 'enableInternet': False,
        'datasetDataSources': [C.S.DATASET], 'competitionDataSources': [C.S.COMPETITION],
        'kernelDataSources': [], 'modelDataSources': []}, 'blob': {'source': json.dumps(notebook)}}
    values = {'journal': state, 'request': request, 'response': response, 'metadata': metadata}
    paths = {name: tmp_path / (name + '.json') for name in values}
    for name, value in values.items(): C.P.write_json(paths[name], value)
    def validate():
        return A.validate_accepted_event(C, original, journal_path=paths['journal'], request_path=paths['request'],
            response_path=paths['response'], metadata_path=paths['metadata'], pins={name: A.digest(path) for name, path in paths.items()})
    return C, original, values, paths, validate


def test_actual_shape_acceptance_preserves_raw_and_isolates_only_this_controller(tmp_path, monkeypatch):
    C, original, values, paths, validate = accepted_fixture(tmp_path, monkeypatch)
    evidence = validate(); before = {name: path.read_bytes() for name, path in paths.items()}
    Controller, Backend = A.continuation_classes(C, evidence)
    assert C.S.KERNEL == A.ACTUAL_REF and BASE.S.KERNEL == A.OLD_REF
    assert C.S.canonical_kernel(A.ACTUAL_RAW_REF, A.ACTUAL_URL) == A.ACTUAL_REF
    assert C.S.canonical_kernel(A.ACTUAL_REF) == A.ACTUAL_REF
    assert evidence['get_claims_version_pin'] is False
    for value, url in [(A.ACTUAL_RAW_REF, A.ACTUAL_URL + '?x=1'), ('/other/slug', None),
        (A.ACTUAL_RAW_REF, 'http://www.kaggle.com/' + A.ACTUAL_REF),
        (A.ACTUAL_RAW_REF, 'https://evil.invalid/' + A.ACTUAL_REF)]:
        with pytest.raises((RuntimeError, C.S.SubmitError)): C.S.canonical_kernel(value, url)
    with pytest.raises(RuntimeError): object.__new__(Controller).push()
    with pytest.raises(RuntimeError): object.__new__(Backend).push()
    assert all(path.read_bytes() == before[name] for name, path in paths.items())


@pytest.mark.parametrize('area,key,value', [
    ('response','kernelId',True), ('response','versionNumber',True), ('response','versionNumber',3),
    ('response','ref','/other/slug'), ('response','url',A.ACTUAL_URL + '?extra=1'),
    ('response','error','failure'), ('response','invalidDatasetSources',['bad']),
    ('request','native_call_retried',True), ('metadata','enableGpu',False),
    ('metadata','enableInternet',True), ('metadata','kernelType','script'),
    ('metadata','ref',A.OLD_REF), ('metadata','datasetDataSources',[]),
    ('journal','verification',{'status':'VERIFIED'}), ('journal','submission',{'status':'SUBMITTED'})])
def test_narrow_acceptance_rejects_other_event_or_false_metadata(tmp_path, monkeypatch, area, key, value):
    C, original, values, paths, validate = accepted_fixture(tmp_path, monkeypatch)
    target = values[area]['metadata'] if area == 'metadata' else values[area]
    target[key] = value; C.P.write_json(paths[area], values[area])
    if area == 'journal': original._load = lambda: copy.deepcopy(values['journal'])
    with pytest.raises(RuntimeError): validate()


def test_migration_retains_actual_raw_bytes_never_claims_verification_or_save(tmp_path, monkeypatch):
    C, original, values, paths, validate = accepted_fixture(tmp_path, monkeypatch)
    evidence = validate(); Controller, Backend = A.continuation_classes(C, evidence)
    c = object.__new__(Controller); c.work_dir = tmp_path / 'new'; c.journal = c.work_dir / 'controller.json'
    c.binding_sha = 'c' * 64; c.binding = {'code_sha256': A.CODE_SHA}; c.accepted_evidence = evidence
    result = c.migrate(); state = c._load()
    assert result['status'] == 'ACCEPTED_V2_UNRECONCILED' and result['kernel_ref'] == A.ACTUAL_REF
    assert 'verification' not in state and 'submission' not in state
    assert state['push']['native_save_performed_by_this_controller'] is False
    assert (c.work_dir / 'actual_push_response_private.json').read_bytes() == paths['response'].read_bytes()
    old_bytes = paths['journal'].read_bytes(); c.migrate(); assert paths['journal'].read_bytes() == old_bytes
    # A real original status transaction over a wholly fake offline backend.
    c._dataset = lambda version=None: 1
    c.backend = SimpleNamespace(kernel_info=lambda ref, version: {
        'ref': ref, 'version': version, 'kernel_id': A.KERNEL_ID, 'datasets': [C.S.DATASET],
        'is_private': True, 'enable_gpu': True, 'enable_internet': False, 'competitions': [C.S.COMPETITION],
        'kernels': [], 'models': [], 'code_sha256': A.CODE_SHA},
        kernel_status=lambda ref, version: {'status':'RUNNING','has_failure_message':False})
    result = c.status()
    assert result['status'] == 'KERNEL_PUSHED' and result['kernel_status'] == 'RUNNING'
    assert result['kernel_ref'] == A.ACTUAL_REF and c._load()['push']['kernel_version'] == 2
    assert 'verification' not in c._load() and 'submission' not in c._load()
