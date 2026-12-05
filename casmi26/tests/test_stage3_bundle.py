"""Small local fixtures for release packaging; no training/real CV success is asserted."""
from email.message import EmailMessage
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import zipfile

import numpy as np
import polars as pl
import pytest
import torch

from src.inference import stage3_bundle as bundle

PROJECT = Path(__file__).resolve().parents[1]


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def _reports(tmp_path, **overrides):
    data = {'metadata_sha256': 'a' * 64, 'raw_train_sha256': 'b' * 64,
            'candidate_db_manifest_sha256': 'c' * 64, 'stage2_index_manifest_sha256': 'd' * 64}
    data.update(overrides)
    metrics = {'overall': {'molecules': 1250, 'mrr_at_25': .2},
        'natural_products': {'molecules': 250, 'mrr_at_25': .25},
        'by_class': {str(i): {'molecules': count, 'mrr_at_25': .2} for i, count in [(1, 416), (2, 417), (3, 417)]},
        'by_fold': {str(i): {'molecules': 250, 'mrr_at_25': .2} for i in range(5)},
        'coverage': {'database_covered_queries': 750},
        'details': [{'molecule_id': 'private-id', 'novelty_class': 3}]}
    contexts = []
    for outer, inner in [(None, i) for i in range(5)] + [(a, b) for a in range(5) for b in range(5) if a != b]:
        provenance = {'excluded_training_folds': [inner] if outer is None else sorted([outer, inner]),
            'metadata_sha256': data['metadata_sha256'], 'raw_train_sha256': data['raw_train_sha256'],
            'checkpoint_sha256': hashlib.sha256(str((outer, inner)).encode()).hexdigest()}
        contexts.append({'outer_fold': outer, 'query_fold': inner, 'retriever': provenance,
                         'formula': {**provenance, 'formal_training_completed': True, 'optimizer_steps': 1}})
    report = {'status': 'STAGE3_NESTED_OOF_EVALUATED', 'full_five_fold_cv_completed': True,
        'nested_fusion_completed': True, 'formula_model_included': True, **data,
        'checkpoints': contexts, 'candidate_contrasts': {name: {
            'ablations': {'nested_fusion': metrics},
            'fusion_weights': {str(i): {key: .2 for key in bundle.FEATURES} for i in range(5)},
            'tuning': {str(i): {'outer_labels_used': 0, 'required_model_exclusions_verified': True} for i in range(5)},
        } for name in ('original', 'expanded')}}
    formula = {'full_five_fold_formula_cv_completed': True, 'truth_candidate_injection': False,
        'enumeration_failures_counted_as_misses': True, 'metrics': {'molecules': 1250, 'top_1': .2, 'top_5': .4, 'top_10': .5},
        'per_fold': {str(i): {'molecules': 250} for i in range(5)},
        'checkpoint_provenance_by_fold': {str(entry['query_fold']): entry['formula']
                                         for entry in contexts if entry['outer_fold'] is None}}
    return _write(tmp_path / 'cv.json', report), _write(tmp_path / 'formula_cv.json', formula)


def _wheel(directory, name, version='1.0', *, dependencies=(), tag='py3-none-any', requires_python='>=3.8', cuda=False):
    directory.mkdir(parents=True, exist_ok=True)
    normalized = name.replace('-', '_')
    path = directory / f'{normalized}-{version}-{tag}.whl'
    metadata = EmailMessage()
    metadata['Metadata-Version'] = '2.1'
    metadata['Name'] = name
    metadata['Version'] = version
    metadata['Requires-Python'] = requires_python
    for dependency in dependencies:
        metadata['Requires-Dist'] = dependency
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr(f'{normalized}-{version}.dist-info/METADATA', metadata.as_bytes())
        archive.writestr(f'{normalized}-{version}.dist-info/WHEEL', 'Wheel-Version: 1.0\nTag: ' + tag + '\n')
        if cuda:
            archive.writestr('torch/lib/libtorch_cuda.so', b'fixture')
    return path


def test_evaluation_proof_excludes_private_per_query_records(tmp_path):
    cv, formula = _reports(tmp_path)
    proof = bundle.validate_evaluation_reports(cv, formula)
    assert proof['cv_selection_report_sha256'] == bundle.file_sha256(cv)
    assert len(proof['checkpoint_contexts']) == 25
    assert 'private-id' not in json.dumps(proof)
    assert 'details' not in json.dumps(proof)
    assert proof['per_query_data_distributed'] is False
    weights = bundle.production_fusion_config(cv)
    assert sum(weights['weights'].values()) == pytest.approx(1.)
    assert weights['cv_selection_report_sha256'] == bundle.file_sha256(cv)


@pytest.mark.parametrize('mutate', [
    lambda r: r.update(nested_fusion_completed=False),
    lambda r: r['checkpoints'].pop(),
    lambda r: r['checkpoints'][0]['retriever'].update(excluded_training_folds=[]),
    lambda r: r['candidate_contrasts']['expanded']['tuning']['0'].update(outer_labels_used=1),
    lambda r: r['candidate_contrasts']['original']['ablations']['nested_fusion']['overall'].update(molecules=1249),
])
def test_missing_or_leaking_cv_provenance_stops_release(tmp_path, mutate):
    cv, formula = _reports(tmp_path)
    value = json.loads(cv.read_text())
    mutate(value)
    _write(cv, value)
    with pytest.raises(ValueError):
        bundle.validate_evaluation_reports(cv, formula)


def test_formula_cv_missing_or_truth_injected_is_rejected(tmp_path):
    cv, formula = _reports(tmp_path)
    value = json.loads(formula.read_text())
    value['truth_candidate_injection'] = True
    _write(formula, value)
    with pytest.raises(ValueError, match='formula recall'):
        bundle.validate_evaluation_reports(cv, formula)


def test_local_wheel_closure_targets_python313_and_pins_cpu_local_version(tmp_path):
    _wheel(tmp_path, 'torch', '2.15.0+cpu', dependencies=["toydep>=1; python_version >= '3.13'"],
           tag='cp313-cp313-manylinux_2_28_x86_64')
    with pytest.raises(ValueError, match='toydep'):
        bundle.validate_wheelhouse(tmp_path, ['torch==2.15.0'])
    _wheel(tmp_path, 'toydep')
    proof = bundle.validate_wheelhouse(tmp_path, ['torch==2.15.0'])
    assert proof['requirements'] == ['torch==2.15.0+cpu', 'toydep==1.0']
    assert proof['wheel_metadata_closure_checked']
    assert proof['target_runtime_executed'] is False


def test_vendored_dist_info_is_not_confused_with_primary_wheel_metadata(tmp_path):
    wheel = _wheel(tmp_path, 'setuptools')
    with zipfile.ZipFile(wheel, 'a') as archive:
        archive.writestr('setuptools/_vendor/toydep-1.0.dist-info/METADATA',
                         'Name: toydep\nVersion: 1.0\n')
        archive.writestr('setuptools/_vendor/toydep-1.0.dist-info/WHEEL',
                         'Wheel-Version: 1.0\nTag: py3-none-any\n')
    proof = bundle.validate_wheelhouse(tmp_path, ['setuptools==1.0'])
    assert proof['requirements'] == ['setuptools==1.0']
    with zipfile.ZipFile(wheel, 'a') as archive:
        archive.writestr('another-1.0.dist-info/METADATA', 'Name: another\nVersion: 1.0\n')
    with pytest.raises(ValueError, match='ambiguous distribution'):
        bundle.validate_wheelhouse(tmp_path, ['setuptools==1.0'])


@pytest.mark.parametrize('tag,requires_python,cuda,dependencies', [
    ('cp312-cp312-manylinux_2_28_x86_64', '>=3.8', False, ()),
    ('cp313t-cp313t-manylinux_2_28_x86_64', '>=3.8', False, ()),
    ('cp313-cp313-win_amd64', '>=3.8', False, ()),
    ('cp313-cp313-manylinux_2_28_x86_64', '>=3.14', False, ()),
    ('cp313-cp313-manylinux_2_28_x86_64', '>=3.8', True, ()),
    ('cp313-cp313-manylinux_2_28_x86_64', '>=3.8', False, ('nvidia-cudnn-cu12>=1',)),
])
def test_incompatible_or_cuda_torch_wheels_cannot_be_bundled(tmp_path, tag, requires_python, cuda, dependencies):
    _wheel(tmp_path, 'torch', '2.15.0', tag=tag, requires_python=requires_python, cuda=cuda, dependencies=dependencies)
    with pytest.raises(ValueError, match='compatible Python3.13 CPU'):
        bundle.validate_wheelhouse(tmp_path, ['torch==2.15.0'])


def test_source_license_capture_and_private_competition_scope_are_required(tmp_path):
    evidence = tmp_path / 'license.txt'
    evidence.write_text('Captured CC0 license fixture')
    source = {'name': 'coconut', 'sha256': 'a' * 64, 'provenance_url': 'https://source.example',
        'license_url': 'https://license.example', 'license_id': 'CC0-1.0', 'review_date': '2026-12-04',
        'license_reviewed': True, 'training_allowed': True, 'redistribution_allowed': True,
        'redistribution_scope': 'public'}
    proof = bundle.validate_licenses({'sources': [source]}, {'coconut': str(evidence)})
    assert proof['redistribution_scope'] == 'private_competition'
    assert proof['public_release_allowed'] is False
    assert proof['sources'][0]['evidence_sha256'] == bundle.file_sha256(evidence)
    with pytest.raises(ValueError, match='license evidence'):
        bundle.validate_licenses({'sources': [source]}, {})
    source['license_reviewed'] = False
    with pytest.raises(ValueError, match='reviewed'):
        bundle.validate_licenses({'sources': [source]}, {'coconut': str(evidence)})


def test_cached_embeddings_avoid_graph_encoding_and_normalize_fp16_vectors(monkeypatch):
    from src.pipeline.stage3_evaluation import candidate_from_smiles
    candidate = candidate_from_smiles('Cn1c(=O)c2c(ncn2C)n(C)c1=O')
    embedding = np.zeros((1, 256), dtype=np.float16)
    embedding[0, 0] = 1.001
    database = SimpleNamespace(manifest={'embeddings': {'checkpoint_sha256': 'a' * 64}},
        embeddings=embedding, fingerprints=np.zeros((1, 533), dtype=np.uint8),
        keys=np.asarray([candidate.key], dtype='S14'), search_mass=lambda *a, **kw: [0], smiles=lambda i: candidate.smiles)
    spectral = {'embedding': torch.nn.functional.one_hot(torch.tensor([0]), 256).float(),
                'fingerprint_logits': torch.zeros((1, 4263))}
    base = SimpleNamespace(provenance={'checkpoint_sha256': 'a' * 64}, device='cpu', batch_size=2,
                           spectrum=lambda **kw: spectral, molecular=Mock(side_effect=AssertionError('should use mmap')))
    predictor = bundle.CachedRetrieverPredictor(base, database)
    observed = [{'precursor_mz': candidate.exact_mass + 1.007276452, 'adduct': '[M+H]+',
                 'ms2_mzs': [20.], 'ms2_normalized_intensities': [1.]}]
    scores = predictor.score(observed, [candidate])
    assert scores.shape == (1, 2) and scores[0, 0] == pytest.approx(1.)
    base.molecular.assert_not_called()
    database.manifest['embeddings']['checkpoint_sha256'] = 'b' * 64
    with pytest.raises(ValueError, match='production tower'):
        bundle.CachedRetrieverPredictor(base, database)


def test_cached_graph_aliases_fall_back_to_current_molecular_tower():
    from src.pipeline.stage3_evaluation import candidate_from_smiles
    candidate = candidate_from_smiles('CCO')
    database = SimpleNamespace(manifest={'embeddings': {'checkpoint_sha256': 'a' * 64}},
        embeddings=np.zeros((1, 256), dtype=np.float16), keys=np.asarray([candidate.key], dtype='S14'),
        search_mass=lambda *a, **kw: [0], smiles=lambda i: 'OCC')
    base = SimpleNamespace(provenance={'checkpoint_sha256': 'a' * 64})
    assert bundle.CachedRetrieverPredictor(base, database)._cached_row(candidate) is None


def test_missing_trained_evaluation_never_publishes_partial_bundle(tmp_path):
    cv = _write(tmp_path / 'missing_eval.json', {'full_five_fold_cv_completed': False})
    formula = _write(tmp_path / 'missing_formula.json', {})
    output = tmp_path / 'outside_repo' / 'bundle'
    with pytest.raises(ValueError, match='completed five-fold'):
        bundle.prepare_bundle({'cv_selection_report': str(cv), 'formula_cv_report': str(formula)},
                              output, project=PROJECT)
    assert not output.exists()


@pytest.fixture
def assembled_fixture(tmp_path, monkeypatch, request):
    """Assembly fixture uses real source/catalogue arrays; training validators are mocked.

    It exercises publication/inventory mechanics only, not genuine model or CV
    execution. Such mocks never run in the production packaging CLI.
    """
    from src.retrieval.candidate_db import SourceSpec, build_candidate_db, attach_embeddings
    from src.chemistry.official_identity import canonicalize_smiles_to_ik14
    from src.pipeline import stage3_evaluation, stage3_formula
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    import shutil
    project = tmp_path / 'repo' / 'casmi26'
    for name in bundle.SOURCE_ALLOWLIST:
        destination = project / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PROJECT / name, destination)
    for name in ('requirements_stage2_lock.txt', 'requirements_stage3_models.txt'):
        shutil.copy2(PROJECT / name, project / name)
    assets = tmp_path / 'assets'
    assets.mkdir()
    raw, metadata = assets / 'raw.parquet', assets / 'meta.parquet'
    raw.write_bytes(b'unit fixture raw; not actual training input')
    metadata.write_bytes(b'unit fixture metadata; training validation is mocked')
    audit = _write(assets / 'audit.json', {'purpose': 'production_all_clean', 'training_scope': 'all_clean_release',
                                        'train_spectra': 2, 'excluded_training_folds': []})
    checkpoints = {}
    for name in ('retriever', 'formula'):
        checkpoints[name] = assets / (name + '.pt')
        checkpoints[name].write_bytes(b'unit fixture checkpoint; state loading is mocked')
    source_path = assets / 'source.smi'
    molecules = ['Cn1c(=O)c2c(ncn2C)n(C)c1=O', 'OC[C@H]1O[C@H](O)[C@@H](O)[C@@H](O)[C@@H]1O']
    include_identities = bool(getattr(request, 'param', False))
    if include_identities:
        pl.DataFrame({'normalized_smiles': molecules, 'is_clean': [True, True]}).write_parquet(metadata)
    source_path.write_text('\n'.join(molecules) + '\n')
    source = SourceSpec(name='coconut', path=str(source_path), sha256=bundle.file_sha256(source_path),
        provenance_url='https://source.example/coconut', license_id='CC0-1.0', license_url='https://license.example/cc0',
        license_reviewed=True, training_allowed=True, redistribution_allowed=True, review_date='2026-12-04', format='smi')
    catalog_path = assets / 'catalog'
    build_candidate_db([source], catalog_path)
    cv_catalog = assets / 'catalog_cv.json'
    shutil.copy2(catalog_path / 'manifest.json', cv_catalog)
    embeddings = np.zeros((2, 256), dtype=np.float16)
    embeddings[:, 0] = 1
    np.save(assets / 'embeddings.npy', embeddings)
    attach_embeddings(catalog_path, assets / 'embeddings.npy', row_keys_path=catalog_path / 'keys.npy',
        checkpoint_sha256=bundle.file_sha256(checkpoints['retriever']), training_manifest_sha256=bundle.file_sha256(audit))
    index = assets / 'index'
    index.mkdir()
    for name in bundle.INDEX_FILES:
        if name not in {'manifest.json', 'metadata.parquet'}:
            np.save(index / name, np.arange(2))
    pl.DataFrame({'row_id': [0, 1], 'normalized_smiles': molecules}).write_parquet(index / 'metadata.parquet')
    _write(index / 'manifest.json', {'status': 'complete', 'files': [
        {'name': path.name, 'size_bytes': path.stat().st_size, 'sha256': bundle.file_sha256(path)}
        for path in sorted(index.iterdir()) if path.is_file()]})
    cv, formula_cv = _reports(assets, metadata_sha256=bundle.file_sha256(metadata), raw_train_sha256=bundle.file_sha256(raw),
        candidate_db_manifest_sha256=bundle.file_sha256(cv_catalog), stage2_index_manifest_sha256=bundle.file_sha256(index / 'manifest.json'))
    provenance = {'purpose': 'production_all_clean', 'training_scope': 'all_clean_release', 'excluded_training_folds': [],
        'training_audit_sha256': bundle.file_sha256(audit), 'train_indices_sha256': 'e' * 64,
        'metadata_sha256': bundle.file_sha256(metadata), 'raw_train_sha256': bundle.file_sha256(raw),
        'cv_selection_report_sha256': bundle.file_sha256(cv), 'observed_cache_manifest_sha256': 'f' * 64,
        'training_rows': 2}
    def validated(checkpoint, *args, **kwargs):
        return {**provenance, 'checkpoint_sha256': bundle.file_sha256(checkpoint)}
    monkeypatch.setattr(stage3_evaluation, 'validate_release_checkpoint_provenance', validated)
    monkeypatch.setattr(stage3_evaluation.RetrieverPredictor, 'from_checkpoint', Mock(return_value=object()))
    monkeypatch.setattr(stage3_formula.FormulaPredictor, 'from_checkpoint', Mock(return_value=object()))
    original = assets / 'original.parquet'
    pl.DataFrame({'normalized_smiles': molecules,
        'exact_neutral_mass': [rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(text)) for text in molecules],
        'tautomer_inchikey14': [canonicalize_smiles_to_ik14(text) for text in molecules]}).write_parquet(original)
    stage2_config = _write(assets / 'stage2.json', {})
    wheelhouse = assets / 'wheels'
    for pin in bundle.runtime_requirements(project):
        name, version = pin.split('==')
        _wheel(wheelhouse, name, version + '+cpu' if name == 'torch' else version)
    license_path = assets / 'license.txt'
    license_path.write_text('Captured license evidence fixture')
    specification = {'candidate_db': str(catalog_path), 'candidate_db_cv_manifest': str(cv_catalog),
        'original_candidates': str(original), 'stage2_index': str(index), 'stage2_config': str(stage2_config),
        'cv_selection_report': str(cv), 'formula_cv_report': str(formula_cv), 'raw_train': str(raw), 'metadata': str(metadata),
        'train_indices': 'not-used-by-mocked-training-validator', 'observed_cache_manifest': 'not-used-by-mock',
        'retriever_checkpoint': str(checkpoints['retriever']), 'formula_checkpoint': str(checkpoints['formula']),
        'retriever_training_audit': str(audit), 'formula_training_audit': str(audit), 'wheelhouse': str(wheelhouse),
        'license_evidence': {'coconut': str(license_path)}}
    if include_identities:
        from src.data.stage3_identity_cache import build_identity_cache
        from src.data.stage3_portable_identity_cache import build_portable_identity_cache
        build_identity_cache(metadata, assets / 'source_identity_cache', workers=1)
        build_portable_identity_cache(original, assets / 'source_identity_cache', metadata, assets / 'portable_identities')
        specification['original_identity_cache'] = str(assets / 'portable_identities')
    output = tmp_path / 'release' / 'bundle'
    result = bundle.prepare_bundle(specification, output, project=project)
    return output, result


def test_full_assembly_fixture_verifies_inventory_without_raw_or_cv_labels(assembled_fixture):
    output, result = assembled_fixture
    assert result['status'] == 'STAGE3_BUNDLE_PREPARED'
    assert result['full_test_offline_inference_executed'] is False
    assert bundle.verify_bundle(output)['verified']
    names = {file.relative_to(output).as_posix() for file in output.rglob('*') if file.is_file()}
    assert not any('ground_truth' in name or 'forbidden_candidate' in name or 'train_indices' in name for name in names)
    assert 'private-id' not in (output / 'evaluation_proof.json').read_text()
    assert not (output / 'raw.parquet').exists()
    assert 'torch==2.15.0+cpu' in (output / 'offline_requirements.txt').read_text()
    assert bundle.verify_bundle(output)['original_identity_cache_included'] is False


@pytest.mark.parametrize('assembled_fixture', [True], indirect=True)
def test_portable_original_identities_are_packaged_and_bound_to_production_metadata(assembled_fixture):
    output, _ = assembled_fixture
    assert bundle.verify_bundle(output)['original_identity_cache_included'] is True
    portable = output / 'original_identity_cache'
    assert {path.name for path in portable.iterdir()} == set(bundle.PORTABLE_IDENTITY_FILES)
    manifest_path = portable / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    bindings = json.loads((output / 'model_provenance.json').read_text())
    assert manifest['metadata_sha256'] == bindings['retriever']['metadata_sha256']
    assert manifest['original_candidates_sha256'] == bundle.file_sha256(output / 'original_candidates.parquet')
    # Even a self-consistent file inventory cannot substitute a map from a
    # different supervised metadata namespace into the verified release.
    manifest['metadata_sha256'] = '0' * 64
    _write(manifest_path, manifest)
    inventory = json.loads((output / bundle.MANIFEST_NAME).read_text())
    for record in inventory['files']:
        if record['path'] == 'original_identity_cache/manifest.json':
            record.update(size_bytes=manifest_path.stat().st_size, sha256=bundle.file_sha256(manifest_path))
    _write(output / bundle.MANIFEST_NAME, inventory)
    with pytest.raises(ValueError, match='different production metadata'):
        bundle.verify_bundle(output)


def test_prepared_bundle_detects_mutation_and_unlisted_payloads(assembled_fixture):
    output, _ = assembled_fixture
    unexpected = output / 'cached_predictions.csv'
    unexpected.write_text('not allowed')
    with pytest.raises(ValueError, match='unlisted'):
        bundle.verify_bundle(output)
    unexpected.unlink()
    (output / 'models/formula.pt').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='checksum'):
        bundle.verify_bundle(output)


def test_unrelated_formula_recall_report_cannot_be_paired_with_main_cv(tmp_path):
    cv, formula = _reports(tmp_path)
    value = json.loads(formula.read_text())
    value['checkpoint_provenance_by_fold']['0']['checkpoint_sha256'] = 'f' * 64
    _write(formula, value)
    with pytest.raises(ValueError, match='unrelated'):
        bundle.validate_evaluation_reports(cv, formula)


def test_bundle_rejects_nested_manifest_named_unlisted_payload(assembled_fixture):
    output, _ = assembled_fixture
    hidden = output / 'catalog' / bundle.MANIFEST_NAME
    hidden.write_text('unlisted private payload')
    with pytest.raises(ValueError, match='unlisted'):
        bundle.verify_bundle(output)


def test_stage2_config_cannot_smuggle_query_truth_or_unrecognized_fields():
    with pytest.raises(ValueError, match='per-query'):
        bundle.validate_stage2_config({'details': [{'truth_smiles': 'private'}]})
    with pytest.raises(ValueError, match='Unexpected'):
        bundle.validate_stage2_config({'fold_0': {}})
    assert bundle.validate_stage2_config({'pipeline_config': {'mass_ppm': 15.}, 'inference': {}}) == {'mass_ppm': 15.}


def test_flat_zip_and_kaggle_expanded_layouts_resolve_same_identity(assembled_fixture, tmp_path):
    import shutil
    output, _ = assembled_fixture
    upload = tmp_path / 'attachment'
    wrapper = bundle.prepare_archive(output, upload)
    extracted = bundle.locate_bundle(upload, working_root=tmp_path / 'working')
    assert bundle.file_sha256(extracted / bundle.MANIFEST_NAME) == wrapper['bundle_manifest_sha256']
    assert bundle.verify_bundle(extracted)['verified']
    # Kaggle can expand and remove the source ZIP; the wrapper still refers to
    # this same runtime identity, not to a second distinct dataset.
    auto_expanded = upload / 'casmi26-stage3-runtime'
    shutil.copytree(output, auto_expanded)
    (upload / wrapper['archive']).unlink()
    assert bundle.locate_bundle(upload) == auto_expanded


def test_notebook_compiles_and_only_installs_local_wheels():
    import nbformat
    notebook = nbformat.read(PROJECT / 'notebooks/stage3_offline_submission.ipynb', as_version=4)
    nbformat.validate(notebook)
    assert notebook.metadata.kaggle.isInternetEnabled is False
    source = '\n'.join(cell.source for cell in notebook.cells if cell.cell_type == 'code')
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            compile(cell.source, '<stage3 notebook>', 'exec')
            assert cell.execution_count is None and not cell.outputs
    assert '"--no-index"' in source and '"--only-binary=:all:"' in source
    assert '"fresh_python_process"' in source and '"assertions_count"] == 10' in source
    assert 'competitions submit' not in source and 'datasets create' not in source


@pytest.mark.parametrize('assembled_fixture', [False, True], indirect=True)
def test_runtime_recomputes_arbitrary_current_ids_and_all_ten_assertions(assembled_fixture, monkeypatch, tmp_path):
    from src.pipeline import stage3_evaluation, stage3_formula, stage2
    from src.retrieval import spectral_library
    output, _ = assembled_fixture
    bindings = json.loads((output / 'model_provenance.json').read_text())
    originals = stage3_evaluation.OriginalCandidateCatalogue(output / 'original_candidates.parquet')
    seen = []
    class Neural:
        provenance = bindings['retriever']
        def score(self, observed, candidates):
            assert all(not set(row) & {'molecule_id', 'normalized_smiles', 'molecular_formula', 'exact_neutral_mass'} for row in observed)
            seen.append(len(observed))
            return np.asarray([[.8, .6] for _ in candidates], dtype=np.float32).reshape(-1, 2)
    class Formula:
        provenance = bindings['formula']
        def predict(self, observed):
            assert all('molecular_formula' not in row for row in observed)
            return {'status': 'ok', 'probabilities': {candidate.formula: .5 for candidate in originals.candidates}}
    monkeypatch.setattr(bundle, 'CachedRetrieverPredictor', lambda *args: Neural())
    monkeypatch.setattr(stage3_evaluation.RetrieverPredictor, 'from_checkpoint', Mock(return_value=object()))
    monkeypatch.setattr(stage3_formula.FormulaPredictor, 'from_checkpoint', Mock(return_value=Formula()))
    metadata = pl.DataFrame({'row_id': [0, 1], 'tautomer_inchikey14': list(originals.keys)})
    monkeypatch.setattr(spectral_library, 'SpectrumLibrary', lambda path: SimpleNamespace(metadata=metadata))
    monkeypatch.setattr(stage2, 'collect_molecule_features', lambda *args, **kwargs: {})
    monkeypatch.setattr(stage2, 'rank_feature_candidates', lambda *args, **kwargs: [
        {'smiles': candidate.smiles, 'fused_score': .8} for candidate in originals.candidates])
    mass = originals.candidates[0].exact_mass
    test = tmp_path / 'replacement_test.parquet'
    pl.DataFrame({'molecule_id': ['zz:α', 'zz:α', '007-new'],
        'precursor_mz': [mass + 1.007276452] * 3, 'adduct': ['[M+H]+'] * 3,
        'ms2_mzs': [[20., 30.]] * 3, 'ms2_normalized_intensities': [[.4, 1.]] * 3,
        'normalized_smiles': ['poison-test-label'] * 3, 'molecular_formula': ['poison'] * 3,
        'exact_neutral_mass': [-999.] * 3}).write_parquet(test)
    submission = tmp_path / 'submission.csv'
    ticks = iter([100., 104., 107.])
    monkeypatch.setattr(bundle, 'time', SimpleNamespace(monotonic=lambda: next(ticks)))
    report = bundle.run_bundle_inference(output, test, submission)
    assert report['test_molecules'] == 2 and report['test_spectra'] == 3
    assert set(pl.read_csv(submission)['molecule_id']) == {'zz:α', '007-new'}
    assert sorted(seen) == [1, 2]
    assert report['submission_validation']['assertions_count'] == 10
    assert report['submission_validation']['all_passed']
    assert report['production_cv_blacklist_loaded'] is False and report['kaggle_submitted'] is False
    assert report['cold_start_seconds'] == 4. and report['elapsed_seconds'] == 7.
    assert report['runtime_budget_seconds'] == 30600. and report['inference_runtime_budget_seconds'] == 30596.
    assert report['inference_loop_elapsed_seconds'] < 3.
    if bundle.verify_bundle(output)['original_identity_cache_included']:
        assert report['original_identity_cache']['hits'] == 2
        assert report['original_identity_cache']['misses'] == 0
        assert report['original_identity_cache']['metadata_sha256'] == bindings['retriever']['metadata_sha256']
    else:
        assert 'original_identity_cache' not in report
