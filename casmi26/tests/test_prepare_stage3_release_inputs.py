"""Small structural fixtures; no fabricated completed production CV metrics."""
import json
from pathlib import Path
import stat

import polars as pl
import pytest

from scripts import prepare_stage3_release_inputs as script
from src.data.stage3_identity_cache import build_identity_cache
from src.chemistry.official_identity import canonicalize_smiles_to_ik14
from src.pipeline.stage3 import write_json
from src.utils.artifacts import sha256_file


def _inputs(root):
    metadata = root / 'processed/clean_train_meta.parquet'
    metadata.parent.mkdir(parents=True)
    pl.DataFrame({'normalized_smiles': ['CCO', 'OCC', 'invalid', 'CCO'],
                  'is_clean': [True, True, False, True]}).write_parquet(metadata)
    raw = root / 'raw/train.parquet'
    raw.parent.mkdir()
    raw.write_bytes(b'small fixture raw identity only')
    build_identity_cache(metadata, root / 'identity_cache', workers=1)
    index = root / 'stage2/index/manifest.json'
    write_json(index, {'fixture': True})
    capture = root / 'downloads/provenance/coconut/license.txt'
    capture.parent.mkdir(parents=True)
    capture.write_text('Fixture CC0 provider declaration; not a real release artifact.\n')
    evidence = {'source': 'coconut:license', 'path': str(capture), 'sha256': sha256_file(capture),
                'size_bytes': capture.stat().st_size}
    sources = []
    for name, license_id, scope in [('train', 'competition-private', 'private_competition'), ('coconut', 'CC0-1.0', 'public')]:
        sources.append({'name': name, 'sha256': ('a' if name == 'train' else 'b') * 64,
            'license_id': license_id, 'license_url': 'https://example.org/' + name + '/license',
            'provenance_url': 'https://example.org/' + name, 'redistribution_scope': scope,
            'license_reviewed': True, 'training_allowed': True, 'redistribution_allowed': True,
            'review_date': '2026-12-04',
            'snapshot_metadata': {'license_evidence': [evidence]} if name == 'coconut' else {}})
    catalog = root / 'candidate_db/manifest.json'
    write_json(catalog, {'sources': sources, 'fixture': True, 'files': {'structures.parquet': {'sha256': 'c' * 64}}})
    reviewed = root / 'catalog_inputs/reviewed_sources.json'
    write_json(reviewed, {'sources': sources})
    cv = root / 'stage3/oof/stage3_oof_results.json'
    # Only a schema/flow fixture: the real gate is tested rejecting this report.
    write_json(cv, {'fixture': True, 'candidate_db_manifest_sha256': sha256_file(catalog),
        'stage2_index_manifest_sha256': sha256_file(index), 'candidate_contrasts': {'expanded': {
            'fusion_weights': {str(i): {name: .2 for name in ('stage2', 'cosine', 'fingerprint', 'formula', 'np_prior')}
                               for i in range(5)}}}})
    return metadata, raw, cv, catalog, reviewed


def test_plan_only_uses_actual_paths_without_claiming_validation_or_generating_candidates(tmp_path):
    report = script.prepare(tmp_path / 'root', tmp_path / 'root/release', plan_only=True)
    spec = json.loads(Path(report['release_spec']).read_text())
    assert report['status'] == 'RELEASE_INPUTS_PLANNED_NOT_VALIDATED' and not report['validated_cv']
    assert not Path(spec['original_candidates']).exists()
    assert spec['observed_cache_manifest'].endswith('stage3/observed_cache/manifest.json')
    assert spec['cv_selection_report'].endswith('stage3/oof/stage3_oof_results.json')
    assert spec['formula_training_audit'].endswith('production/formula/production_training_audit.json')
    assert spec['wheelhouse'].endswith('release/python313/wheels')
    assert spec['candidate_db'].endswith('root/candidate_db')
    assert spec['original_identity_cache'].endswith('release/original_identity_cache')


def test_actual_generation_rejects_unfinished_cv_before_creating_candidate_table(tmp_path):
    _inputs(tmp_path)
    with pytest.raises(ValueError, match='completed strict CV'):
        script.prepare(tmp_path, tmp_path / 'release')
    assert not (tmp_path / 'release/original_candidates.parquet').exists()
    assert json.loads((tmp_path / 'release/release_inputs_manifest.json').read_text())['status'] == 'RELEASE_INPUTS_FAILED'


def test_small_all_clean_join_preserves_original_strings_and_no_fold_blacklist(tmp_path, monkeypatch):
    metadata, raw, cv, catalog, reviewed = _inputs(tmp_path)
    forbidden = tmp_path / 'cv_splits/fold_0/forbidden_candidate_keys.parquet'
    forbidden.parent.mkdir(parents=True)
    pl.DataFrame({'tautomer_inchikey14': [canonicalize_smiles_to_ik14('CCO')]}).write_parquet(forbidden)
    calls = []
    def fixture_gate(path, **bindings):
        assert Path(path) == cv and bindings == {'metadata_sha256': sha256_file(metadata), 'raw_train_sha256': sha256_file(raw)}
        calls.append('gate')
        return {'cv_selection_report_sha256': sha256_file(cv)}
    monkeypatch.setattr(script, 'validate_cv_selection_report', fixture_gate)
    report = script.prepare(tmp_path, tmp_path / 'release')
    assert calls == ['gate'] and report['status'] == 'RELEASE_INPUTS_PREPARED' and not report['bundle_prepared']
    original = pl.read_parquet(tmp_path / 'release/original_candidates.parquet')
    assert original.columns == ['normalized_smiles', 'exact_neutral_mass', 'tautomer_inchikey14']
    assert original['normalized_smiles'].to_list() == ['CCO', 'OCC']
    assert original['tautomer_inchikey14'].n_unique() == 1
    assert original['exact_neutral_mass'].min() < 140  # Actual original control, no expanded-library filter.
    assert not report['original_candidates']['cv_blacklists_read']
    portable = json.loads((tmp_path / 'release/original_identity_cache/manifest.json').read_text())
    assert portable['metadata_sha256'] == sha256_file(metadata)
    assert portable['original_candidates_sha256'] == sha256_file(tmp_path / 'release/original_candidates.parquet')
    assert portable['rows'] == 2 and portable['reused_attributes'] == ['official_key']
    preserved = tmp_path / 'release/candidate_db_cv_manifest.json'
    assert sha256_file(preserved) == sha256_file(catalog) and not stat.S_IMODE(preserved.stat().st_mode) & 0o222
    spec = json.loads((tmp_path / 'release/release_spec.json').read_text())
    assert spec['license_evidence']['train'] == str(reviewed)
    assert report['license_evidence']['train']['evidence_kind'] == 'reviewed_license_record'
    assert not report['license_evidence']['train']['captured_terms_claimed']
    assert 'formula_checkpoint' in report['missing_bundle_inputs']
    pipeline = json.loads((tmp_path / 'release/stage2_production_config.json').read_text())
    recorded = json.loads((script.PROJECT / 'configs/stage2.json').read_text())['pipeline_config']
    assert pipeline == recorded and 'selection' not in pipeline


def test_cv_catalog_snapshot_is_not_reconstructed_after_production_embedding_changes(tmp_path):
    current = tmp_path / 'manifest.json'
    write_json(current, {'rows': 2, 'embeddings': None})
    original_sha = sha256_file(current)
    write_json(current, {'rows': 2, 'embeddings': {'new': True}})
    with pytest.raises(ValueError, match='before attaching'):
        script.preserve_cv_manifest(current, tmp_path / 'preserved.json', original_sha)


def test_original_candidate_mass_uses_exact_serialized_isotope_structure(tmp_path):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from src.data.stage3_identity_cache import load_identity_cache
    smiles='C=C(O[2H])C';metadata=tmp_path/'meta.parquet'
    pl.DataFrame({'normalized_smiles':[smiles],'is_clean':[True]}).write_parquet(metadata)
    build_identity_cache(metadata,tmp_path/'identity_cache',workers=1)
    verified=load_identity_cache(tmp_path/'identity_cache',metadata)
    original_mass=float(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(smiles)))
    assert verified[smiles]['exact_mass'] != original_mass
    output=tmp_path/'original.parquet'
    script.compact_original_candidates(metadata,tmp_path/'identity_cache',output)
    row=pl.read_parquet(output).row(0,named=True)
    assert row['normalized_smiles']==smiles and row['exact_neutral_mass']==original_mass
    assert row['tautomer_inchikey14']==verified[smiles]['official_key']


def test_license_capture_hash_and_actual_catalog_source_must_match_review(tmp_path):
    _, _, _, catalog, reviewed = _inputs(tmp_path)
    data = json.loads(catalog.read_text())
    evidence = data['sources'][1]['snapshot_metadata']['license_evidence'][0]
    Path(evidence['path']).write_text('changed provider capture')
    with pytest.raises(ValueError, match='missing or changed'):
        script.license_paths(data, reviewed_sources=reviewed)
    data['sources'][0]['sha256'] = 'f' * 64
    with pytest.raises(ValueError, match='differs from the actual catalogue'):
        script.license_paths(data, reviewed_sources=reviewed)


def test_unrecorded_stage2_weights_cannot_replace_actual_production_fit(tmp_path):
    source = json.loads((script.PROJECT / 'configs/stage2.json').read_text())
    source['pipeline_config']['weights']['entropy'] += .1
    altered = tmp_path / 'altered.json'
    write_json(altered, source)
    with pytest.raises(ValueError, match='recorded all-OOF fit'):
        script.stage2_production_config(altered, script.PROJECT / 'reports/stage2-20261204-full/stage2_cv_results.json')


def test_coherent_foreign_tuning_params_cannot_replace_committed_production_selection(tmp_path):
    source = json.loads((script.PROJECT / 'configs/stage2.json').read_text())
    params = source['production_tuning']['params']
    params['entropy'] *= 2
    total = sum(params[name] for name in ('entropy', 'loss', 'cosine'))
    source['pipeline_config']['weights'].update(entropy=params['entropy'] / total,
        neutral_loss_entropy=params['loss'] / total, sqrt_cosine=params['cosine'] / total)
    altered = tmp_path / 'coherent_alternative.json'
    write_json(altered, source)
    with pytest.raises(ValueError, match='actual recorded production selection'):
        script.stage2_production_config(altered, script.PROJECT / 'reports/stage2-20261204-full/stage2_cv_results.json')


def test_cv_snapshot_refuses_live_manifest_path_and_hardlink(tmp_path):
    import os
    current = tmp_path / 'manifest.json'
    write_json(current, {'fixture': True})
    digest = sha256_file(current)
    with pytest.raises(ValueError, match='independent file'):
        script.preserve_cv_manifest(current, current, digest)
    alias = tmp_path / 'hardlink.json'
    os.link(current, alias)
    with pytest.raises(ValueError, match='independent file'):
        script.preserve_cv_manifest(current, alias, digest)
    assert sha256_file(current) == digest and stat.S_IMODE(current.stat().st_mode) & 0o200
