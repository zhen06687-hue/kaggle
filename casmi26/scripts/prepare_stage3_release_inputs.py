#!/usr/bin/env python3
"""Prepare compact all-clean release controls and a concrete bundle spec.

No model training, fetching, upload, submission or power operation occurs.
Actual candidate generation requires completed same-input strict CV. Plan-only
mode writes paths and explicitly claims neither validation nor readiness.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.utils.artifacts import sha256_file
from src.pipeline.stage3 import validate_cv_selection_report, write_json
from src.inference.stage3_bundle import production_fusion_config, validate_stage2_config, validate_licenses


def _existing(paths):
    return next((Path(path) for path in paths if Path(path).is_file()), None)


def build_spec(root, output, *, models_root=None, candidate_db=None, cv_selection_report=None,
               formula_cv_report=None, wheelhouse=None, candidate_cv_manifest=None,
               original_identity_cache=None, model_scope='production_all_clean', fold_embeddings_root=None):
    root, output = Path(root).resolve(), Path(output).resolve()
    models = Path(models_root).resolve() if models_root else root / 'stage3/models'
    retriever, formula = models / 'production/retriever', models / 'production/formula'
    spec = {'raw_train': str(root / 'raw/train.parquet'), 'metadata': str(root / 'processed/clean_train_meta.parquet'),
        'observed_cache_manifest': str(root / 'stage3/observed_cache/manifest.json'),
        'candidate_db': str(Path(candidate_db).resolve() if candidate_db else root / 'candidate_db'),
        'candidate_db_cv_manifest': str(Path(candidate_cv_manifest).resolve() if candidate_cv_manifest else output / 'candidate_db_cv_manifest.json'),
        'original_candidates': str(output / 'original_candidates.parquet'),
        'original_identity_cache': str(Path(original_identity_cache).resolve() if original_identity_cache else output / 'original_identity_cache'),
        'stage2_index': str(root / 'stage2/index'),
        'stage2_config': str(output / 'stage2_production_config.json'), 'fusion_config': str(output / 'fusion_config.json'),
        'cv_selection_report': str(Path(cv_selection_report).resolve() if cv_selection_report else root / 'stage3/oof/stage3_oof_results.json'),
        'formula_cv_report': str(Path(formula_cv_report).resolve() if formula_cv_report else root / 'stage3/formula_cv/five_fold_formula_recall.json'),
        'retriever_checkpoint': str(retriever / 'retriever_weights.pt'),
        'retriever_training_audit': str(retriever / 'production_training_audit.json'),
        'retriever_train_indices': str(retriever / 'production_manifest/train_indices.parquet'),
        'formula_checkpoint': str(formula / 'formula_weights.pt'),
        'formula_training_audit': str(formula / 'production_training_audit.json'),
        'formula_train_indices': str(formula / 'production_manifest/train_indices.parquet'),
        'wheelhouse': str(Path(wheelhouse).resolve() if wheelhouse else root / 'release/python313/wheels'),
        'license_evidence': {}, 'candidate_batch_size': 128, 'max_runtime_seconds': 30600}
    if model_scope == '5fold_ensemble':
        for kind in ('retriever', 'formula'):
            for suffix in ('checkpoint', 'training_audit', 'train_indices'): spec.pop(kind + '_' + suffix)
        spec.update(model_scope='5fold_ensemble', cv_root=str(root / 'cv_splits'),
            fold_embeddings_root=str(Path(fold_embeddings_root).resolve() if fold_embeddings_root else output / 'fold_embeddings'),
            query_batch_size=32, candidate_batch_size=4096, formula_batch_size=16, formula_workers=8, preparation_workers=0)
        spec['folds'] = []
        for fold in range(5):
            entry = {'fold': fold}
            for kind in ('retriever', 'formula'):
                folder = models / f'fold_{fold}' / kind
                entry[kind + '_checkpoint'] = str(folder / ('retriever_weights.pt' if kind == 'retriever' else 'formula_weights.pt'))
                entry[kind + '_training_audit'] = str(folder / ('fold_training_audit.json' if kind == 'retriever' else 'formula_training_audit.json'))
                entry[kind + '_train_indices'] = str(root / f'cv_splits/fold_{fold}/train_indices.parquet')
            spec['folds'].append(entry)
    elif model_scope != 'production_all_clean':
        raise ValueError('Unsupported deployment model scope')
    return spec


def stage2_production_config(source, historical_report):
    """Use the recorded all-OOF Class1 production fit, never fold-weight means."""
    source, historical_report = Path(source), Path(historical_report)
    original, historical = json.loads(source.read_text()), json.loads(historical_report.read_text())
    raw = original.get('pipeline_config', original)
    pipeline = validate_stage2_config(raw)
    if historical.get('production_variant') != pipeline.get('variant'):
        raise ValueError('Stage2 production variant differs from its recorded selection')
    tuning = original.get('production_tuning')
    if tuning is not None:
        params = tuning.get('params', {})
        required = {'entropy', 'loss', 'cosine', 'instrument', 'adduct', 'energy', 'max_aggregation'}
        if set(params) != required or tuning.get('class1_molecules', 0) < 1:
            raise ValueError('Stage2 production fit lacks its all-OOF Class1 tuning record')
        total = sum(float(params[name]) for name in ('entropy', 'loss', 'cosine'))
        if not math.isfinite(total) or total <= 0:
            raise ValueError('Invalid recorded Stage2 production spectral normalization')
        expected = {'entropy': params['entropy'] / total, 'neutral_loss_entropy': params['loss'] / total,
            'sqrt_cosine': params['cosine'] / total, 'instrument_match': params['instrument'],
            'adduct_match': params['adduct'], 'energy_match': params['energy'],
            'max_aggregation_weight': params['max_aggregation'], 'top3_aggregation_weight': 0.}
        if pipeline.get('weights') != expected or pipeline.get('analog_weight') != .7:
            raise ValueError('Stage2 production weights differ from the recorded all-OOF fit')
    # Self-consistent alternative params are still a different experiment.
    # Every supplied path must contain the actual recorded production fit.
    recorded = json.loads((PROJECT / 'configs/stage2.json').read_text())['pipeline_config']
    if pipeline != validate_stage2_config(recorded):
        raise ValueError('Stage2 weights differ from the actual recorded production selection')
    return pipeline, {'source_sha256': sha256_file(source), 'historical_report_sha256': sha256_file(historical_report),
        'variant': pipeline['variant'], 'selection': original.get('selection', 'Exact recorded production configuration'),
        'fold_averaging_used': False, 'class1_tuning_molecules': tuning.get('class1_molecules') if tuning else None}


def _verify_evidence(record, base):
    path = Path(record['path'])
    path = path if path.is_absolute() else Path(base) / path
    if (not path.is_file() or path.is_symlink() or path.stat().st_size < 1
            or ('size_bytes' in record and path.stat().st_size != record['size_bytes'])
            or ('sha256' in record and sha256_file(path) != record['sha256'])):
        raise ValueError('License evidence is missing or changed: ' + path.name)
    return path.resolve()


def license_paths(catalog, *, reviewed_sources=None, acquisition=None, overrides=None):
    reviewed_path = Path(reviewed_sources) if reviewed_sources else None
    acquisition_path = Path(acquisition) if acquisition else None
    reviewed = {row['name']: row for row in json.loads(reviewed_path.read_text()).get('sources', [])} if reviewed_path else {}
    acquired = {row['source']: row for row in json.loads(acquisition_path.read_text()).get('sources', [])} if acquisition_path else {}
    mapping, proof = {}, {}
    for source in catalog.get('sources', []):
        name = source['name']
        reviewed_source = reviewed.get(name)
        if reviewed_source is not None and any(reviewed_source.get(key) != source.get(key) for key in
                ('sha256', 'license_id', 'license_url', 'provenance_url', 'redistribution_scope')):
            raise ValueError('Reviewed source record differs from the actual catalogue: ' + name)
        if overrides and name in overrides:
            path = _verify_evidence({'path': str(overrides[name])}, Path.cwd())
            kind = 'explicit_license_evidence'
        else:
            evidence = (source.get('snapshot_metadata', {}).get('license_evidence') or
                        (reviewed_source or {}).get('snapshot_metadata', {}).get('license_evidence') or
                        acquired.get(name if name != 'train' else 'official', {}).get('license_sidecars') or [])
            if evidence:
                # Validate every declared sidecar before selecting a representative.
                base = reviewed_path.parent if reviewed_path else acquisition_path.parent if acquisition_path else Path.cwd()
                verified = [(_verify_evidence(item, base), item) for item in evidence]
                path = next((path for path, item in verified if 'license' in str(item.get('source', '')).lower()), verified[0][0])
                kind = 'captured_license_or_provider_metadata'
            elif reviewed_path is not None and reviewed_source is not None:
                path = _verify_evidence({'path': str(reviewed_path)}, Path.cwd())
                kind = 'reviewed_license_record'
            else:
                raise ValueError('No captured evidence or matching reviewed license record for: ' + name)
        mapping[name] = str(path)
        proof[name] = {'path': str(path), 'sha256': sha256_file(path), 'evidence_kind': kind,
                       'captured_provider_evidence': kind == 'captured_license_or_provider_metadata',
                       'captured_terms_claimed': False}
    validate_licenses(catalog, mapping)
    return mapping, proof


def preserve_cv_manifest(current, preserved, expected_sha):
    current, preserved = Path(current), Path(preserved)
    if current.resolve() == preserved.resolve() or (current.exists() and preserved.exists() and current.samefile(preserved)):
        raise ValueError('Candidate CV snapshot must be an independent file, not the live manifest or its hardlink')
    if preserved.exists():
        if preserved.is_symlink() or sha256_file(preserved) != expected_sha:
            raise ValueError('Preserved candidate CV manifest differs from actual evaluation')
    else:
        data = current.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected_sha:
            raise ValueError('Capture the original candidate CV manifest before attaching production embeddings')
        preserved.parent.mkdir(parents=True, exist_ok=True)
        temporary = preserved.with_name(preserved.name + '.pending')
        temporary.write_bytes(data)
        temporary.replace(preserved)
    preserved.chmod(0o444)
    return json.loads(preserved.read_text())


def compact_original_candidates(metadata, identity_cache, output):
    import polars as pl
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from src.data.stage3_identity_cache import load_identity_cache
    metadata, output = Path(metadata), Path(output)
    source = pl.read_parquet(metadata, columns=['is_clean', 'normalized_smiles'])
    if source.schema['is_clean'] != pl.Boolean:
        raise ValueError('Production candidates require Boolean is_clean metadata')
    clean = source.filter(pl.col('is_clean').fill_null(False))['normalized_smiles']
    if clean.null_count():
        raise ValueError('A clean training structure cannot be null')
    smiles = clean.unique().sort().to_list()
    if not smiles:
        raise ValueError('No clean production candidate structures')
    cache = load_identity_cache(identity_cache, metadata)
    rows = []
    for value in smiles:
        attributes = cache.get(value)
        if (not attributes or attributes['status'] != 'ok' or not attributes['official_key']
                or attributes['exact_mass'] is None or not math.isfinite(attributes['exact_mass'])
                or attributes['exact_mass'] <= 0 or attributes['formal_charge'] != 0):
            raise ValueError('Clean structure missing valid neutral attributes in verified identity cache')
        molecule = Chem.MolFromSmiles(value)
        if molecule is None or Chem.GetFormalCharge(molecule) != 0:
            raise ValueError('Original serialized clean candidate must remain a valid net-neutral structure')
        # Only official keys come from Canonicalize. An isotope-bearing
        # tautomer can have different serialized mass/formula after that pass.
        original_mass = float(rdMolDescriptors.CalcExactMolWt(molecule))
        if not math.isfinite(original_mass) or original_mass <= 0:
            raise ValueError('Original serialized clean candidate has invalid exact mass')
        rows.append({'normalized_smiles': value, 'exact_neutral_mass': original_mass,
                     'tautomer_inchikey14': attributes['official_key']})
    table = pl.DataFrame(rows, schema={'normalized_smiles': pl.String, 'exact_neutral_mass': pl.Float64,
                                     'tautomer_inchikey14': pl.String})
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if output.is_symlink() or not pl.read_parquet(output).equals(table):
            raise ValueError('Existing production original candidate table conflicts with current clean structures')
    else:
        temporary = output.with_name(output.name + '.pending')
        table.write_parquet(temporary, compression='zstd')
        temporary.replace(output)
    return {'clean_spectrum_rows': len(clean), 'distinct_clean_smiles': len(table),
            'distinct_official_identities': table['tautomer_inchikey14'].n_unique(),
            'path': str(output), 'sha256': sha256_file(output), 'columns': table.columns,
            'identity_cache_manifest_sha256': sha256_file(Path(identity_cache) / 'manifest.json'),
            'cv_blacklists_read': False, 'query_labels_read': False}


def _prepare_impl(root, output, *, plan_only=False, identity_cache=None, stage2_config_source=None,
            stage2_historical_report=None, reviewed_sources=None, acquisition=None, license_overrides=None, **spec_options):
    root, output = Path(root).resolve(), Path(output).resolve()
    spec = build_spec(root, output, **spec_options)
    report = {'status': 'RELEASE_INPUTS_PLANNED_NOT_VALIDATED', 'validated_cv': False,
              'bundle_prepared': False, 'kaggle_submitted': False}
    if not plan_only:
        metadata, raw = Path(spec['metadata']), Path(spec['raw_train'])
        if spec.get('model_scope') == '5fold_ensemble':
            from src.inference.stage3_ensemble import validate_ensemble_evaluation_reports
            proof = validate_ensemble_evaluation_reports(spec['cv_selection_report'], spec['formula_cv_report'])
            if proof['metadata_sha256'] != sha256_file(metadata) or proof['raw_train_sha256'] != sha256_file(raw):
                raise ValueError('Five-fold deployment report belongs to different actual inputs')
            selected = {'cv_selection_report_sha256': proof['cv_selection_report_sha256'],
                'model_scope': '5fold_ensemble', 'strict_nested_fusion_completed': False}
        else:
            selected = validate_cv_selection_report(spec['cv_selection_report'],
                metadata_sha256=sha256_file(metadata), raw_train_sha256=sha256_file(raw))
        report.update(selected, validated_cv=True)
        cv = json.loads(Path(spec['cv_selection_report']).read_text())
        current_catalog = Path(spec['candidate_db']) / 'manifest.json'
        catalog = preserve_cv_manifest(current_catalog, spec['candidate_db_cv_manifest'], cv.get('candidate_db_manifest_sha256'))
        current = json.loads(current_catalog.read_text())
        before = {name: value for name, value in catalog.get('files', {}).items() if name != 'embeddings.npy'}
        after = {name: value for name, value in current.get('files', {}).items() if name != 'embeddings.npy'}
        if (not before or before != after or any(current.get(key) != catalog.get(key) for key in
                ('rows', 'identity', 'mass_range_da', 'elements', 'sources', 'development_record_limit'))):
            raise ValueError('Current catalogue structures/policy differ from the preserved CV catalogue')
        if sha256_file(Path(spec['stage2_index']) / 'manifest.json') != cv.get('stage2_index_manifest_sha256'):
            raise ValueError('Release Stage2 index manifest differs from the actual evaluated index')
        stage2, stage2_proof = stage2_production_config(stage2_config_source or PROJECT / 'configs/stage2.json',
            stage2_historical_report or PROJECT / 'reports/stage2-20261204-full/stage2_cv_results.json')
        reviewed = Path(reviewed_sources) if reviewed_sources else _existing([root / 'catalog_inputs/reviewed_sources.json', root / 'reviewed_sources.json'])
        acquisition_path = Path(acquisition) if acquisition else _existing([root / 'downloads/acquisition_manifest.json', root / 'acquisition_manifest.json'])
        spec['license_evidence'], license_proof = license_paths(catalog, reviewed_sources=reviewed,
            acquisition=acquisition_path, overrides=license_overrides)
        original_source_cache = identity_cache or root / 'identity_cache'
        originals = compact_original_candidates(metadata, original_source_cache, spec['original_candidates'])
        from src.data.stage3_portable_identity_cache import build_portable_identity_cache
        portable = build_portable_identity_cache(spec['original_candidates'], original_source_cache,
                                                 metadata, spec['original_identity_cache'])
        write_json(Path(spec['stage2_config']), stage2)
        write_json(Path(spec['fusion_config']), production_fusion_config(spec['cv_selection_report']))
        report.update(status='RELEASE_INPUTS_PREPARED', original_candidates=originals,
                      original_identity_cache=portable,
                      stage2_production_selection=stage2_proof, license_evidence=license_proof,
                      candidate_db_cv_manifest_sha256=sha256_file(Path(spec['candidate_db_cv_manifest'])))
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'release_spec.json', spec)
    if spec.get('model_scope') == '5fold_ensemble':
        write_json(output / 'fold_embedding_spec.json', {'model_scope': '5fold_ensemble', 'folds': [
            {'fold': row['fold'], 'checkpoint': row['retriever_checkpoint'],
             'training_audit': row['retriever_training_audit'], 'train_indices': row['retriever_train_indices']}
            for row in spec['folds']]})
    missing = [key for key, value in spec.items() if isinstance(value, str) and not Path(value).exists()]
    if not spec['license_evidence']:
        missing.append('license_evidence')
    report.update(release_spec=str(output / 'release_spec.json'), release_spec_sha256=sha256_file(output / 'release_spec.json'),
                  missing_bundle_inputs=missing, final_bundle_validation_required=True)
    write_json(output / 'release_inputs_manifest.json', report)
    return report


def prepare(root, output, **options):
    output = Path(output).resolve()
    if not options.get('plan_only', False):
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / 'release_inputs_manifest.json', {'status': 'RELEASE_INPUTS_PREPARING',
                   'validated_cv': False, 'bundle_prepared': False, 'kaggle_submitted': False})
    try:
        return _prepare_impl(root, output, **options)
    except BaseException as error:
        if not options.get('plan_only', False):
            write_json(output / 'release_inputs_manifest.json', {'status': 'RELEASE_INPUTS_FAILED',
                'validated_cv': False, 'bundle_prepared': False, 'error_class': type(error).__name__})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--model-scope', choices=['production_all_clean', '5fold_ensemble'], default='production_all_clean')
    for name in ('identity-cache', 'models-root', 'candidate-db', 'candidate-cv-manifest', 'cv-selection-report',
                 'formula-cv-report', 'wheelhouse', 'stage2-config-source', 'stage2-historical-report',
                 'reviewed-sources', 'acquisition', 'original-identity-cache', 'fold-embeddings-root'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--license-evidence', action='append', default=[], metavar='SOURCE=PATH')
    args = parser.parse_args(argv)
    overrides = {}
    for value in args.license_evidence:
        if '=' not in value:
            parser.error('--license-evidence requires SOURCE=PATH')
        name, path = value.split('=', 1)
        overrides[name] = Path(path).resolve()
    options = vars(args).copy()
    root, output = options.pop('root'), options.pop('output')
    options.pop('license_evidence')
    options['license_overrides'] = overrides
    # None overrides retain concrete, consistent default locations.
    options = {key: value for key, value in options.items() if value is not None}
    result = prepare(root, output or root / 'release', **options)
    print(json.dumps({'status': result['status'], 'validated_cv': result['validated_cv'],
                      'release_spec': result['release_spec'], 'missing_bundle_inputs': result['missing_bundle_inputs']}))


if __name__ == '__main__':
    main()
