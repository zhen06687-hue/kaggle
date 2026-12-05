#!/usr/bin/env python3
"""Return compact public Stage3 evidence; keep weights and structural truths private.

A complete return preserves the30 existing exclusion-set NN/CF checkpoints,
deploys only the10 single-fold models, and requires five-outer fixed-prior /
exploratory level2 crossfit metrics plus actual GPU guarded400 evidence.
It never relabels these results strict nested or all-clean production training.
This script never powers off,
submits, copies raw data, or includes checkpoint bytes in its return archive.
"""
from __future__ import annotations

import argparse
import csv
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
import gzip
import hashlib
import hmac
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import re
import secrets
import stat
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
import zlib

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.utils.runtime import redact_sensitive
from src.inference.stage3_bundle import validate_evaluation_reports
ASSERTION_NAMES = (
    'pinned_rdkit_version', 'exact_two_column_schema', 'nonempty_submission', 'nonempty_string_values',
    'unique_molecule_ids', 'exact_query_id_coverage', 'one_to_twenty_five_nonempty_candidates',
    'all_candidates_have_valid_identity', 'unique_canonical_candidates_per_molecule', 'csv_roundtrip_integrity')

FORMAT = 'casmi26-stage3-public-return-v2'
EVALUATION_STATUS = 'STAGE3_OUTER_OOF_LEVEL2_CROSSFIT_EVALUATED'
MODEL_SCOPE = '5fold_ensemble'
ABLATIONS = ('stage2_only', 'cosine_only', 'fingerprint_only', 'stage3_retrieval', 'formula_only',
             'fixed_prior', 'level2_crossfit')
MAX_ARCHIVE_BYTES = 20 * 1024 * 1024
MAX_EXPANDED_BYTES = 100 * 1024 * 1024
MAX_LOG_SCAN_ENTRIES = 4096
MAX_LOG_SCAN_DEPTH = 6
MAX_SOURCE_LOGS = 512
MAX_LOG_LINE_BYTES = 65536
OOF_COLUMNS = ('query_id_hash', 'fold', 'novelty_class', 'is_natural_product_example', 'rank', 'rr')
PRIVATE_KEYS = frozenset({'smiles', 'normalized_smiles', 'canonical_smiles', 'truth_smiles', 'truth_formula',
    'true_formula', 'molecular_formula', 'tautomer_inchikey14', 'inchikey', 'inchikey14', 'molecule_id',
    'row_id', 'row_ids', 'predictions', 'top_formulas', 'top_10_formulas', 'private_features',
    'train_indices', 'ground_truth', 'expected_ids', 'query_ids', 'molecule_ids'})
NUMERIC_KEYS = frozenset({'rows', 'peaks', 'empty_spectra', 'top_peaks', 'workers', 'unique_inputs',
    'invalid_structures', 'identities_size_bytes', 'processed', 'already_cached', 'ok', 'input_records',
    'processed_records', 'unique_molecules', 'filtered_invalid_mass_elements_charge', 'chemistry_errors',
    'duplicates', 'training_spectra', 'training_molecules', 'train_spectra', 'train_molecules', 'query_spectra',
    'validation_molecules', 'official_identity_overlap', 'legacy_identity_overlap', 'exact_spectrum_overlap',
    'elapsed_seconds', 'optimizer_steps', 'batch_size', 'pretrain_steps', 'finetune_steps', 'steps',
    'learning_rate', 'finetune_learning_rate', 'max_spectra', 'top_peaks', 'd_model', 'spectrum_layers',
    'aggregation_layers', 'embedding_dim', 'heads', 'ppm', 'max_states', 'max_candidates', 'seed',
    'step', 'next_step', 'target_steps', 'loss', 'complete', 'examples_processed', 'examples_total',
    'peak_cuda_memory_bytes', 'resumed', 'resumed_from_step', 'hard_negative_shortage_examples',
    'learned_features', 'fold_roles_used', 'allow_unknown_elements', 'require_single_component'})
DIGEST = re.compile(r'[0-9a-f]{64}')


class ArchiveRejected(RuntimeError):
    pass


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise ArchiveRejected('A mandatory evidence artifact is missing or unsafe: ' + path.name)
    return json.loads(path.read_text())


def safe_relative(root, path):
    root, path = Path(root).resolve(), Path(path)
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ArchiveRejected('Evidence path escapes the selected persistent run root')
    return path.resolve().relative_to(root).as_posix()


def inventory(root, path, role):
    path = Path(path)
    relative = safe_relative(root, path)
    if not path.is_file():
        raise ArchiveRejected('A mandatory inventory artifact is missing: ' + path.name)
    return {'path': relative, 'role': role, 'sha256': sha256(path), 'bytes': path.stat().st_size}


def public_projection(value):
    """Allow numeric run facts and SHA commitments; never copy arbitrary text."""
    if not isinstance(value, dict):
        return {}
    result = {}
    for key, item in value.items():
        if key in PRIVATE_KEYS:
            continue
        if key.endswith('_sha256') and isinstance(item, str) and DIGEST.fullmatch(item):
            result[key] = item
        elif key in NUMERIC_KEYS and isinstance(item, (int, float, bool)) and (not isinstance(item, float) or math.isfinite(item)):
            result[key] = item
        elif key in {'excluded_training_folds', 'required_excluded_training_folds', 'source_excluded_training_folds'} and isinstance(item, list) and all(type(n) is int and n in range(5) for n in item):
            result[key] = item
        elif key in {'config', 'counts', 'training_provenance', 'source_bindings', 'spectrum_initialization', 'source_architecture'} and isinstance(item, dict):
            result[key] = public_projection(item)
        elif key == 'history' and isinstance(item, list):
            result[key] = [public_projection(row) for row in item if isinstance(row, dict)]
    return result


def reject_private_fields(value):
    if isinstance(value, dict):
        if set(value) & PRIVATE_KEYS or any(any(token in str(key).lower() for token in
                ('smiles', 'inchikey', 'truth_formula', 'true_formula')) for key in value):
            raise ArchiveRejected('Structural truths or raw query identifiers entered a public evidence payload')
        for item in value.values(): reject_private_fields(item)
    elif isinstance(value, list):
        for item in value: reject_private_fields(item)


def write_json(path, value):
    reject_private_fields(value)
    text = json.dumps(value, indent=2, allow_nan=False) + '\n'
    text = redact_sensitive(text)
    # Redaction must never silently produce malformed or structurally different JSON.
    parsed = json.loads(text)
    reject_private_fields(parsed)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text)


def expected_exclusions():
    return [(i,) for i in range(5)] + [(a, b) for a in range(5) for b in range(a + 1, 5)]


def validate_approved_scale(value):
    if (not isinstance(value, dict)
            or set(value) != {'user_explicitly_accepted_4_23m_scale', 'actual_candidate_rows',
                              'ten_million_target_superseded', 'candidate_db_cv_manifest_sha256'}
            or value.get('user_explicitly_accepted_4_23m_scale') is not True
            or value.get('ten_million_target_superseded') is not True
            or type(value.get('actual_candidate_rows')) is not int or value['actual_candidate_rows'] < 1
            or not DIGEST.fullmatch(str(value.get('candidate_db_cv_manifest_sha256','')))):
        raise ArchiveRejected('Approved measured candidate scale has invalid or unallowlisted facts')
    return value


def collect_training(root, models, cv_sha, staging):
    records, by_model, sources = [], {}, []
    contexts = [(('fold_' + str(folds[0])) if len(folds) == 1 else ('pair_' + '_'.join(map(str, folds))), folds)
                for folds in expected_exclusions()]
    for context, exclusions in contexts:
        for kind in ('retriever', 'formula'):
            folder = models / context / kind
            checkpoint = folder / ('retriever_weights.pt' if kind == 'retriever' else 'formula_weights.pt')
            report_path = folder / ('training_report.json' if kind == 'retriever' else 'formula_training_report.json')
            audit_path = folder / ('fold_training_audit.json' if kind == 'retriever' else 'formula_training_audit.json')
            report, audit = read_json(report_path), read_json(audit_path)
            deployed = len(exclusions) == 1
            weight = inventory(root, checkpoint, 'deployment_checkpoint_hash_only' if deployed else 'unused_historical_checkpoint_hash_only')
            weight['used_for_deployment'] = deployed
            weight['used_for_current_evaluation'] = deployed
            bound, config = report.get('training_provenance', {}), report.get('config', {})
            expected_kind = kind + '_training'
            if (report.get('kind') != expected_kind or report.get('checkpoint_sha256') != weight['sha256']
                    or report.get('precision') != 'bf16' or config.get('smoke_seconds') is not None
                    or bound.get('excluded_training_folds') != list(exclusions)
                    or audit.get('excluded_training_folds') != list(exclusions)
                    or bound.get('training_audit_sha256') != sha256(audit_path)
                    or bound.get('metadata_sha256') != audit.get('metadata_sha256')
                    or bound.get('train_indices_sha256') != audit.get('train_indices_sha256')):
                raise ArchiveRejected('A required actual checkpoint/report/audit binding failed: ' + context + '_' + kind)
            gpu_name = report.get('gpu_name', '')
            if not isinstance(gpu_name, str) or not re.fullmatch(r'NVIDIA[A-Za-z0-9 ._-]{1,120}', gpu_name):
                raise ArchiveRejected('A formal GPU training report lacks a safe actual GPU identity')
            if kind == 'retriever':
                target = config.get('pretrain_steps', 0) + config.get('finetune_steps', 0)
                if (set(report.get('completed_phases', [])) != {'pretrain', 'domain_finetune'}
                        or config.get('pretrain_steps', 0) < 1 or config.get('finetune_steps', 0) < 1
                        or report.get('optimizer_steps') != target):
                    raise ArchiveRejected('A retriever did not complete both formal optimization phases')
            elif (report.get('formal_training_completed') is not True or config.get('steps', 0) < 1
                    or report.get('optimizer_steps') != config['steps']):
                raise ArchiveRejected('A FormulaNet checkpoint did not complete actual formal optimization')
            if bound.get('purpose') == 'production_all_clean' or bound.get('training_scope') == 'all_clean_release':
                raise ArchiveRejected('Fold-ensemble assets must not be relabelled all-clean production models')
            for key in ('metadata_sha256', 'raw_train_sha256', 'train_indices_sha256', 'observed_cache_manifest_sha256'):
                if not DIGEST.fullmatch(str(bound.get(key, ''))):
                    raise ArchiveRejected('Training provenance is missing a required input digest')
            summary = {'context': context, 'kind': kind, 'production_all_clean': False,
                'used_for_deployment': deployed, 'used_for_current_evaluation': deployed,
                'checkpoint': weight, 'report_sha256': sha256(report_path), 'audit_sha256': sha256(audit_path),
                'gpu_name': gpu_name, 'precision': 'bf16',
                'training': public_projection(report), 'audit': public_projection(audit)}
            write_json(staging / 'training' / (context + '_' + kind + '.json'), summary)
            records.append(weight)
            by_model[(kind, exclusions)] = {'weight': weight, 'bound': bound, 'report': report}
            sources.extend([inventory(root, report_path, 'training_report_projected'), inventory(root, audit_path, 'training_audit_projected')])
            if kind == 'formula':
                cache_path = folder / 'examples/formula_examples_manifest.json'
                cache = read_json(cache_path)
                if report.get('formula_examples_manifest_sha256') != sha256(cache_path):
                    raise ArchiveRejected('Formula supervised cache manifest differs from the actual trained report')
                sources.append(inventory(root, cache_path, 'cache_manifest_projected'))
                write_json(staging / 'cache_manifests' / (context + '_formula_examples.json'), public_projection(cache))
    if len(records) != 30 or len(by_model) != 30 or sum(row['used_for_deployment'] for row in records) != 10:
        raise ArchiveRejected('Preserve the30 actual historical models and deploy only10 single-fold checkpoints')
    return records, by_model, sources


def _summary_metric(rows):
    return sum(row['rr'] for row in rows) / len(rows) if rows else None


def pseudonymized_oof(report, staging, salt):
    """Export allowed evaluation annotations with a private-keyed pseudonym."""
    totals, reference_queries = {}, None
    for contrast in ('original', 'expanded'):
        ablations = report['candidate_contrasts'][contrast]['ablations']
        allowed = set(ABLATIONS)
        if set(ablations) != allowed:
            raise ArchiveRejected('The full evaluated fixed-prior/crossfit seven-ablation comparison is missing')
        for ablation, metrics in ablations.items():
            if ablation not in allowed:
                raise ArchiveRejected('Unsafe OOF ablation name')
            rows = metrics.get('details', [])
            if len(rows) != 1250:
                raise ArchiveRejected('An OOF ablation lacks all1250 actual scored queries')
            converted, seen, query_annotations = [], set(), {}
            for row in rows:
                fold, identifier, rank, rr = row.get('fold'), row.get('molecule_id'), row.get('rank'), row.get('rr')
                if (type(fold) is not int or fold not in range(5) or not isinstance(identifier, str) or not identifier
                        or (fold, identifier) in seen or row.get('novelty_class') not in (1, 2, 3)
                        or type(row.get('is_natural_product_example')) is not bool
                        or (rank is not None and (type(rank) is not int or not 1 <= rank <= 25))
                        or not isinstance(rr, (int, float)) or not math.isfinite(rr)
                        or not math.isclose(rr, 0. if rank is None else 1. / rank, rel_tol=0, abs_tol=1e-12)):
                    raise ArchiveRejected('Invalid, duplicated, or inconsistent actual OOF metric row')
                seen.add((fold, identifier))
                query_annotations[(fold, identifier)] = (row['novelty_class'], row['is_natural_product_example'])
                key = hmac.new(salt, ('casmi26-oof\0' + str(fold) + '\0' + identifier).encode(), hashlib.sha256).hexdigest()
                converted.append({'query_id_hash': key, 'fold': fold, 'novelty_class': row['novelty_class'],
                    'is_natural_product_example': row['is_natural_product_example'], 'rank': rank, 'rr': float(rr)})
            if reference_queries is None: reference_queries = query_annotations
            elif query_annotations != reference_queries:
                raise ArchiveRejected('OOF contrasts or ablations use different actual queries or strata')
            if (any(sum(row['fold'] == fold for row in converted) != 250 for fold in range(5))
                    or sum(row['is_natural_product_example'] for row in converted) != 250
                    or metrics.get('overall', {}).get('molecules') != 1250
                    or not math.isclose(metrics['overall']['mrr_at_25'], _summary_metric(converted), abs_tol=1e-12)
                    or metrics.get('natural_products', {}).get('molecules') != 250):
                raise ArchiveRejected('Actual OOF rows do not reproduce the complete1250/250 summary')
            for novelty in (1, 2, 3):
                subset = [row for row in converted if row['novelty_class'] == novelty]
                declared = metrics.get('by_class', {}).get(str(novelty), {})
                if declared.get('molecules') != len(subset) or not math.isclose(declared.get('mrr_at_25', -1), _summary_metric(subset), abs_tol=1e-12):
                    raise ArchiveRejected('Actual OOF class summary differs from returned metric rows')
            np_rows = [row for row in converted if row['is_natural_product_example']]
            if not math.isclose(metrics['natural_products']['mrr_at_25'], _summary_metric(np_rows), abs_tol=1e-12):
                raise ArchiveRejected('Actual OOF natural-product summary differs from returned metric rows')
            target = staging / 'oof_metrics' / (contrast + '_' + ablation + '.csv')
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=OOF_COLUMNS)
                writer.writeheader(); writer.writerows(converted)
            totals[contrast + '_' + ablation] = {'queries': len(converted), 'mrr_at_25': _summary_metric(converted)}
    return totals


def require_ten_checks(value):
    return (value.get('all_passed') is True and value.get('molecules') == 400
            and value.get('assertions_count') == 10 and set(value.get('assertions', {})) == set(ASSERTION_NAMES)
            and all(flag is True for flag in value['assertions'].values()))


def validation_summary(value):
    return {key: value[key] for key in ('all_passed', 'molecules', 'assertions_count', 'candidates',
        'candidate_count_min', 'candidate_count_max', 'assertions') if key in value}


def validation_protocol(report):
    protocol = report.get('validation_protocol', {})
    if (report.get('status') != EVALUATION_STATUS
            or report.get('full_five_fold_cv_completed') is not True
            or report.get('nested_fusion_completed') is not False
            or report.get('strict_nested_fusion_completed') is not False
            or report.get('fusion_method') != 'level2_crossfit_other_four_outer_folds'
            or protocol.get('name') != 'five_outer_folds_level2_crossfit'
            or protocol.get('strict_nested') is not False
            or protocol.get('level2_crossfit_unbiased') is not False
            or protocol.get('target_fold_labels_used_for_its_fusion_fit') != 0):
        raise ArchiveRejected('Current user protocol requires honest five-outer fixed-prior / exploratory level2 crossfit evidence')
    return {key: protocol[key] for key in ('name', 'strict_nested', 'level2_crossfit_unbiased',
                                          'target_fold_labels_used_for_its_fusion_fit')}


def aggregate_evaluation(evaluation, full_report):
    """Return fixed-prior reference and exploratory crossfit summaries separately."""
    result = {key: value for key, value in evaluation.items() if key.endswith('_sha256') and DIGEST.fullmatch(str(value))}
    result.update(status=EVALUATION_STATUS, model_scope=MODEL_SCOPE,
                  validation_protocol=validation_protocol(full_report),
                  full_five_fold_cv_completed=True, fusion_method='level2_crossfit_other_four_outer_folds',
                  strict_nested_fusion_completed=False, nested_fusion_completed=False,
                  reference_ablation='fixed_prior', exploratory_ablation='level2_crossfit')
    result['candidate_contrasts'] = {}
    metric = lambda value: {key: value[key] for key in ('molecules', 'mrr_at_25')}
    for contrast in ('original', 'expanded'):
        ablations = full_report['candidate_contrasts'][contrast]['ablations']
        result['candidate_contrasts'][contrast] = {}
        for name in ABLATIONS:
            value = ablations[name]
            result['candidate_contrasts'][contrast][name] = {
                'overall': metric(value['overall']), 'natural_products': metric(value['natural_products']),
                'by_class': {key: metric(value['by_class'][key]) for key in ('1','2','3')},
                'by_fold': {str(fold): metric(value['by_fold'][str(fold)]) for fold in range(5)}}
    result['formula_recall'] = {key: evaluation['formula_recall'][key] for key in ('molecules','top_1','top_5','top_10')}
    result['checkpoint_contexts'] = [{key: value[key] for key in
        ('outer_fold','query_fold','retriever_checkpoint_sha256','formula_checkpoint_sha256')}
        for value in evaluation['checkpoint_contexts']]
    result['per_query_structural_truths_returned'] = False
    return result


def verify_offline400(root, application_path, guard_path, bundle_manifest_path, submission_path):
    application, guard = read_json(application_path), read_json(guard_path)
    bundle_sha = sha256(bundle_manifest_path)
    test_sha = sha256(root / 'raw/test.parquet')
    if (application.get('status') != 'STAGE3_OFFLINE_INFERENCE_COMPLETED' or application.get('test_molecules') != 400
            or not require_ten_checks(application.get('submission_validation', {}))
            or application.get('kaggle_submitted') is not False
            or application.get('bundle_verification', {}).get('bundle_manifest_sha256') != bundle_sha
            or application['bundle_verification'].get('verified') is not True
            or application.get('production_cv_blacklist_loaded') is not False
            or application.get('python_socket_network_blocked') is not True
            or application.get('execution_environment', {}).get('python_target_executed') != '3.13'
            or application.get('model_scope') != MODEL_SCOPE or application.get('inference_device') != 'cuda'
            or application['execution_environment'].get('cpu_only_torch') is not False
            or application['execution_environment'].get('cuda_available') is not True
            or application['execution_environment'].get('torch_provider') != 'system_cuda'
            or application['execution_environment'].get('system_cuda_torch_preserved') is not True
            or application['execution_environment'].get('inference_device') != 'cuda'
            or application['execution_environment'].get('fresh_python_process') is not True
            or any(application['execution_environment'].get('module_origins_verified', {}).get(name) is not True
                   for name in ('numpy','polars','pyarrow','rdkit','numba','llvmlite','PIL','torch'))):
        raise ArchiveRejected('Actual current400 Python3.13 GPU fold-ensemble inference has not passed all ten named assertions')
    if (guard.get('status') != 'ACTUAL_400_OS_OFFLINE_INFERENCE_VERIFIED'
            or guard.get('external_guard_verified') is not True or guard.get('same_process_filter_reverified') is not True
            or guard.get('native_probes_bypass_python_audit_hooks') is not True
            or guard.get('thread_synchronized_filter_load') is not True
            or guard.get('inherited_socket_audit_verified') is not True
            or guard.get('threads_before_filter') != 1
            or guard.get('scientific_modules_loaded_before_filter') != []
            or guard.get('inherited_socket_descriptors') != []
            or guard.get('actual_test_inference_executed') is not True or guard.get('actual_400_assertions_passed') is not True
            or guard.get('model_scope') != MODEL_SCOPE or guard.get('inference_device') != 'cuda'
            or guard.get('system_cuda_torch_preserved') is not True
            or guard.get('actual_test_molecules') != 400 or guard.get('actual_test_spectra') != application.get('test_spectra')
            or not isinstance(application.get('test_spectra'), int) or application['test_spectra'] < 400
            or guard.get('child_exit_code') != 0
            or guard.get('pid') != guard.get('observed_child_pid') or not isinstance(guard.get('pid'), int)
            or not require_ten_checks(guard.get('independent_submission_validation', {}))
            or guard.get('inference_report_sha256') != sha256(application_path)
            or guard.get('actual_test_sha256') != test_sha or guard.get('bundle_manifest_sha256') != bundle_sha
            or guard.get('submission_sha256') != sha256(submission_path)
            or guard.get('entrypoint_sha256') != sha256(bundle_manifest_path.parent / 'src/inference/stage3_bundle.py')
            or not isinstance(guard.get('whole_fresh_process_wall_seconds'), (int, float))
            or not 0 < guard['whole_fresh_process_wall_seconds'] < 9 * 3600
            or guard.get('kaggle_submitted') is not False):
        raise ArchiveRejected('The complete actual400 OS guard/hash/CSV replay proof is missing or unrelated')
    summary = {'application_report_sha256': sha256(application_path), 'guard_report_sha256': sha256(guard_path),
        'actual_test_sha256': test_sha, 'submission_sha256': guard['submission_sha256'], 'bundle_manifest_sha256': bundle_sha,
        'test_molecules': 400, 'test_spectra': application.get('test_spectra'),
        'application_elapsed_seconds': application.get('elapsed_seconds'),
        'whole_fresh_process_wall_seconds': guard['whole_fresh_process_wall_seconds'],
        'submission_validation': validation_summary(application['submission_validation']),
        'independent_submission_validation': validation_summary(guard['independent_submission_validation']),
        'os_guard_verified': True, 'same_process_filter_reverified': True,
        'application_network_isolation_verified': application.get('network_isolation_verified'),
        'guard_status': guard['status'], 'fresh_python313_cuda': True, 'model_scope': MODEL_SCOPE,
        'inference_device': 'cuda', 'system_cuda_torch_preserved': True, 'kaggle_submitted': False}
    return application, summary


def manifest_summary(source):
    result = public_projection(source)
    files = source.get('files', {})
    entries = ([{'name': name, **value} for name, value in files.items()] if isinstance(files, dict)
               else files if isinstance(files, list) else [])
    result['file_commitments'] = []
    for item in entries:
        name = item.get('name', '')
        size = item.get('bytes', item.get('size_bytes'))
        if (re.fullmatch(r'[A-Za-z0-9_.-]{1,120}', name) and DIGEST.fullmatch(str(item.get('sha256', '')))
                and type(size) is int and size >= 0):
            result['file_commitments'].append({'name': name, 'sha256': item['sha256'], 'bytes': size})
    if isinstance(source.get('embeddings'), dict):
        embedding = source['embeddings']
        result['embeddings'] = public_projection(embedding)
        if (isinstance(embedding.get('shape'), list) and len(embedding['shape']) == 2
                and all(type(n) is int and n > 0 for n in embedding['shape'])):
            result['embeddings']['shape'] = embedding['shape']
        if embedding.get('dtype') == 'float16': result['embeddings']['dtype'] = 'float16'
    return result


def release_fold_bindings(bundle):
    value = read_json(bundle / 'model_provenance.json')
    rows = value.get('folds', [])
    if (value.get('model_scope') != MODEL_SCOPE or len(rows) != 5
            or {row.get('fold') for row in rows} != set(range(5))):
        raise ArchiveRejected('Release requires five actual fold-ensemble provenance entries')
    return {row['fold']: row for row in rows}


def verify_current_inputs(root, evaluation, by_model, bundle, preserved_catalog):
    for key, path in [('raw_train_sha256', root / 'raw/train.parquet'),
                      ('metadata_sha256', root / 'processed/clean_train_meta.parquet')]:
        if sha256(path) != evaluation[key]: raise ArchiveRejected('Current training inputs differ from the evaluated model run')
    observed = root / 'stage3/observed_cache/manifest.json'
    cache_sha = sha256(observed)
    if read_json(observed).get('raw_sha256') != evaluation['raw_train_sha256']:
        raise ArchiveRejected('Current observed cache differs from actual raw training input')
    for model in by_model.values():
        if model['bound'].get('observed_cache_manifest_sha256') != cache_sha:
            raise ArchiveRejected('A trained model belongs to a different observed-cache generation')
    for path in (root / 'identity_cache/manifest.json', root / 'mechanical_graph_cache/prebuild_manifest.json'):
        if read_json(path).get('metadata_sha256') != evaluation['metadata_sha256']:
            raise ArchiveRejected('Mechanical cache metadata binding differs from this run')
    if sha256(root / 'stage2/index/manifest.json') != evaluation['stage2_index_manifest_sha256']:
        raise ArchiveRejected('Current Stage2 reference index differs from the evaluated index')
    if sha256(preserved_catalog) != evaluation['candidate_db_manifest_sha256_at_cv']:
        raise ArchiveRejected('Preserved candidate CV manifest differs from the evaluated library')
    historical, current = read_json(preserved_catalog), read_json(root / 'candidate_db/manifest.json')
    before = {name: value for name, value in historical.get('files', {}).items() if name != 'embeddings.npy'}
    after = {name: value for name, value in current.get('files', {}).items() if name != 'embeddings.npy'}
    rows = current.get('rows')
    if (not before or before != after or type(rows) is not int or rows < 1
            or historical.get('rows') != rows or current.get('development_record_limit') is not None
            or sha256(root / 'candidate_db/manifest.json') != sha256(bundle / 'catalog/manifest.json')):
        raise ArchiveRejected('Deployment catalogue is unrelated to the preserved CV catalogue')
    key_record = inventory(root, root / 'candidate_db/keys.npy', 'private_candidate_keys_hash_only')
    if key_record['sha256'] != current.get('files', {}).get('keys.npy', {}).get('sha256'):
        raise ArchiveRejected('Actual candidate row keys differ from the frozen catalogue')
    manifest_path = bundle / 'fold_embeddings/fold_embeddings_manifest.json'
    embedding = read_json(manifest_path)
    entries = embedding.get('folds', [])
    if (embedding.get('format') != 'casmi26-fold-ensemble-catalogue-embeddings-v1'
            or embedding.get('purpose') != 'test_deployment_only' or embedding.get('cv_use_allowed') is not False
            or embedding.get('fusion') != 'mean_scores' or embedding.get('rows') != rows
            or embedding.get('shape') != [rows, 256] or embedding.get('dtype') != 'float16'
            or embedding.get('normalized') is not True
            or embedding.get('candidate_db_cv_manifest_sha256') != sha256(preserved_catalog)
            or embedding.get('row_keys_sha256') != key_record['sha256']
            or len(entries) != 5 or {row.get('fold') for row in entries} != set(range(5))):
        raise ArchiveRejected('Five-fold deployment embeddings lack their original catalogue/data binding')
    sources = [key_record, inventory(root, manifest_path, 'fold_embedding_manifest_hash_only')]
    embedding_root = manifest_path.parent
    for item in entries:
        actual = by_model[('retriever', (item['fold'],))]
        if (item.get('checkpoint_sha256') != actual['weight']['sha256']
                or item.get('training_audit_sha256') != actual['bound']['training_audit_sha256']
                or item.get('shape') != [rows,256] or item.get('dtype') != 'float16'
                or item.get('normalized') is not True or item.get('row_keys_sha256') != embedding['row_keys_sha256']
                or any(item.get('training_provenance', {}).get(key) != actual['bound'].get(key) for key in
                       ('excluded_training_folds','training_audit_sha256','metadata_sha256','raw_train_sha256',
                        'train_indices_sha256','observed_cache_manifest_sha256'))):
            raise ArchiveRejected('Deployment embedding uses a different actual fold molecular tower')
        relative = PurePosixPath(str(item.get('path','')))
        if relative.is_absolute() or '..' in relative.parts:
            raise ArchiveRejected('Unsafe fold-embedding artifact path')
        record = inventory(root, embedding_root / relative, 'private_fold_embedding_hash_only')
        if record['sha256'] != item.get('sha256') or record['bytes'] != item.get('size_bytes'):
            raise ArchiveRejected('Actual fold-embedding payload differs from its manifest')
        sources.append(record)
    fingerprint = embedding.get('mechanical_fingerprints', {})
    relative = PurePosixPath(str(fingerprint.get('path','')))
    if (relative.is_absolute() or '..' in relative.parts or fingerprint.get('shape') != [rows,533]
            or fingerprint.get('dtype') != 'uint8' or fingerprint.get('bitorder') != 'little' or fingerprint.get('bits') != 4263):
        raise ArchiveRejected('Mechanical fingerprint deployment artifact has an invalid schema')
    record = inventory(root, embedding_root / relative, 'private_mechanical_fingerprints_hash_only')
    if record['sha256'] != fingerprint.get('sha256') or record['bytes'] != fingerprint.get('size_bytes'):
        raise ArchiveRejected('Mechanical fingerprint deployment payload differs from its manifest')
    sources.append(record)
    return sources


def verify_release_zip(path, bundle_manifest_path, record):
    wrapper_path = path.parent / 'stage3_runtime_archive.json'
    wrapper, bundle = read_json(wrapper_path), read_json(bundle_manifest_path)
    if (bundle.get('format') != 'casmi26-stage3-offline-v1' or bundle.get('status') != 'STAGE3_BUNDLE_PREPARED'
            or bundle.get('model_scope') != MODEL_SCOPE or bundle.get('torch_provider') != 'system_cuda'
            or bundle.get('cuda_required') is not True
            or wrapper.get('format') != 'casmi26-stage3-upload-v1'
            or wrapper.get('archive') != path.name or wrapper.get('sha256') != record['sha256']
            or wrapper.get('size_bytes') != record['bytes']
            or wrapper.get('bundle_manifest_sha256') != sha256(bundle_manifest_path)):
        raise ArchiveRejected('Private release archive is not bound to the actual offline bundle')
    expected = {item['path']: item['size_bytes'] for item in bundle['files']}
    expected['stage3_bundle_manifest.json'] = bundle_manifest_path.stat().st_size
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if (len(entries) != len(expected) or {entry.filename for entry in entries} != set(expected)
                or sum(entry.file_size for entry in entries) != wrapper.get('uncompressed_bytes')):
            raise ArchiveRejected('Private release ZIP inventory differs from its verified wrapper')
        if hashlib.sha256(archive.read('stage3_bundle_manifest.json')).hexdigest() != sha256(bundle_manifest_path):
            raise ArchiveRejected('ZIP contains a stale or unrelated embedded bundle manifest')
        for entry in entries:
            if (entry.is_dir() or entry.file_size != expected[entry.filename]
                    or PurePosixPath(entry.filename).is_absolute() or '..' in PurePosixPath(entry.filename).parts
                    or ((entry.external_attr >> 16) & 0o170000) == 0o120000):
                raise ArchiveRejected('Unsafe private release ZIP member')
    return wrapper_path


def _checked_log_path(root, path):
    """Reject links in every source component, including directory ancestors."""
    root, path = Path(root).resolve(), Path(path)
    if not path.is_absolute():
        path = root / path
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        raise ArchiveRejected('Source log path escapes the selected persistent run root') from None
    if '..' in parts:
        raise ArchiveRejected('Source log path escapes the selected persistent run root')
    current = root
    for part in parts:
        current = current / part
        if current.is_symlink():
            raise ArchiveRejected('Source log directories and files must not be symlinks')
    if not path.resolve().is_relative_to(root):
        raise ArchiveRejected('Source log path escapes the selected persistent run root')
    return path


def source_logs(root, log_root=None, *, max_entries=None, max_depth=None, max_logs=None):
    """Find nested log files without following links or silently skipping limits."""
    root = Path(root).resolve()
    base = _checked_log_path(root, log_root if log_root is not None else root / 'runtime/session')
    limits = (MAX_LOG_SCAN_ENTRIES if max_entries is None else max_entries,
              MAX_LOG_SCAN_DEPTH if max_depth is None else max_depth,
              MAX_SOURCE_LOGS if max_logs is None else max_logs)
    max_entries, max_depth, max_logs = limits
    if (any(type(value) is not int for value in limits) or max_entries < 1
            or max_depth < 0 or max_logs < 1):
        raise ArchiveRejected('Invalid bounded source-log traversal policy')
    if not base.exists():
        return []
    if not base.is_dir():
        raise ArchiveRejected('Source log root must be a directory')
    pending, found, visited = [(base, 0)], [], 0
    while pending:
        directory, depth = pending.pop()
        _checked_log_path(root, directory)
        with os.scandir(directory) as entries:
            children = []
            for entry in entries:
                visited += 1
                if visited > max_entries:
                    raise ArchiveRejected('Source log traversal entry limit exceeded')
                path = _checked_log_path(root, Path(entry.path))
                mode = entry.stat(follow_symlinks=False).st_mode
                if stat.S_ISLNK(mode):
                    raise ArchiveRejected('Source log directories and files must not be symlinks')
                if stat.S_ISDIR(mode):
                    if depth >= max_depth:
                        raise ArchiveRejected('Source log traversal depth limit exceeded')
                    children.append((path, depth + 1))
                elif stat.S_ISREG(mode):
                    if path.suffix == '.log':
                        found.append(path)
                        if len(found) > max_logs:
                            raise ArchiveRejected('Source log count limit exceeded')
                else:
                    raise ArchiveRejected('Source log traversal encountered a nonregular file')
            pending.extend(sorted(children, key=lambda item: item[0].as_posix(), reverse=True))
    return sorted(found, key=lambda path: path.relative_to(root).as_posix())


def _bounded_log_lines(handle, snapshot_bytes, digest):
    """Yield one bounded logical line (or None) while hashing the entire snapshot."""
    remaining = snapshot_bytes
    while remaining:
        line, oversized = bytearray(), False
        while remaining:
            chunk = handle.readline(min(MAX_LOG_LINE_BYTES + 1, remaining))
            if not chunk:
                raise ArchiveRejected('Source log was truncated during its snapshot')
            remaining -= len(chunk)
            digest.update(chunk)
            if not oversized:
                if len(line) + len(chunk) > MAX_LOG_LINE_BYTES:
                    line.clear()
                    oversized = True
                else:
                    line.extend(chunk)
            if chunk.endswith(b'\n'):
                break
        yield None if oversized else bytes(line)


def progress_log(root, source, target, *, max_records=4000):
    """Snapshot nested logs; retain numeric progress with bounded line memory."""
    if type(max_records) is not int or max_records < 1:
        raise ArchiveRejected('Invalid progress-record limit')
    root, source = Path(root).resolve(), _checked_log_path(root, source)
    descriptor = os.open(source, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
    records, omitted, lines = deque(maxlen=max_records), 0, 0
    digest = hashlib.sha256()
    with os.fdopen(descriptor, 'rb') as handle:
        status = os.fstat(handle.fileno())
        if not stat.S_ISREG(status.st_mode):
            raise ArchiveRejected('Source log must be a regular file')
        snapshot_bytes = status.st_size
        for content in _bounded_log_lines(handle, snapshot_bytes, digest):
            lines += 1
            if content is None:
                omitted += 1
                continue
            try:
                value = json.loads(redact_sensitive(content.decode('utf-8', errors='replace')))
                safe = public_projection(value)
            except (ValueError, RecursionError):
                omitted += 1
                continue
            if not safe:
                omitted += 1
                continue
            records.append({'source_line': lines, 'progress': safe})
        grew = os.fstat(handle.fileno()).st_size > snapshot_bytes
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('w') as handle:
        for record in records:
            reject_private_fields(record)
            handle.write(json.dumps(record, allow_nan=False) + '\n')
    return {'path': safe_relative(root, source), 'role': 'private_log_projected',
            'sha256': digest.hexdigest(), 'bytes': snapshot_bytes,
            'lines': lines, 'retained_records': len(records),
            'omitted_freeform_or_private_lines': omitted, 'max_retained_records': max_records,
            'snapshot_at_utc': datetime.now(timezone.utc).isoformat(),
            'source_log_may_grow': grew or source.name == 'archive-final.log'}


def hardware_facts():
    result = {'system': platform.system(), 'machine': platform.machine(), 'cpu_count': os.cpu_count(),
              'python': '.'.join(map(str, sys.version_info[:3])), 'gpu_query_succeeded': False}
    try:
        probe = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'],
                               capture_output=True, text=True, timeout=10)
        result['gpu_query_exit_code'] = probe.returncode
        if probe.returncode == 0:
            devices = []
            for row in csv.reader(probe.stdout.splitlines()):
                if len(row) != 3: raise ValueError('Unexpected hardware response')
                name, memory, driver = [value.strip() for value in row]
                if not re.fullmatch(r'[A-Za-z0-9 ._-]{1,128}', name) or not re.fullmatch(r'[0-9.]+', driver):
                    raise ValueError('Unexpected hardware response')
                devices.append({'name': name, 'memory_mib': int(memory.removesuffix('MiB').strip()), 'driver': driver})
            result.update(gpu_query_succeeded=True, devices=devices)
    except Exception as error:
        result['hardware_probe_error_class'] = type(error).__name__
    return result


def _tar_files(staging, target):
    files = sorted(path for path in staging.rglob('*') if path.is_file())
    with target.open('wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', filename='', mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode='w') as archive:
            for path in files:
                content = path.read_bytes()
                entry = tarfile.TarInfo(path.relative_to(staging).as_posix())
                entry.size, entry.mode, entry.mtime = len(content), 0o600, 0
                archive.addfile(entry, io.BytesIO(content))


class _HashWriter:
    def __init__(self): self.digest, self.length = hashlib.sha256(), 0
    def write(self, content): self.digest.update(content); self.length += len(content); return len(content)
    def tell(self): return self.length
    def flush(self): pass


@contextmanager
def expanded_public_tar(path, limit):
    """Bound a single gzip member before tar parsing, including hidden headers."""
    with Path(path).open('rb') as source, tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024) as expanded:
        header = source.read(10)
        if len(header) != 10 or header[:3] != b'\x1f\x8b\x08' or header[3] != 0:
            raise ArchiveRejected('Unexpected gzip metadata in the public return')
        source.seek(0)
        decoder, total, hashed = zlib.decompressobj(16 + zlib.MAX_WBITS), 0, hashlib.sha256()
        for compressed in iter(lambda: source.read(64 * 1024), b''):
            pending = compressed
            while pending:
                block = decoder.decompress(pending, min(4 * 1024 * 1024, limit - total + 1))
                pending = decoder.unconsumed_tail
                total += len(block)
                if total > limit or decoder.unused_data:
                    raise ArchiveRejected('Return exceeds its expanded budget or has trailing gzip members')
                expanded.write(block); hashed.update(block)
        if not decoder.eof: raise ArchiveRejected('Truncated compressed return')
        expanded.seek(0)
        yield expanded, hashed.hexdigest()


def validate_returned_archive(path, manifest, *, expected_run_id=None, expected_nonce=None):
    if (manifest.get('format') != FORMAT or manifest.get('status') != 'STAGE3_ARCHIVE_COMPLETED'
            or manifest.get('actual_training_checkpoints') != 30 or manifest.get('production_checkpoints') != 0
            or manifest.get('deployment_checkpoints') != 10 or manifest.get('unused_historical_checkpoints') != 20
            or manifest.get('model_scope') != MODEL_SCOPE or manifest.get('strict_nested_fusion_completed') is not False
            or manifest.get('actual_400_offline_verified') is not True
            or (expected_run_id is not None and manifest.get('run_id') != expected_run_id)
            or (expected_nonce is not None and manifest.get('receipt_nonce') != expected_nonce)):
        raise ArchiveRejected('Return manifest is incomplete or does not belong to the requested run')
    validate_approved_scale(manifest.get('candidate_scale_user_approved'))
    allowed_manifest = {'format', 'status', 'run_id', 'receipt_nonce', 'created_at_utc', 'actual_training_checkpoints',
        'production_checkpoints', 'actual_400_offline_verified', 'files', 'archive', 'private_structural_data_returned',
        'checkpoint_bytes_returned', 'shutdown_performed', 'deployment_checkpoints', 'unused_historical_checkpoints',
        'model_scope', 'strict_nested_fusion_completed', 'candidate_scale_user_approved'}
    if (set(manifest) - allowed_manifest or manifest.get('private_structural_data_returned') is not False
            or manifest.get('checkpoint_bytes_returned') is not False or manifest.get('shutdown_performed') is not False):
        raise ArchiveRejected('Unexpected return-manifest fields or private/power claims')
    artifact = manifest.get('archive', {})
    if (Path(artifact.get('name', '')).name != artifact.get('name') or not artifact.get('name', '').endswith('.tar.gz')
            or not DIGEST.fullmatch(str(artifact.get('sha256', ''))) or not 0 < artifact.get('bytes', 0) < MAX_ARCHIVE_BYTES
            or Path(path).stat().st_size != artifact['bytes'] or sha256(path) != artifact['sha256']):
        raise ArchiveRejected('Returned archive checksum/size/name is invalid')
    entries = manifest.get('files', [])
    for entry in entries:
        name = PurePosixPath(str(entry.get('path', '')))
        if (set(entry) != {'path', 'bytes', 'sha256'} or type(entry.get('bytes')) is not int
                or not 0 <= entry['bytes'] <= MAX_EXPANDED_BYTES
                or not DIGEST.fullmatch(str(entry.get('sha256', ''))) or name.is_absolute()
                or '..' in name.parts or name.as_posix() != entry['path']
                or name.suffix not in {'.json', '.jsonl', '.csv'}):
            raise ArchiveRejected('Unsafe return inventory entry')
    expected = {entry['path']: entry for entry in entries}
    if len(expected) != len(entries) or sum(entry['bytes'] for entry in entries) > MAX_EXPANDED_BYTES:
        raise ArchiveRejected('Unsafe return inventory size or duplicate paths')
    mandatory = {'run_inventory.json', 'payload_manifest.json', 'reports/evaluation_aggregate.json',
        'reports/offline400_aggregate.json', 'reports/stage2_restore_summary.json', 'reports/hardware.json',
        'reports/oof_recomputed_metrics.json'}
    context_names = ['fold_' + str(i) for i in range(5)] + ['pair_' + str(a) + '_' + str(b)
        for a in range(5) for b in range(a + 1, 5)]
    mandatory |= {'training/' + context + '_' + kind + '.json' for context in context_names for kind in ('retriever','formula')}
    mandatory |= {'oof_metrics/' + contrast + '_' + ablation + '.csv' for contrast in ('original','expanded')
        for ablation in ABLATIONS}
    if not mandatory <= set(expected): raise ArchiveRejected('Return is missing mandatory public evidence payloads')
    seen, json_payloads = set(), {}
    expanded_limit = MAX_EXPANDED_BYTES + len(entries) * 1024 + 10240
    canonical = _HashWriter()
    with expanded_public_tar(path, expanded_limit) as (expanded, expanded_sha), \
            tarfile.open(fileobj=expanded, mode='r:') as archive, tarfile.open(fileobj=canonical, mode='w') as rebuilt:
        for member in archive:
            relative = PurePosixPath(member.name)
            if (member.type not in {tarfile.REGTYPE, tarfile.AREGTYPE} or member.pax_headers
                    or archive.pax_headers or relative.is_absolute() or '..' in relative.parts or member.name in seen
                    or member.name not in expected or relative.suffix not in {'.json', '.jsonl', '.csv'}
                    or member.size != expected[member.name]['bytes']):
                raise ArchiveRejected('Return archive contains an unsafe or unlisted payload')
            content = archive.extractfile(member).read()
            if hashlib.sha256(content).hexdigest() != expected[member.name]['sha256']:
                raise ArchiveRejected('Return payload checksum mismatch')
            if relative.suffix == '.json':
                value = json.loads(content)
                reject_private_fields(value)
                if member.name in mandatory: json_payloads[member.name] = value
            elif relative.suffix == '.jsonl':
                for line in content.splitlines(): reject_private_fields(json.loads(line))
            else:
                reader = csv.DictReader(io.StringIO(content.decode()))
                if tuple(reader.fieldnames or ()) != OOF_COLUMNS:
                    raise ArchiveRejected('Unexpected public OOF metric columns')
                count, ids, per_fold, natural = 0, set(), dict.fromkeys(range(5), 0), 0
                for row in reader:
                    if (set(row) != set(OOF_COLUMNS) or not DIGEST.fullmatch(row['query_id_hash'])
                            or row['fold'] not in {'0','1','2','3','4'} or row['novelty_class'] not in {'1','2','3'}
                            or row['is_natural_product_example'] not in {'True','False'}):
                        raise ArchiveRejected('Raw identifier or invalid annotation in public OOF metrics')
                    try:
                        rank = None if row['rank'] == '' else int(row['rank'])
                        reciprocal = float(row['rr'])
                    except ValueError:
                        raise ArchiveRejected('Non-numeric public ranking annotation') from None
                    if ((rank is not None and not 1 <= rank <= 25) or not math.isfinite(reciprocal)
                            or not math.isclose(reciprocal, 0. if rank is None else 1. / rank, abs_tol=1e-12)):
                        raise ArchiveRejected('Inconsistent public reciprocal rank')
                    if row['query_id_hash'] in ids: raise ArchiveRejected('Duplicate public query pseudonym')
                    ids.add(row['query_id_hash']); count += 1; per_fold[int(row['fold'])] += 1
                    natural += row['is_natural_product_example'] == 'True'
                if count != 1250 or natural != 250 or set(per_fold.values()) != {250}:
                    raise ArchiveRejected('Returned OOF metrics are incomplete')
            entry = tarfile.TarInfo(member.name)
            entry.size, entry.mode, entry.mtime = len(content), 0o600, 0
            rebuilt.addfile(entry, io.BytesIO(content))
            seen.add(member.name)
        if archive.pax_headers: raise ArchiveRejected('Unexpected global tar metadata')
    if canonical.digest.hexdigest() != expanded_sha:
        raise ArchiveRejected('Public tar headers or trailing bytes are not canonical')
    if seen != set(expected):
        raise ArchiveRejected('Return archive is missing an inventoried payload')
    run = json_payloads['run_inventory.json']
    if (run.get('run_id') != manifest['run_id'] or run.get('actual_training_checkpoints') != 30
            or run.get('production_checkpoints') != 0 or len(run.get('checkpoints', [])) != 30
            or run.get('deployment_checkpoints') != 10 or run.get('unused_historical_checkpoints') != 20
            or run.get('model_scope') != MODEL_SCOPE or run.get('strict_nested_fusion_completed') is not False
            or sum(row.get('used_for_deployment') is True for row in run.get('checkpoints', [])) != 10
            or sum(row.get('used_for_deployment') is False for row in run.get('checkpoints', [])) != 20
            or run.get('actual_400_offline_verified') is not True or run.get('structural_truths_included') is not False
            or run.get('checkpoint_bytes_included') is not False or run.get('shutdown_performed') is not False):
        raise ArchiveRejected('Public run inventory is incomplete or belongs to another run')
    if run.get('candidate_scale_user_approved') != manifest['candidate_scale_user_approved']:
        raise ArchiveRejected('Public inventory uses a different approved measured candidate catalogue')
    evaluation = json_payloads['reports/evaluation_aggregate.json']
    validation_protocol(evaluation)
    if evaluation.get('model_scope') != MODEL_SCOPE:
        raise ArchiveRejected('Public evaluation was relabelled to a different deployment protocol')
    inner = json_payloads['payload_manifest.json']
    if inner.get('run_id') != manifest['run_id'] or inner.get('files') != [entry for entry in entries if entry['path'] != 'payload_manifest.json']:
        raise ArchiveRejected('Inner public payload inventory differs from the return manifest')
    offline = json_payloads['reports/offline400_aggregate.json']
    if (offline.get('test_molecules') != 400 or offline.get('os_guard_verified') is not True
            or offline.get('fresh_python313_cuda') is not True or offline.get('inference_device') != 'cuda'
            or offline.get('model_scope') != MODEL_SCOPE or offline.get('system_cuda_torch_preserved') is not True
            or not require_ten_checks(offline.get('submission_validation', {}))):
        raise ArchiveRejected('Public actual400 proof is incomplete')
    return {'verified': True, 'files': len(seen), 'sha256': artifact['sha256'], 'bytes': artifact['bytes']}


def archive_run(root, output, *, run_id, receipt_nonce, models_root=None, cv_report=None, formula_report=None,
                application_report=None, guard_proof=None, release_bundle=None, release_archive=None, candidate_cv_manifest=None):
    root, output = Path(root).resolve(), Path(output).resolve()
    if (not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', run_id)
            or not re.fullmatch(r'[0-9a-f]{32,64}', receipt_nonce)):
        raise ArchiveRejected('Archive requires a safe run identifier and a fresh hexadecimal receipt nonce')
    if not output.is_relative_to(root) or output == root:
        raise ArchiveRejected('Return artifacts must stay in a separate persistent run output directory')
    if (output / 'archive_manifest.json').exists():
        raise ArchiveRejected('Use a new final archive output directory')
    models = Path(models_root) if models_root else root / 'stage3/models'
    cv_path = Path(cv_report) if cv_report else root / 'stage3/oof/stage3_oof_results.json'
    formula_path = Path(formula_report) if formula_report else root / 'stage3/formula_cv/five_fold_formula_recall.json'
    app_path = Path(application_report) if application_report else root / 'release/stage3_offline_inference_report.json'
    guard_path = Path(guard_proof) if guard_proof else root / 'release/stage3_offline_guard_proof.json'
    bundle = Path(release_bundle) if release_bundle else root / 'release/stage3_bundle'
    zip_path = Path(release_archive) if release_archive else root / 'release/stage3_attachment/casmi26-stage3-runtime.zip'
    output.mkdir(parents=True, exist_ok=True)
    output.chmod(0o700)
    salt_dir = output / '.private'
    if salt_dir.is_symlink(): raise ArchiveRejected('Unsafe private pseudonym directory')
    salt_dir.mkdir(mode=0o700, exist_ok=True)
    salt_dir.chmod(0o700)
    salt_path = salt_dir / 'oof_hmac_key'
    if salt_path.is_symlink(): raise ArchiveRejected('Unsafe private pseudonym key')
    if not salt_path.exists():
        descriptor = os.open(salt_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, 'wb') as handle: handle.write(secrets.token_bytes(32))
    salt_path.chmod(0o600)
    salt = salt_path.read_bytes()
    if len(salt) != 32: raise ArchiveRejected('Private per-archive OOF pseudonym key is invalid')
    staging = Path(tempfile.mkdtemp(prefix='.public-payload-', dir=output))
    try:
        evaluation = validate_evaluation_reports(cv_path, formula_path)
        full_cv = read_json(cv_path)
        protocol = validation_protocol(full_cv)
        if (len(full_cv.get('checkpoints', [])) != 5
                or {(row.get('outer_fold'), row.get('query_fold')) for row in full_cv['checkpoints']}
                   != {(None, fold) for fold in range(5)}):
            raise ArchiveRejected('Current evaluation must use only five original outer-fold model pairs')
        checkpoints, by_model, sources = collect_training(root, models, sha256(cv_path), staging)
        for context in full_cv['checkpoints']:
            excluded = tuple(sorted({context['query_fold']} | ({context['outer_fold']} if context['outer_fold'] is not None else set())))
            for kind in ('retriever', 'formula'):
                actual = by_model[(kind, excluded)]
                evidence = context[kind]
                if (evidence.get('checkpoint_sha256') != actual['weight']['sha256']
                        or any(evidence.get(key) != actual['bound'].get(key) for key in
                            ('training_audit_sha256', 'train_indices_sha256', 'observed_cache_manifest_sha256'))
                        or any(actual['bound'].get(key) != evaluation[key] for key in ('raw_train_sha256', 'metadata_sha256'))):
                    raise ArchiveRejected('OOF contexts do not use the actual inventoried NN/CF checkpoints')
        preserved = Path(candidate_cv_manifest) if candidate_cv_manifest else root / 'release/candidate_db_cv_manifest.json'
        sources.extend(verify_current_inputs(root, evaluation, by_model, bundle, preserved))
        metrics = pseudonymized_oof(full_cv, staging, salt)
        write_json(staging / 'reports/evaluation_aggregate.json', aggregate_evaluation(evaluation, full_cv))
        write_json(staging / 'reports/oof_recomputed_metrics.json', metrics)
        bundle_manifest = bundle / 'stage3_bundle_manifest.json'
        application, offline = verify_offline400(root, app_path, guard_path, bundle_manifest, root / 'release/submission.csv')
        release_bindings = release_fold_bindings(bundle)
        for fold in range(5):
            for kind in ('retriever', 'formula'):
                actual = by_model[(kind, (fold,))]
                release = release_bindings[fold].get(kind, {})
                if (release.get('checkpoint_sha256') != actual['weight']['sha256']
                        or release.get('excluded_training_folds') != [fold]
                        or release.get('purpose') == 'production_all_clean'
                        or release.get('training_scope') == 'all_clean_release'
                        or any(release.get(key) != actual['bound'].get(key) for key in
                            ('training_audit_sha256', 'train_indices_sha256', 'metadata_sha256', 'raw_train_sha256',
                             'observed_cache_manifest_sha256'))):
                    raise ArchiveRejected('Actual offline release did not use the ten inventoried fold-ensemble models')
        write_json(staging / 'reports/offline400_aggregate.json', offline)
        restore_path = root / 'stage2/stage2_restore_report.json'
        restore = read_json(restore_path)
        if (restore.get('status') not in {'STAGE2_ASSETS_RESTORED', 'STAGE2_BASELINE_REPRODUCED'}
                or restore.get('full_frozen_inputs_verified') is not True
                or restore.get('index_payloads_identical_to_historical') is not True
                or restore.get('index_manifest_sha256') != evaluation['stage2_index_manifest_sha256']
                or restore.get('fold_configs_sha256') != sha256(root / 'stage2/fold_configs.json')):
            raise ArchiveRejected('Stage2 frozen reference assets were not actually restored')
        write_json(staging / 'reports/stage2_restore_summary.json', {
            'status': restore['status'], 'full_frozen_inputs_verified': True, 'index_payloads_identical_to_historical': True,
            'baseline_verified': restore.get('baseline_verified') is True, **public_projection(restore)})
        manifests = [root / 'stage3/observed_cache/manifest.json', root / 'identity_cache/manifest.json',
                     root / 'mechanical_graph_cache/prebuild_manifest.json', root / 'candidate_db/manifest.json',
                     root / 'stage2/index/manifest.json', bundle_manifest, preserved]
        for ordinal, path in enumerate(manifests):
            source = read_json(path)
            sources.append(inventory(root, path, 'cache_or_release_manifest_projected'))
            write_json(staging / 'cache_manifests' / ('manifest_' + str(ordinal) + '.json'), manifest_summary(source))
        zip_record = inventory(root, zip_path, 'private_release_zip_hash_only')
        wrapper_path = verify_release_zip(zip_path, bundle_manifest, zip_record)
        sources.extend([inventory(root, wrapper_path, 'private_release_wrapper_hash_only'), inventory(root, cv_path, 'private_full_oof_projected'), inventory(root, formula_path, 'formula_aggregate_projected'),
                        inventory(root, app_path, 'actual400_application_projected'), inventory(root, guard_path, 'actual400_guard_projected'),
                        inventory(root, restore_path, 'stage2_restore_projected'), zip_record])
        logs = []
        for ordinal, source in enumerate(source_logs(root)):
            logs.append(progress_log(root, source, staging / 'logs' / ('progress_' + str(ordinal) + '.jsonl')))
        write_json(staging / 'reports/hardware.json', hardware_facts())
        candidate_rows = read_json(preserved).get('rows')
        if full_cv.get('candidate_db_rows') != candidate_rows:
            raise ArchiveRejected('Reported candidate scale differs from the actual frozen evaluated catalogue')
        scale = {'user_explicitly_accepted_4_23m_scale': True, 'actual_candidate_rows': candidate_rows,
                 'ten_million_target_superseded': True, 'candidate_db_cv_manifest_sha256': sha256(preserved)}
        validate_approved_scale(scale)
        run = {'run_id': run_id, 'actual_training_checkpoints': 30, 'production_checkpoints': 0,
            'deployment_checkpoints': 10, 'unused_historical_checkpoints': 20, 'model_scope': MODEL_SCOPE,
            'strict_nested_fusion_completed': False, 'validation_protocol': protocol, 'candidate_scale_user_approved': scale,
            'checkpoints': checkpoints, 'evidence_sources': sources, 'logs': logs,
            'release_archive': zip_record, 'actual_400_offline_verified': True, 'kaggle_submitted': False,
            'oof_id_policy': 'Per-archive keyed HMAC pseudonyms; private key remains on remote data disk',
            'oof_annotations_included': ['fold', 'novelty_class', 'natural_product_flag', 'rank', 'reciprocal_rank'],
            'structural_truths_included': False, 'checkpoint_bytes_included': False, 'shutdown_performed': False}
        write_json(staging / 'run_inventory.json', run)
        payload_files = [{'path': path.relative_to(staging).as_posix(), 'bytes': path.stat().st_size, 'sha256': sha256(path)}
                         for path in sorted(staging.rglob('*')) if path.is_file()]
        write_json(staging / 'payload_manifest.json', {'run_id': run_id, 'files': payload_files})
        payload_files.append({'path': 'payload_manifest.json', 'bytes': (staging / 'payload_manifest.json').stat().st_size,
                              'sha256': sha256(staging / 'payload_manifest.json')})
        if sum(item['bytes'] for item in payload_files) > MAX_EXPANDED_BYTES:
            raise ArchiveRejected('Public evidence exceeds the bounded expanded-size budget')
        archive_path = output / 'stage3-public-evidence.tar.gz'
        pending_archive = output / '.stage3-public-evidence.pending.tar.gz'
        if pending_archive.is_symlink(): raise ArchiveRejected('Unsafe pending archive path')
        _tar_files(staging, pending_archive)
        pending_archive.replace(archive_path)
        if archive_path.stat().st_size >= MAX_ARCHIVE_BYTES:
            archive_path.unlink(); raise ArchiveRejected('Public evidence exceeds the20MiB archive limit')
        manifest = {'format': FORMAT, 'status': 'STAGE3_ARCHIVE_COMPLETED', 'run_id': run_id, 'receipt_nonce': receipt_nonce,
            'created_at_utc': datetime.now(timezone.utc).isoformat(), 'actual_training_checkpoints': 30,
            'production_checkpoints': 0, 'deployment_checkpoints': 10, 'unused_historical_checkpoints': 20,
            'model_scope': MODEL_SCOPE, 'strict_nested_fusion_completed': False, 'candidate_scale_user_approved': scale,
            'actual_400_offline_verified': True, 'files': payload_files,
            'archive': {'name': archive_path.name, 'bytes': archive_path.stat().st_size, 'sha256': sha256(archive_path)},
            'private_structural_data_returned': False, 'checkpoint_bytes_returned': False, 'shutdown_performed': False}
        validate_returned_archive(archive_path, manifest, expected_run_id=run_id, expected_nonce=receipt_nonce)
        write_json(output / 'archive_manifest.json', manifest)
        (output / (archive_path.name + '.sha256')).write_text(manifest['archive']['sha256'] + '  ' + archive_path.name + '\n')
        return manifest
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--receipt-nonce', required=True)
    for name in ('models-root', 'cv-report', 'formula-report', 'application-report', 'guard-proof', 'release-bundle', 'release-archive', 'candidate-cv-manifest'):
        parser.add_argument('--' + name, type=Path)
    args = parser.parse_args(argv)
    try:
        result = archive_run(**vars(args))
    except Exception as error:
        print(json.dumps({'status': 'STAGE3_ARCHIVE_REJECTED', 'error_class': type(error).__name__}))
        return 1
    print(json.dumps({'status': result['status'], 'run_id': result['run_id'], 'archive': result['archive'],
                      'checkpoint_payloads_returned': False, 'shutdown_performed': False}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
