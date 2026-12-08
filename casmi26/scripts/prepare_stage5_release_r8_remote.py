#!/usr/bin/env python3
"""Private, Root-executed Stage5 release preparation/build job.

No network, queue, GPU inference, power, submission or Git operation exists in
this helper. Inputs must already be actual completed outputs. The development
package is intentionally distinct from the formal package: native400 and the
independent machine-compliance gate run between them.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

sys.dont_write_bytecode = True
ROOT = Path('/root/autodl-tmp/casmi26')
HEX = re.compile(r'[a-f0-9]{64}')
HASHES = {}
PRIVATE = ('optimizer', 'training_state', 'resume_state', 'ground_truth',
    'query_indices', 'train_indices', 'private_query', 'query_score_cache',
    'query_chemistry_cache', 'rankings.json', 'formula_examples.sqlite', 'credentials')
NATIVE_SOURCES = {
    'scripts/run_stage5_offline_guard.py': 'c0797a240769fc109a38bfaf76e0f45a4e68741fd81abd643484b003bbfee44d',
    'src/inference/stage5_native_offline.py': '8aa4b7fb40f5240b2fb7f4ea14acff02f3fa67fe02086d1e7425dca02115f78f',
}
MASSBANK_FILES = ('massbank_attribution_accepted_pool.jsonl.gz', 'MASSBANK_ATTRIBUTION_NOTICE.md',
    'massbank_attribution_receipt.json', 'massbank_attribution_actual_handoff.json')
HOST_RECEIPTS = {
    '742991': '71273646d924e8b3314a750e6ea8bf3fde65b193eeddeed5755d95400e8f7aac',
    '744338': '189ab954fc4cd1f8bbbd156daff762f08516f2a320e4caac9d54099a09f6d28c',
    '748882': '40c0bbcdbb512fba51101e5549918a5d84bdde3a1371360bbc0aaad643722651',
    '761105': 'a39b22807442c676b62d58d1c448711bb5dd0fa05ddc4c8ca91c324733416574',
    '764288': 'e2c6411e5335fd6886a360d02ede6572d66768a8ca11da0f88178948c9f761d7',
}


class Blocked(ValueError):
    pass


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    path = Path(path)
    if not path.is_file():
        raise Blocked('required_actual_input_missing:' + str(path))
    require(not path.is_symlink(), 'symlink_input_refused')
    value = json.loads(path.read_bytes())
    require(isinstance(value, dict), 'JSON_input_must_be_object')
    return value


def entity(path):
    s = Path(path).stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def sha(path):
    path = Path(path)
    if not path.is_file():
        raise Blocked('required_actual_input_missing:' + str(path))
    require(not path.is_symlink(), 'symlink_input_refused')
    before = entity(path)
    key = (str(path.resolve()), before)
    if key not in HASHES:
        with path.open('rb') as stream:
            HASHES[key] = hashlib.file_digest(stream, 'sha256').hexdigest()
    require(before == entity(path), 'asset_changed_during_actual_SHA')
    return HASHES[key]


def evidence(path):
    path = Path(path)
    return {'path': str(path.resolve()), 'sha256': sha(path), 'size_bytes': path.stat().st_size}


def safe(value):
    require(isinstance(value, str) and value and '\\' not in value, 'safe_POSIX_asset_path_required')
    p = PurePosixPath(value)
    require(not p.is_absolute() and p.as_posix() == value and not any(x in {'.', '..', ''} for x in p.parts),
        'unsafe_relative_asset_path')
    require(not any(word in value.lower() for word in PRIVATE), 'private_training_or_query_asset_refused')
    return p


def absolute(value, base):
    p = Path(value)
    return p if p.is_absolute() else Path(base) / p


def atomic_same(path, value):
    path = Path(path)
    body = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    if path.exists():
        require(not path.is_symlink() and path.read_bytes() == body, 'different_existing_release_preparation_refused')
        return
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    pending = path.with_name(path.name + '.pending-' + str(os.getpid()))
    with pending.open('xb') as stream:
        os.chmod(pending, 0o600); stream.write(body); stream.flush(); os.fsync(stream.fileno())
    try:
        os.link(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def entries(doc):
    files = doc.get('files')
    if isinstance(files, dict):
        return list(files.items())
    require(isinstance(files, list), 'actual_manifest_file_list_required')
    return [(r.get('name', r.get('path')), r) for r in files]


def automatic_source_rows(source):
    """Read the exact builder's literal source closure, not a guessed tree walk."""
    from src.inference.stage4_bundle import _source_allowlist
    tree = ast.parse((source / 'src/inference/stage5_bundle.py').read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'build_stage5_bundle')
    calls = [n for n in ast.walk(function) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        and isinstance(n.func.value, ast.Name) and n.func.value.id == 'names' and n.func.attr == 'update']
    require(len(calls) == 1 and len(calls[0].args) == 1, 'review_new_builder_source_closure_before_release')
    names = set(_source_allowlist(source)) | set(ast.literal_eval(calls[0].args[0]))
    require('src/inference/stage5_membership_ancestry.py' in names, 'new_ancestry_adapter_missing_from_exact_builder_source_closure')
    return [{'path': name, 'role': 'source', 'size_bytes': (source / name).stat().st_size,
        'sha256': sha(source / name)} for name in sorted(names)]


def strict_formal_roster(assets, source, dev, compliance_path):
    """Formal changes may add only actual reviewed proof assets to a measured dev."""
    actual = {r['path']: {k: r[k] for k in ('path', 'role', 'size_bytes', 'sha256')} for r in assets.rows.values()}
    for row in automatic_source_rows(source):
        require(row['path'] not in actual, 'explicit_asset_duplicates_actual_builder_source_closure')
        actual[row['path']] = row
    old = {r['path']: {k: r[k] for k in ('path', 'role', 'size_bytes', 'sha256')} for r in dev['files']}
    for name, row in old.items():
        require(name in actual and actual[name] == row, 'formal_changed_or_removed_measured_dev_asset:' + name)
    for name in set(actual) - set(old):
        require(actual[name]['role'] == 'proof', 'formal_added_unmeasured_scientific_or_dependency_asset:' + name)
    gate = read(compliance_path)
    require(gate.get('subject_dev_manifest_sha256') is not None, 'machine_compliance_gate_missing_actual_dev_binding')
    reviewed = gate.get('audited_assets')
    require(isinstance(reviewed, list), 'machine_compliance_gate_missing_complete_actual_roster')
    gate_path = 'provenance/stage5_compliance_actual.json'
    expected = {r['path']: {k: r[k] for k in ('path', 'role', 'size_bytes', 'sha256')} for r in reviewed}
    canonical_roster = sorted(expected.values(), key=lambda r: r['path'])
    roster_sha = hashlib.sha256(json.dumps(canonical_roster, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    require(gate.get('actual_asset_roster_sha256') == roster_sha, 'machine_compliance_actual_roster_digest_mismatch')
    require(len(expected) == len(reviewed) and expected == {k: r for k, r in actual.items() if k != gate_path},
        'formal_assets_differ_from_independently_audited_dev_plus_supplemental_proofs')
    return actual


class Assets:
    def __init__(self):
        self.rows = {}

    def add(self, source, dest, role, expected=None, size=None, *, actual_hash=True):
        source = Path(source)
        safe(dest)
        if not source.is_file():
            raise Blocked('required_actual_inference_asset_missing:' + str(source))
        require(not source.is_symlink(), 'symlink_asset_refused')
        if role == 'wheel':
            require(not re.match(r'(?:torch|torchvision|torchaudio|nvidia|triton)[-_]', source.name, re.I),
                'system_CUDA_Torch_replacement_wheel_refused')
        if size is not None:
            require(source.stat().st_size == size, 'producer_asset_size_mismatch')
        require(expected is None or isinstance(expected, str) and HEX.fullmatch(expected), 'producer_SHA_required')
        if actual_hash:
            actual = sha(source)
            require(expected is None or actual == expected, 'actual_asset_SHA_mismatch:' + dest)
            expected = actual
        require(expected is not None, 'unhashed_asset_requires_actual_integrity_producer_SHA')
        row = {'source': str(source.resolve()), 'path': dest, 'role': role, 'sha256': expected,
            'size_bytes': source.stat().st_size}
        if dest in self.rows:
            require(self.rows[dest] == row, 'conflicting_duplicate_asset_destination:' + dest)
        self.rows[dest] = row
        return row

    def directory(self, root, prefix, doc, role, *, integrity_rows=None):
        root = Path(root)
        self.add(root / 'manifest.json', prefix + '/manifest.json', 'config')
        for name, info in entries(doc):
            safe(name)
            path = root / name
            expected = info.get('sha256')
            count = info.get('size_bytes', info.get('bytes'))
            require(type(count) is int and count >= 0, 'producer_file_byte_size_required')
            if integrity_rows is not None:
                binding = integrity_rows.get(str(path.resolve()))
                require(binding is not None and binding['sha256'] == expected and binding['size_bytes'] == count,
                    'release_bulk_asset_absent_from_actual_full_integrity_audit')
            self.add(path, prefix + '/' + name, role, expected, count, actual_hash=integrity_rows is None)


def integrity_inputs(path):
    config = read(path)
    receipt_path = Path(path).with_suffix('.receipt.json')
    receipt = read(receipt_path)
    require(receipt.get('status') == 'ACTUAL_RUNTIME_INTEGRITY_INPUTS_AUDITED'
        and receipt.get('actual_full_sha256_of_each_declared_asset_verified') is True
        and receipt.get('runtime_fresh_full_bulk_sha_claimed') is False
        and receipt.get('config') == config, 'real_full_asset_integrity_preparation_receipt_required')
    common = Path(config['root'])
    manifest = common / 'stage5_bundle_manifest.json'
    require(sha(manifest) == config['expected_manifest_sha256'], 'private_integrity_manifest_SHA_changed')
    doc = read(manifest)
    require(doc.get('purpose') == 'private_runtime_integrity_only_not_release'
        and doc.get('full_sha256_per_asset_performed_at_build') is True, 'private_integrity_manifest_scope_invalid')
    rows = {}
    for r in doc['files']:
        p = common / str(safe(r['path']))
        require(p.is_file() and p.stat().st_size == r['size_bytes'], 'integrity_bound_actual_asset_missing_or_resized')
        require(str(p.resolve()) not in rows, 'duplicate_integrity_asset')
        rows[str(p.resolve())] = r
    return rows, {'config': evidence(path), 'receipt': evidence(receipt_path), 'manifest': evidence(manifest)}


def validate_cv(report):
    require(report.get('status') == 'STAGE5_OUTER_FOLD_RANKERS_EVALUATED'
        and report.get('development') is False and report.get('full_five_fold_scored') is True
        and report.get('validation_molecules') == 1250 and report.get('natural_product_molecules') == 250
        and report.get('five_fold_ensemble_used_in_cv') is False and report.get('truth_candidate_injection') is False
        and report.get('production_rankers_fitted') is True, 'all_five_actual_outer_folds_and_production_trees_required')


def smoke_adapter(path):
    doc = read(path)
    require(doc.get('status') == 'STAGE5_RETRIEVAL_SMOKE24_ACTUAL_HEALTH_VERIFIED'
        and doc.get('unique_observed_molecules') == 24
        and doc.get('original_global_np_mask_population') == 250
        and doc.get('all_five_outer_models_used') is True,
        'actual_retrieval_smoke24_health_receipt_required')
    channels = doc.get('actual_forward_candidate_availability_by_channel', {})
    require(set(channels) >= {'iceberg', 'glacier'} and all(channels[x] > 0 for x in ('iceberg', 'glacier')),
        'smoke24_must_have_actual_both_forward_channel_observations')
    return {'status': 'STAGE5_SMOKE24_COMPLETED', 'actual_molecules': 24,
        'scope': 'completed_outer_fold_retrieval_health_smoke_not_production_native400',
        'actual_health_receipt': evidence(path), 'all_five_outer_models_used': True,
        'actual_forward_candidate_availability_by_channel': channels,
        'full400_or_bundle_smoke_verified': False}


def prepare_membership_spec(args):
    """Prepare only declarations for the separate, real subset-proof producer."""
    value = read(args.evaluation_spec)
    receipt = read(args.evaluation_spec.with_suffix(args.evaluation_spec.suffix + '.actual_receipt.json'))
    require(receipt.get('status') == 'ACTUAL_EVALUATION_SPEC_PREPARED'
        and receipt['manifest']['sha256'] == sha(args.evaluation_spec), 'actual_prepared_evaluation_spec_required')
    old_path = Path(receipt['old_spec']['path'])
    require(sha(old_path) == receipt['old_spec']['sha256'], 'original_evaluation_spec_SHA_changed')
    old = read(old_path)
    selector = absolute(old['catalog_root'], old_path.parent)
    base = args.evaluation_spec.parent
    result = {name: str(absolute(value[name], base)) for name in ('metadata', 'identity_cache', 'cv_root', 'raw_train', 'observed_cache_manifest', 'stage2_index')}
    result['identity_cache_manifest_sha256'] = value['identity_cache_manifest_sha256']
    result.update(old_membership_root=str(args.old_bundle / 'public_train_membership'),
        np_selector_catalog_root=str(selector), parent_source_root=None, folds=[])
    require(len(value['folds']) == 5 and {r['fold'] for r in value['folds']} == set(range(5)), 'actual_all_five_folds_required')
    parents = set()
    for row in sorted(value['folds'], key=lambda r: r['fold']):
        parents.add(str(absolute(row['retriever_parent_source_root'], base)))
        mapping = {'child_checkpoint': 'retriever_checkpoint', 'child_report': 'retriever_report',
            'child_audit': 'retriever_audit', 'parent_checkpoint': 'retriever_parent_checkpoint',
            'parent_report': 'retriever_parent_report', 'parent_audit': 'retriever_parent_audit',
            'train_indices': 'train_indices'}
        fold = {'fold': row['fold']}
        for dest, source_name in mapping.items():
            path = absolute(row[source_name], base)
            evidence(path)
            fold[dest] = str(path)
        selected = read(fold['child_report']).get('pool_selection_audit', {}).get('np_membership', {})
        require(selected.get('candidate_manifest_sha256') == sha(selector / 'manifest.json'),
            'original_training_NP_selector_catalogue_differs_from_actual_report')
        result['folds'].append(fold)
    require(len(parents) == 1, 'historical_parent_source_root_must_match_across_folds')
    result['parent_source_root'] = parents.pop()
    atomic_same(args.membership_spec_output, result)
    return {'status': 'ACTUAL_STAGE5_MEMBERSHIP_PRODUCER_SPEC_PREPARED',
        'spec': evidence(args.membership_spec_output), 'subset_proof_executed': False,
        'original_NP_selector_catalogue_preserved': True, 'wrapper_sha256': sha(__file__)}


def production_ppm(assets, *, root, old_release, old_manifest):
    from src.reranker.metfrag_shield import AsymmetricPPMModel
    desc = old_manifest['layout'].get('ppm_model')
    require(isinstance(desc, dict) and HEX.fullmatch(str(desc.get('training_manifest_sha256'))),
        'actual_old_all_clean_PPM_descriptor_required')
    old_rows = {r['path']: r for r in old_manifest['files']}
    require(desc.get('path') in old_rows, 'old_PPM_not_bound_in_actual_old_release')
    expected = old_rows[desc['path']]['sha256']
    original = root / 'stage4/ppm/production/ppm_model.json'
    require(sha(original) == sha(old_release / desc['path']) == expected,
        'original_all_clean_PPM_and_old_release_copy_differ')
    report = read(original)
    fitted = AsymmetricPPMModel.from_report(report,
        expected_training_manifest_sha256=desc['training_manifest_sha256'])
    require(fitted.purpose == 'production_all_clean' and not fitted.excluded_folds
        and desc.get('purpose') == fitted.purpose and desc.get('molecules') == fitted.molecules,
        'production_PPM_must_be_actual_all_clean_fit_without_excluded_folds')
    assets.add(original, 'ppm_model.json', 'config', expected)
    return {**desc, 'path': 'ppm_model.json', 'sha256': expected}


def compliance_evidence_assets(assets, fragment_path):
    fragment = read(fragment_path)
    require(fragment.get('format') == 'stage5-compliance-evidence-assets-v1',
        'explicit_compliance_evidence_assets_fragment_required')
    found, audit = set(), False
    for r in fragment['assets']:
        require(r['role'] in {'proof', 'license', 'license_and_provenance'},
            'compliance_evidence_fragment_cannot_add_model_or_feature_assets')
        actual = assets.add(r['source'], r['path'], r['role'], r['sha256'], r['size_bytes'])
        found.add(actual['sha256'])
        audit |= PurePosixPath(r['path']).name == 'COMPLIANCE_AUDIT.md'
    require(set(HOST_RECEIPTS.values()) <= found and audit,
        'all_five_original_primary_host_rulings_and_actual_COMPLIANCE_AUDIT_must_ship_in_dev')



# R8 metadata-only deployment delta. Historical CV descriptor bytes and numeric
# model fingerprints stay unchanged; the actual wrapper is separately bound.
R8_OLD_WRAPPER = 'c3881ed8bc8fda9882e2822a6763a3084fe43b49c2ecbfaa9875b36aeda96037'
R8_NEW_WRAPPER = '79680a4dade1aaa963c59ab472c06dc7ec16d0aa57ab3d8b24539ca38b6414c1'
R8_POLICY = 'exact_author_joint_root_admissibility_v1'
R8_COMPAT_SHA = '42d64103c9e212decbbcd531bd5e6af2dcd72c8c108b693ff3c551e08bba0e4a'
R8_PROBE_SHA = '9c22be7bfe3d47129bb8d676ce0d429dd448ffbe8591a12401d401e2ccae95da'
R8_PROBE_CODE_SHA = 'bfbb5ff16ec9db744eee9a544d98c1e7096d745d19cda7a7ea46b5907dccd8d0'
R8_COMPAT_CODE_SHA = '6edeb0de963f4685ce6d6eced13b821eafd6ef5affb25dab0974b5bc95693f4e'
R8_R7_INVENTORY_SHA = '926007d95323e743154e6d65ea55b08d9f5f947e5630f57ea10ddcb8a6a63265'
R8_INVENTORY_SHA = '99ec141b7f5a88eeca12fb70a5d29e8fc33237fe39e5c29cbcc40f1e1d163935'
R8_ORIGINAL_FRAGMENT_SHA = '8c9af51195ba27a7a488c82c158cb8995ea8ce12b5d9785a400b27d095327859'


def r8_portable_metadata(source, forward_path, prepared_path, fragment_path, prepared):
    """Bind actual guard evidence without changing any scores or old receipts.

    This validates already completed small CUDA proof bytes only. It performs
    no inference and makes no claim that CV/native400/Kaggle have completed.
    Proofs must be explicit development assets, so formal cannot add them later.
    """
    fragment = read(fragment_path)
    recovery = fragment.get('stage5_r8_recovery')
    require(isinstance(recovery, dict), 'actual_R8_recovery_fragment_required')
    preserved = recovery.get('original_evidence_fragment', {})
    require(preserved.get('sha256') == R8_ORIGINAL_FRAGMENT_SHA,
        'R8_original_21_evidence_fragment_binding_required')
    require(sha(preserved['path']) == R8_ORIGINAL_FRAGMENT_SHA,
        'R8_original_evidence_fragment_bytes_changed')
    original = read(preserved['path'])
    require(len(original.get('assets', [])) == 21
        and fragment.get('assets', [])[:21] == original['assets'],
        'R8_original_21_evidence_assets_must_remain_exact_prefix')
    require(len(fragment['assets']) >= 26, 'R8_expanded_evidence_assets_required_from_development')
    rows = {r['path']: r for r in fragment['assets']}
    require(len(rows) == len(fragment['assets']), 'R8_duplicate_evidence_destination')
    expected = {'compatibility_receipt': R8_COMPAT_SHA, 'actual_probe': R8_PROBE_SHA,
        'old_wrapper_snapshot': R8_OLD_WRAPPER, 'actual_probe_code': R8_PROBE_CODE_SHA,
        'compatibility_generator': R8_COMPAT_CODE_SHA}
    checked = {}
    for name, digest in expected.items():
        descriptor = recovery.get(name, {})
        require(descriptor.get('sha256') == digest
            and descriptor.get('bundle_path') in rows,
            'R8_required_measured_development_proof_missing:' + name)
        p = Path(descriptor['path'])
        require(sha(p) == digest and p.stat().st_size == descriptor.get('size_bytes'),
            'R8_actual_proof_bytes_mismatch:' + name)
        row = rows[descriptor['bundle_path']]
        require(row.get('role') == 'proof' and row.get('source') == str(p)
            and row.get('sha256') == digest and row.get('size_bytes') == p.stat().st_size,
            'R8_actual_proof_not_explicitly_measured_from_development:' + name)
        checked[name] = {'path': descriptor['bundle_path'], 'sha256': digest,
            'size_bytes': p.stat().st_size}
    for name, digest in (('source_r7_inventory', R8_R7_INVENTORY_SHA),
            ('source_inventory', R8_INVENTORY_SHA)):
        descriptor = recovery.get(name, {})
        require(descriptor.get('sha256') == digest and sha(descriptor['path']) == digest,
            'R8_actual_source_inventory_binding_mismatch:' + name)
    wrapper = Path(source) / 'src/models/forward_sim_wrapper.py'
    require(sha(wrapper) == R8_NEW_WRAPPER, 'portable_actual_forward_wrapper_must_be_R8_guard')
    require('ICEBERG_ROOT_POLICY = "' + R8_POLICY + '"' in wrapper.read_text(),
        'portable_actual_ICEBERG_root_policy_changed')
    compat = read(recovery['compatibility_receipt']['path'])
    probe = read(recovery['actual_probe']['path'])
    require(compat.get('format') == 'stage5-r8-wrapper-compatibility-actual-v1'
        and isinstance(compat.get('scope'), dict), 'actual_R8_compatibility_receipt_scope_required')
    for key in ('actual_probe_completed', 'supported_numeric_path_unchanged',
            'empty_author_root_is_unavailable', 'genuine_backend_errors_propagate',
            'binding_omits_wrapper_sha256_disclosed'):
        require(compat.get(key) is True, 'actual_R8_compatibility_claim_missing:' + key)
    require(compat.get('old_contexts_executed_under_new_wrapper') is False
        and compat['scope'].get('full_CV_or_native400_or_Kaggle_success_claimed') is False
        and compat['scope'].get('training_or_indices_rebuilt') is False,
        'R8_compatibility_cannot_relabel_historical_science_or_claim_full_run')
    require(compat.get('old_wrapper_sha256') == R8_OLD_WRAPPER
        and compat.get('new_wrapper_sha256') == R8_NEW_WRAPPER
        and compat.get('source_r7_inventory_sha256') == R8_R7_INVENTORY_SHA
        and compat.get('source_r8_inventory_sha256') == R8_INVENTORY_SHA
        and compat.get('actual_probe', {}).get('sha256') == R8_PROBE_SHA
        and compat.get('compatibility_generator', {}).get('sha256') == R8_COMPAT_CODE_SHA,
        'R8_compatibility_producer_or_source_binding_mismatch')
    exit_descriptor = compat.get('actual_probe_job_exit', {})
    exit_path = Path(exit_descriptor.get('path', ''))
    require(HEX.fullmatch(str(exit_descriptor.get('sha256')))
        and sha(exit_path) == exit_descriptor['sha256'], 'R8_real_probe_job_exit_bytes_required')
    actual_exit = read(exit_path)
    require(actual_exit.get('status') == 'SUCCEEDED' and actual_exit.get('exit_code') == 0
        and actual_exit.get('child_returncode') == 0, 'R8_probe_must_have_actual_successful_exit')
    require(probe.get('format') == 'casmi26-stage5-forward-root-admissibility-probe-v1'
        and probe.get('status') == 'ACTUAL_CUDA_FORWARD_ROOT_GUARD_COMPATIBILITY_VERIFIED'
        and probe.get('actual_cuda') is True and probe.get('torch_snapshot_preserved') is True
        and probe.get('source_delta_scope_validated') is True
        and probe.get('probe_source_sha256') == R8_PROBE_CODE_SHA
        and probe.get('old_wrapper_sha256') == R8_OLD_WRAPPER
        and probe.get('new_wrapper_sha256') == R8_NEW_WRAPPER,
        'actual_R8_CUDA_root_guard_proof_required')
    require(probe.get('full_CV_or_400_or_Kaggle_completed') is False
        and probe.get('old_contexts_recomputed_or_relabelled_here') is False,
        'R8_probe_does_not_certify_or_relabel_full_scientific_runs')
    comparison = probe.get('valid_cuda_comparison', {})
    require(comparison.get('requests') == 6 and comparison.get('all_close') is True
        and comparison.get('raw_smiles_unchanged') is True
        and comparison.get('numeric_cache_used') is False,
        'R8_six_real_uncached_valid_request_comparisons_required')
    require(probe.get('model_fingerprints', {}).get('old') == prepared['forward']['fingerprints']
        == probe.get('model_fingerprints', {}).get('new'),
        'R8_wrapper_compatibility_does_not_match_prepared_numeric_models')
    require(compat.get('unchanged_source_files') == probe.get('unchanged_source_files')
        and compat.get('checkpoint_sha256') == probe.get('checkpoint_sha256'),
        'R8_receipt_unchanged_core_or_weight_bindings_differ_from_probe')
    for name, digest in probe['unchanged_source_files'].items():
        safe(name)
        require(sha(Path(source) / name) == digest, 'R8_numerical_or_runtime_core_changed:' + name)
    valid = probe.get('unsupported_root', {})
    require(valid.get('source') == 'public_MSG4M_not_CASMI'
        and valid.get('new_iceberg_available') is False
        and valid.get('new_reason') == 'iceberg_empty_author_root'
        and valid.get('new_glacier_available') is True,
        'R8_unavailable_root_proof_must_be_public_fixture_with_other_channel_preserved')
    boundary = probe.get('backend_error_boundary', {})
    require(boundary.get('explicitly_injected_after_numerical_probe') is True
        and boundary.get('valid_request_error_propagated_unchanged') is True
        and boundary.get('numeric_inference_error_suppressed') is False,
        'R8_guard_must_not_suppress_genuine_numerical_backend_errors')
    require(sha(forward_path) == prepared['forward']['prepared_configuration']['sha256'],
        'R8_historical_prepared_forward_descriptor_changed')
    return {
        'input_admissibility': {'policy': R8_POLICY, 'wrapper_sha256': R8_NEW_WRAPPER,
            'author_joint_root_sequence': 'rm_stereo -> inchi_from_smiles -> smiles_from_inchi',
            'valid_request_smiles_or_numeric_model_changed': False},
        'deployment_wrapper_provenance': {'format': 'stage5-r8-portable-wrapper-binding-v1',
            'actual_wrapper': {'path': 'src/models/forward_sim_wrapper.py', 'sha256': R8_NEW_WRAPPER},
            'historical_prepared_descriptor': {'sha256': sha(forward_path),
                'prepared_receipt_sha256': sha(prepared_path),
                'not_rewritten_or_relabelled_as_new_execution': True},
            'historical_wrapper_sha256': R8_OLD_WRAPPER,
            'numeric_fingerprint_omits_wrapper_sha256': True,
            'compatibility_scope': compat['scope'], 'proofs': checked,
            'compatibility_and_probe_are_not_full_CV_native400_or_Kaggle_evidence': True}}


def build_inputs(args):
    root, source, evaluation_path = args.root.resolve(), args.source.resolve(), args.evaluation_spec.resolve()
    require(source.is_dir(), 'explicit_actual_project_source_required')
    sys.path.insert(0, str(source))
    from src.pipeline.stage5_features import dataset_feature_contract, make_score_binding
    from src.inference.stage5_bundle import validate_release_evidence
    from src.models.forward_sim_wrapper import verify_checkpoints, SOURCE_TREE_SHA256, SOURCE_COMMIT
    evaluation = read(evaluation_path)
    prepared_path = evaluation_path.with_suffix(evaluation_path.suffix + '.actual_receipt.json')
    prepared = read(prepared_path)
    require(prepared.get('status') == 'ACTUAL_EVALUATION_SPEC_PREPARED'
        and prepared.get('manifest', {}).get('sha256') == sha(evaluation_path)
        and prepared.get('old_learned_score_adoption') is False, 'actual_prepared_evaluation_spec_receipt_required')
    require(len(evaluation.get('folds', [])) == 5 and {r['fold'] for r in evaluation['folds']} == set(range(5)),
        'exact_actual_fivefold_evaluation_spec_required')
    for name in ('catalogue_mass_overlay', 'catalogue_properties_overlay', 'catalogue_mass_overlay_sha256',
            'catalogue_properties_overlay_sha256', 'mass_overlay'):
        require(not evaluation.get(name), 'old_catalogue_overlay_cannot_be_reapplied_to_new_reordered_catalogue')
    assets, metadata = Assets(), args.output.parent / (args.output.stem + '-metadata')
    metadata.mkdir(parents=True, exist_ok=True, mode=0o700)
    integrity_rows, integrity_proof = integrity_inputs(args.integrity_config)
    catalog_root = absolute(evaluation['catalog_root'], evaluation_path.parent)
    embed_root = absolute(evaluation['embedding_root'], evaluation_path.parent)
    catalog, embedded = read(catalog_root / 'manifest.json'), read(embed_root / 'fold_embeddings_manifest.json')
    catalog_sha, embed_sha = sha(catalog_root / 'manifest.json'), sha(embed_root / 'fold_embeddings_manifest.json')
    require(catalog.get('stage5_merge_format') and catalog.get('counts', {}).get('actual_merged_identities') == catalog.get('rows'),
        'completed_new_materialized_catalogue_required')
    require(embedded.get('candidate_db_cv_manifest_sha256') == catalog_sha and embedded.get('rows') == catalog['rows']
        and embedded.get('row_keys_sha256') == catalog['files']['keys.npy']['sha256']
        and embedded.get('old_learned_vectors_reused') is False
        and all(embedded.get(k) is True for k in ('complete', 'actual_cuda', 'formal_five_fold_models_verified',
            'stage5_fine_tuned_models', 'new_weights_encoded')), 'actual_completed_new_fivefold_embeddings_required')
    assets.directory(catalog_root, 'catalog', catalog, 'catalog', integrity_rows=integrity_rows)
    assets.add(embed_root / 'fold_embeddings_manifest.json', 'fold_embeddings/fold_embeddings_manifest.json', 'config', embed_sha)
    for r in [*embedded['folds'], embedded['mechanical_fingerprints']]:
        p = embed_root / str(safe(r['path']))
        binding = integrity_rows.get(str(p.resolve()))
        require(binding and binding['sha256'] == r['sha256'], 'embedding_absent_from_actual_full_integrity_audit')
        assets.add(p, 'fold_embeddings/' + r['path'], 'embedding', r['sha256'],
            r.get('size_bytes', r.get('bytes')), actual_hash=False)
    if (embed_root / 'producer_manifest.json').is_file():
        assets.add(embed_root / 'producer_manifest.json', 'fold_embeddings/producer_manifest.json', 'proof')
    base_index = absolute(evaluation['stage2_index'], evaluation_path.parent)
    base_doc = read(base_index / 'manifest.json')
    assets.directory(base_index, 'stage2_index', base_doc, 'spectral_library', integrity_rows=integrity_rows)
    descriptors = []
    for number, descriptor in enumerate(evaluation.get('external_libraries', [])):
        external = absolute(descriptor['root'], evaluation_path.parent)
        doc = read(external / 'manifest.json')
        require(sha(external / 'manifest.json') == descriptor['manifest_sha256'] and doc.get('status') == 'complete',
            'actual_external_index_manifest_required')
        prefix = 'external_spectral_libraries/source_' + str(number)
        assets.directory(external, prefix, doc, 'spectral_library', integrity_rows=integrity_rows)
        descriptors.append({'path': prefix, 'manifest_sha256': descriptor['manifest_sha256']})
    require(descriptors, 'actual_reviewed_external_spectral_index_required')
    # This is the aligned official base reference array, never the sorted public
    # supervision union. Check producer binding and the actual array bytes.
    ref_receipt = read(args.reference_keys_receipt)
    require(ref_receipt.get('status') == 'ACTUAL_BASE_REFERENCE_OFFICIAL_KEYS_EXPORTED'
        and ref_receipt.get('base_index_manifest_sha256') == sha(base_index / 'manifest.json')
        and all(ref_receipt.get(k) is True for k in ('raw_row_to_index_alignment_verified',
            'row_id_join_one_to_one_verified', 'source_serialized_smiles_equal_for_every_index_row'))
        and ref_receipt.get('identity_cache_misses') == 0, 'actual_row_aligned_official_reference_key_proof_required')
    assets.add(ref_receipt['file'], 'reference_official_keys.npy', 'training_membership', ref_receipt['sha256'])
    assets.add(args.reference_keys_receipt, 'provenance/reference_official_keys.actual_receipt.json', 'proof')
    # Keep the already-audited historical public membership manifest/keys exact.
    old_release = args.old_bundle.resolve()
    old_manifest = read(old_release / 'stage4_bundle_manifest.json')
    membership = old_manifest['layout']['public_train_membership']
    old_membership = old_release / membership['root']
    membership_doc = read(old_membership / 'manifest.json')
    assets.add(old_membership / 'manifest.json', 'public_train_membership/manifest.json', 'training_membership', membership['manifest_sha256'])
    assets.add(old_membership / 'keys.npy', 'public_train_membership/keys.npy', 'training_membership', membership['keys_sha256'])
    require(membership_doc.get('metadata_sha256') == base_doc['inputs']['clean_meta']['sha256'], 'parent_membership_metadata_differs')
    ancestry_root = args.membership_ancestry.resolve()
    ancestry = read(ancestry_root / 'manifest.json')
    ancestry_module = source / 'src/inference/stage5_membership_ancestry.py'
    if not ancestry_module.is_file():
        raise Blocked('new_stage5_membership_ancestry_runtime_revision_not_deployed')
    require(ancestry.get('format') == 'casmi26-stage5-historical-membership-ancestry-v1'
        and ancestry.get('producer_source_sha256') == sha(ancestry_module)
        and ancestry.get('old_membership_manifest_sha256') == membership['manifest_sha256']
        and ancestry.get('old_membership_keys_sha256') == membership['keys_sha256']
        and ancestry.get('files', {}).get(ancestry.get('reference_official_keys'), {}).get('sha256') == ref_receipt['sha256'],
        'actual_ancestry_producer_or_original_union_or_row_aligned_reference_keys_differ')
    assets.directory(ancestry_root, 'membership_ancestry', ancestry, 'training_membership')
    layout = {'catalog': 'catalog', 'fold_embeddings': 'fold_embeddings', 'stage2_index': 'stage2_index',
        'model_provenance': 'model_provenance.json', 'runtime_config': 'runtime_config.json',
        'feature_contract': 'feature_contract.json', 'reference_official_keys': 'reference_official_keys.npy',
        'external_spectral_libraries': descriptors,
        'public_train_membership': {**membership, 'root': 'public_train_membership'},
        'training_membership_ancestry': {'root': 'membership_ancestry', 'manifest_sha256': sha(ancestry_root / 'manifest.json')},
        'rankers': {'lgbm': 'rankers/lgbm', 'catboost': 'rankers/catboost'}, 'forward_config': 'forward_config.json'}
    layout['ppm_model'] = production_ppm(assets, root=root, old_release=old_release, old_manifest=old_manifest)
    proofs = {r['fold']: r for r in prepared['model_proofs']}
    provenance = {'model_scope': '5fold_ensemble', 'folds': [],
        'scope': 'new_same_fold_stage5_NN_plus_unchanged_same_fold_stage4_CF',
        'actual_prepared_evaluation_spec_sha256': sha(evaluation_path)}
    nn_shas, cf_shas = {}, {}
    for row in sorted(evaluation['folds'], key=lambda r: r['fold']):
        fold, pair = row['fold'], {'fold': row['fold']}
        for kind in ('retriever', 'formula'):
            checkpoint = absolute(row[kind + '_checkpoint'], evaluation_path.parent)
            report_path = absolute(row[kind + '_report'], evaluation_path.parent)
            audit_path = absolute(row[kind + '_audit'], evaluation_path.parent)
            report = read(report_path)
            actual_sha = sha(checkpoint)
            require(proofs[fold][kind]['checkpoint_sha256'] == actual_sha == report.get('checkpoint_sha256')
                and report.get('formal_training_completed') is True
                and report.get('training_provenance', {}).get('excluded_training_folds') == [fold]
                and report['training_provenance'].get('training_audit_sha256') == sha(audit_path),
                'actual_fold_model_report_audit_binding_changed')
            prefix = 'models/fold_' + str(fold) + '/' + kind
            assets.add(checkpoint, prefix + '.pt', 'model', actual_sha)
            assets.add(report_path, prefix + '_report.json', 'proof')
            assets.add(audit_path, prefix + '_audit.json', 'proof')
            pair[kind] = {'path': prefix + '.pt', 'report_path': prefix + '_report.json',
                'audit_path': prefix + '_audit.json', 'checkpoint_sha256': actual_sha,
                'source_report_sha256': sha(report_path), 'training_provenance': report['training_provenance'],
                'config': report['config'], 'molecule_pool_sha256': report.get('molecule_pool_sha256'),
                'training_pool_verification': report.get('training_pool_verification'),
                'initialization': report.get('initialization')}
            (nn_shas if kind == 'retriever' else cf_shas)[fold] = actual_sha
        provenance['folds'].append(pair)
    require({r['fold']: r['checkpoint_sha256'] for r in embedded['folds']} == nn_shas,
        'release_embedding_weights_differ_from_actual_completed_new_NN')
    require(len(ancestry.get('folds', [])) == 5
        and {r['fold']: r['child_checkpoint_sha256'] for r in ancestry['folds']} == nn_shas,
        'actual_ancestry_witness_does_not_bind_all_five_current_NN')
    # Collect only the actual offline missing-dependency / approved author tree
    # fragment. No recursively discovered wheels or alternate MSG weights.
    fragment = read(args.dependencies_fragment)
    require(fragment.get('format') == 'casmi26-stage5-wheel-and-author-source-spec-fragment-v1'
        and fragment.get('installation_policy', {}).get('torch_provider') == 'system_cuda'
        and fragment.get('installation_policy', {}).get('torch_wheels_allowed') is False,
        'actual_system_CUDA_preserving_dependency_fragment_required')
    for item in fragment['assets']:
        assets.add(item['source'], item['path'], item['role'], item['sha256'], item.get('size_bytes'))
    author = fragment['author_source']
    require(author.get('source_commit') == SOURCE_COMMIT and author.get('source_tree_sha256') == SOURCE_TREE_SHA256,
        'approved_author_source_commit_or_tree_changed')
    source_prefix = str(safe(author['bundle_source_root']))
    forward_path = absolute(evaluation['forward_config'], evaluation_path.parent)
    forward = read(forward_path)
    require(prepared['forward']['prepared_configuration']['sha256'] == sha(forward_path),
        'actual_prepared_forward_configuration_changed_after_CV_preparation')
    require(set(forward['models']) == {'iceberg', 'glacier'}, 'both_approved_forward_channels_required')
    portable_forward = {**forward, 'source_root': source_prefix, 'cache_dir': None, 'models': {}}
    portable_forward.update(r8_portable_metadata(source, forward_path, prepared_path,
        args.compliance_assets_fragment, prepared))
    for channel, item in forward['models'].items():
        locations = {role: absolute(path, forward_path.parent) for role, path in item['checkpoints'].items()}
        verify_checkpoints(item['release'], locations)
        portable = {}
        for role, checkpoint in locations.items():
            dest = 'models/forward/' + channel + '/' + role + checkpoint.suffix
            assets.add(checkpoint, dest, 'model')
            portable[role] = dest
        portable_forward['models'][channel] = {**item, 'checkpoints': portable}
    require(portable_forward.get('source_commit') == SOURCE_COMMIT and portable_forward.get('source_tree_sha256') == SOURCE_TREE_SHA256,
        'actual_forward_configuration_not_source_bound')
    fingerprints = prepared['forward']['fingerprints']
    smoke_health = read(args.smoke24_health)
    require({k: v.get('fingerprint') for k, v in smoke_health.get('actual_release_bindings', {}).items()} == fingerprints,
        'smoke24_forward_assets_differ_from_actual_prepared_evaluation')
    calibration = {'pos_weight': 30., 'temperature': 1.}
    score_binding = make_score_binding(retriever_checkpoints_sha256=nn_shas,
        formula_checkpoints_sha256=cf_shas, embedding_manifests_sha256={f: embed_sha for f in range(5)},
        reporting_fold=None, calibration=calibration, forward_checkpoints_sha256=fingerprints)
    options = evaluation.get('options', {})
    require(options.get('fingerprint_pos_weight') == 30. and options.get('fingerprint_temperature') == 1.,
        'CV_and_production_fingerprint_calibration_differ')
    require(options.get('virtual_include_composed') is True, 'actual_CV_composed_virtual_NP_policy_must_be_preserved')
    config = {'query_batch_size': options.get('query_batch_size', 32),
        'candidate_batch_size': options.get('candidate_batch_size', 8192),
        'formula_batch_size': options.get('formula_batch_size', 16), 'formula_workers': 4,
        'fingerprint_pos_weight': 30., 'fingerprint_temperature': 1.,
        'options': dict(options), 'stage2_config': evaluation.get('fixed_stage2_config'),
        'model_score_binding': score_binding, 'chemistry_workers': 4,
        'tree_ensemble_weights': {'lgbm': .5, 'catboost': .5},
        'actual_evaluation_spec_sha256': sha(evaluation_path),
        'production_feature_shift': 'singlefold_OOF_tree_fit_to_fivefold_NN_ensemble_production_not_covered_by_outer_CV',
        'ppm_calibration_policy': {'cv_fold_calibrators_present': any(proofs[f].get('ppm') for f in range(5)),
            'cv_calibrator_sha256_by_fold': {str(f): proofs[f]['ppm']['file']['sha256'] for f in range(5) if proofs[f].get('ppm')},
            'production_calibrator': layout['ppm_model'],
            'production_calibrator_policy': 'verified_unchanged_Stage4_production_all_clean_observation_mass_bias_calibration',
            'fit_scope_difference': 'own_fold_exclusions_in_CV_and_all_clean_training_observations_in_production_same_algorithm'}}
    for forbidden in ('cache_directory', 'score_cache_directory', 'cache_compatibility_manifest'):
        require(forbidden not in config['options'], 'private_or_legacy_score_cache_policy_cannot_ship')
    cv_path = args.cv_root / 'stage5_cv_report.json'
    cv = read(cv_path); validate_cv(cv)
    require(len(cv.get('folds', [])) == 5 and {r['fold'] for r in cv['folds']} == set(range(5)),
        'CV_report_missing_actual_five_fold_details')
    from src.reranker.stage5_ranker import digest as provenance_digest
    for r in cv['folds']:
        f = r['fold']
        expected_proofs = {kind: proofs[f][kind] for kind in ('retriever', 'formula')}
        ppm = proofs[f].get('ppm')
        if ppm:
            expected_proofs['ppm_calibrator'] = {**ppm['report'], 'checkpoint_sha256': ppm['file']['sha256'],
                'excluded_training_folds': [f], 'model_fold': f, 'ensemble_folds': [f],
                'full_initialization_chain_excludes_reporting_fold': True,
                'purpose': 'fold_held_out_no_weight_initialization'}
        require(r['frozen_base_models_sha256'] == provenance_digest(expected_proofs),
            'CV_report_scoring_model_provenance_differs_from_actual_prepared_models')
    for kind in ('lgbm', 'catboost'):
        folder = args.cv_root / 'production_rankers' / kind
        ranker_manifest, ranker_metadata = read(folder / 'manifest.json'), read(folder / 'metadata.json')
        require(ranker_manifest.get('feature_schema_sha256') == dataset_feature_contract()['schema_sha256']
            and ranker_metadata.get('kind') == kind and ranker_metadata.get('reporting_fold') is None
            and ranker_metadata.get('evaluation_mode') == 'production_own_fold_oof_fit_no_validation_metric'
            and ranker_metadata.get('expected_production_asset_sha256') == {k: score_binding[k] for k in (
                'retriever_checkpoints_sha256', 'formula_checkpoints_sha256', 'embedding_manifests_sha256', 'forward_checkpoints_sha256')},
            'actual_production_tree_schema_or_score_producing_assets_differ')
        prefix = 'rankers/' + kind
        assets.add(folder / 'manifest.json', prefix + '/manifest.json', 'config')
        assets.add(folder / 'metadata.json', prefix + '/metadata.json', 'proof', ranker_manifest['metadata_sha256'])
        assets.add(folder / ranker_manifest['model'], prefix + '/' + ranker_manifest['model'], 'model', ranker_manifest['model_sha256'])
    for name, value in (('model_provenance.json', provenance), ('runtime_config.json', config),
            ('feature_contract.json', dataset_feature_contract()), ('forward_config.json', portable_forward),
            ('smoke24_actual_adapter.json', smoke_adapter(args.smoke24_health))):
        path = metadata / name; atomic_same(path, value)
        assets.add(path, name if not name.startswith('smoke') else 'proofs/' + name, 'proof' if name.startswith('smoke') else 'config')
    proof_map = {'cv': 'proofs/stage5_cv_report.json', 'smoke24': 'proofs/smoke24_actual_adapter.json'}
    assets.add(cv_path, proof_map['cv'], 'proof')
    assets.add(args.smoke24_health, 'proofs/retrieval_smoke24_health_actual.json', 'proof')
    assets.add(prepared_path, 'provenance/evaluation_preparation_actual_receipt.json', 'proof')
    assets.add(args.integrity_config.with_suffix('.receipt.json'), 'provenance/runtime_integrity_actual.receipt.json', 'proof')
    # Credits are the full accepted MassBank source pool; they are deliberately
    # not trimmed to the fewer successfully indexed rows.
    for name in MASSBANK_FILES:
        assets.add(args.massbank_attribution / name, 'provenance/massbank-attributions/' + name,
            'proof' if name.endswith('handoff.json') else 'license')
    compliance_evidence_assets(assets, args.compliance_assets_fragment)
    for relative, expected in NATIVE_SOURCES.items():
        assets.add(source / relative, relative, 'source', expected)
    # This import exists only in the new deployment revision. No stale R6
    # builder may silently omit the membership ancestry dependency.
    ancestry_source = source / 'src/inference/stage5_membership_ancestry.py'
    if not ancestry_source.is_file():
        raise Blocked('new_stage5_membership_ancestry_runtime_revision_not_deployed')
    # New R7 bundle's default source closure includes this module. Do not add
    # a second asset at the same destination.
    if args.release_stage == 'formal':
        require(args.offline400_root is not None and args.compliance is not None,
            'formal_release_requires_actual_native400_and_machine_compliance_paths')
        report_path = args.offline400_root / 'stage5_offline_inference_report.json'
        replay_path = args.offline400_root / 'probe_receipt.json'
        native_path = args.native400_proof
        if native_path is None:
            raise Blocked('formal_release_requires_explicit_actual_native400_proof')
        native = read(native_path)
        require(native.get('status') == 'STAGE5_ACTUAL_400_NATIVE_OFFLINE_INFERENCE_VERIFIED'
            and native.get('actual_400_assertions_passed') is True and native.get('child_exit_code') == 0
            and native.get('inference_report_sha256') == sha(report_path), 'actual_successful_native400_process_proof_required')
        for name, path, dest in (('offline400', replay_path, 'proofs/offline400_probe_receipt.json'),
                ('offline400_report', report_path, 'proofs/stage5_offline_inference_report.json'),
                ('compliance', args.compliance, 'provenance/stage5_compliance_actual.json')):
            assets.add(path, dest, 'proof'); proof_map[name] = dest
        assets.add(native_path, 'proofs/native400_actual_proof.json', 'proof')
        require(args.development_bundle is not None, 'formal_release_must_name_actual_measured_development_bundle')
        dev = read(args.development_bundle / 'stage5_bundle_manifest.json')
        require(dev.get('release_stage') == 'development_rehearsal'
            and read(report_path).get('bundle_verification', {}).get('manifest_sha256') == sha(args.development_bundle / 'stage5_bundle_manifest.json'),
            'native400_was_not_measured_on_named_actual_development_bundle')
        require(read(args.compliance).get('subject_dev_manifest_sha256') == sha(args.development_bundle / 'stage5_bundle_manifest.json'),
            'actual_machine_compliance_subject_differs_from_measured_dev_bundle')
        strict_formal_roster(assets, source, dev, args.compliance)
    result = {'model_scope': '5fold_ensemble', 'candidate_count': catalog['rows'],
        'catalog_manifest_sha256': catalog_sha, 'embedding_manifest_sha256': embed_sha,
        'release_stage': args.release_stage, 'include_project_source': True, 'layout': layout,
        'dependencies': fragment['dependencies'], 'evidence': proof_map,
        'assets': [assets.rows[x] for x in sorted(assets.rows)]}
    # validate_release_evidence expects a materialized layout. For formal spec
    # prep, independently validate the same byte-bound proofs without copying
    # scientific assets, using a small evidence-only staging directory.
    if args.release_stage == 'formal':
        proof_root = metadata / 'formal-proof-preflight'
        for dest in proof_map.values():
            row = assets.rows[dest]; target = proof_root / dest
            target.parent.mkdir(parents=True, exist_ok=True)
            body = Path(row['source']).read_bytes()
            if target.exists():
                require(target.read_bytes() == body, 'formal_preflight_proof_changed')
            else:
                target.write_bytes(body); target.chmod(0o600)
        validate_release_evidence(proof_root, {'files': list(assets.rows.values()), 'evidence': proof_map})
    atomic_same(args.output, result)
    receipt = {'status': 'ACTUAL_STAGE5_RELEASE_SPEC_PREPARED', 'release_stage': args.release_stage,
        'spec': evidence(args.output), 'actual_candidate_count': catalog['rows'], 'explicit_assets': len(assets.rows),
        'prepared_evaluation_spec': evidence(evaluation_path), 'catalogue_manifest_sha256': catalog_sha,
        'embedding_manifest_sha256': embed_sha, 'runtime_integrity_inputs': integrity_proof,
        'source_root': str(source), 'wrapper_sha256': sha(__file__),
        'actual_release_build_executed': False, 'native400_or_cv_executed_by_this_helper': False,
        'private_labels_or_query_caches_packaged': False, 'old_mass_overlay_reapplied': False,
        'production_ppm_policy': 'actual_unchanged_old_production_all_clean_fit_new_R7_runtime_hook_required',
        'cv_ppm_calibrators_present': any(proofs[f].get('ppm') for f in range(5)),
        'bulk_prehash_repeated_in_spec_preparation': False,
        'bundle_builder_will_hash_every_actual_asset_once': True}
    atomic_same(args.output.with_suffix(args.output.suffix + '.actual_receipt.json'), receipt)
    return receipt


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--evaluation-spec', type=Path, required=True)
    p.add_argument('--cv-root', type=Path)
    p.add_argument('--smoke24-health', type=Path)
    p.add_argument('--membership-spec-output', type=Path)
    p.add_argument('--portable-wrapper-check', action='store_true',
        help='Only validate small actual R8 source/proof metadata; no CV or inference claim')
    p.add_argument('--integrity-config', type=Path)
    p.add_argument('--reference-keys-receipt', type=Path)
    p.add_argument('--membership-ancestry', type=Path)
    p.add_argument('--old-bundle', type=Path)
    p.add_argument('--dependencies-fragment', type=Path)
    p.add_argument('--massbank-attribution', type=Path)
    p.add_argument('--compliance-assets-fragment', type=Path)
    p.add_argument('--release-stage', choices=('development_rehearsal', 'formal'), default='development_rehearsal')
    p.add_argument('--offline400-root', type=Path)
    p.add_argument('--native400-proof', type=Path)
    p.add_argument('--compliance', type=Path)
    p.add_argument('--development-bundle', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--build-output', type=Path)
    p.add_argument('--notebook', type=Path)
    p.add_argument('--python', default=sys.executable)
    a = p.parse_args(argv)
    s = a.root / 'stage5'
    defaults = {'integrity_config': s / 'configs/runtime_integrity_actual.json',
        'reference_keys_receipt': s / 'configs/reference_official_keys.actual_receipt.json',
        'membership_ancestry': s / 'provenance/membership_ancestry',
        'old_bundle': a.root / 'stage4/release/bundle-v9',
        'dependencies_fragment': s / 'runtime/bundle_dependencies_actual.json',
        'compliance_assets_fragment': s / 'runtime/compliance_evidence_assets_actual.json',
        'massbank_attribution': s / 'provenance/massbank-attributions'}
    for name, value in defaults.items():
        if getattr(a, name) is None:
            setattr(a, name, value)
    os.umask(0o077)
    try:
        if a.portable_wrapper_check:
            evaluation = read(a.evaluation_spec)
            prepared_path = a.evaluation_spec.with_suffix(a.evaluation_spec.suffix + '.actual_receipt.json')
            prepared = read(prepared_path)
            require(prepared.get('status') == 'ACTUAL_EVALUATION_SPEC_PREPARED'
                and prepared.get('manifest', {}).get('sha256') == sha(a.evaluation_spec),
                'actual_prepared_evaluation_spec_receipt_required')
            forward_path = absolute(evaluation['forward_config'], a.evaluation_spec.parent)
            metadata = r8_portable_metadata(a.source, forward_path, prepared_path,
                a.compliance_assets_fragment, prepared)
            print(json.dumps({'status': 'ACTUAL_R8_PORTABLE_WRAPPER_METADATA_VERIFIED',
                'wrapper_sha256': sha(__file__), 'metadata': metadata,
                'inference_or_CV_or_native400_or_Kaggle_execution_claimed': False}, sort_keys=True), flush=True)
            return 0
        if a.membership_spec_output is not None:
            result = prepare_membership_spec(a)
            print(json.dumps({'status': result['status'], 'subset_proof_executed': False}), flush=True)
            return 0
        require(a.output is not None and a.cv_root is not None and a.smoke24_health is not None,
            'release_spec_needs_output_cv_root_and_actual_smoke24_health')
        result = build_inputs(a)
        if a.build_output is not None:
            require(not a.build_output.exists() or not any(a.build_output.iterdir()), 'build_output_must_be_fresh')
            command = [a.python, str(a.source / 'scripts/build_stage5_bundle.py'), '--spec', str(a.output), '--output', str(a.build_output)]
            if a.notebook:
                command += ['--notebook', str(a.notebook)]
            completed = subprocess.run(command, cwd=a.source, check=False,
                env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
            require(completed.returncode == 0, 'actual_bundle_builder_failed_exit_' + str(completed.returncode))
            manifest = a.build_output / 'stage5_bundle_manifest.json'
            value = read(manifest)
            require(value.get('release_stage') == a.release_stage, 'actual_built_release_stage_differs')
            result = {'status': 'ACTUAL_STAGE5_RELEASE_BUNDLE_BUILT', 'manifest': evidence(manifest),
                'release_stage': a.release_stage, 'actual_candidate_count': value['candidate_count'],
                'actual_builder_exit_code': completed.returncode, 'spec': evidence(a.output),
                'formal_release_evidence_verified': value.get('formal_release_evidence_verified'),
                'wrapper_sha256': sha(__file__)}
            atomic_same(a.output.with_suffix(a.output.suffix + '.build_actual_receipt.json'), result)
        print(json.dumps({k: result[k] for k in ('status', 'release_stage', 'actual_candidate_count')}, sort_keys=True), flush=True)
        return 0
    except Blocked as exc:
        print(json.dumps({'status': 'BLOCKED_MISSING_ACTUAL_RELEASE_INPUT', 'reason': str(exc),
            'success_claimed': False, 'gpu_or_network_or_submission_or_power_operation_performed': False}), flush=True)
        return 78
    except Exception as exc:
        print(json.dumps({'status': 'STAGE5_RELEASE_PREPARATION_FAILED', 'error_class': type(exc).__name__,
            'reason': str(exc), 'success_claimed': False}), flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
