#!/usr/bin/env python3
"""Verify actual R8 evidence and write NEW proof/context inputs, never scientific results.

Root executes this on the actual remote filesystem. Existing 21 evidence rows,
the base context and all source/receipt bytes remain read-only. The downstream
R8 finalizer appends the R8 inventory and two proof producers exactly once;
this pre-development generator registers only the separate compatibility code
inventory now. No CV/native400/Kaggle completion is inferred from the probe.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re

PINS = {
    'original_fragment': '8c9af51195ba27a7a488c82c158cb8995ea8ce12b5d9785a400b27d095327859',
    'r7_inventory': '926007d95323e743154e6d65ea55b08d9f5f947e5630f57ea10ddcb8a6a63265',
    'r8_inventory': '99ec141b7f5a88eeca12fb70a5d29e8fc33237fe39e5c29cbcc40f1e1d163935',
    'compatibility': '42d64103c9e212decbbcd531bd5e6af2dcd72c8c108b693ff3c551e08bba0e4a',
    'probe': '9c22be7bfe3d47129bb8d676ce0d429dd448ffbe8591a12401d401e2ccae95da',
    'probe_exit': '602a680827b55984f9e0cf43b038921a7a87b8471d2533d388c29265e88c0011',
    'old_wrapper': 'c3881ed8bc8fda9882e2822a6763a3084fe43b49c2ecbfaa9875b36aeda96037',
    'new_wrapper': '79680a4dade1aaa963c59ab472c06dc7ec16d0aa57ab3d8b24539ca38b6414c1',
    'probe_code': 'bfbb5ff16ec9db744eee9a544d98c1e7096d745d19cda7a7ea46b5907dccd8d0',
    'compat_generator': '6edeb0de963f4685ce6d6eced13b821eafd6ef5affb25dab0974b5bc95693f4e',
    'public_fixture': '1f8ca23530d594836a29f7b07daff3698b558135604d957d3c5d82b58ff95e5f',
    'compliance': '58c6e9b84f7e9dd848712e301ebf125af73cb6c0708246015ddbefee96a3c764',
}
FIXED_CORE = {
    'src/inference/stage5_runtime.py': '56dd03a2685ee5e4c2b70a91dbab632cce4c2707aac19c11d0b857a82ae9d35f',
    'src/models/stage5_glacier_tensor.py': 'f03f771403816719ce30aff22ece440c6cbd54964e1e55153e90124f3f3cc716',
    'src/models/stage5_iceberg_tensor.py': '7cc84bd8711a696aa224c62a56f149af56616334545fb8908be88bd32c7c1353',
    'src/pipeline/stage5_evaluation.py': 'b35335e253b7fbbfb7d3c086d2ced52056c28bc3cc7b175eacfd49eb09b5b808',
    'src/pipeline/stage5_features.py': '41ec1fa96c37f3075c5731e330ae0eccfde52f6bf000506e005e4dc936e12183',
    'src/reranker/stage5_ranker.py': '8d0153300d291873f0cb956b21198b90e98603163c5306c494d3fb1224bc0ee0',
}
WEIGHTS = {
    'glacier_joint': '59c8d1d7f8838fda53282bed99af3988d070f1c9928a4d78d8a96b4d7265dd2a',
    'iceberg_gen': '2752e31fb7acbc51ce7c7b4de089fd57dbb66ce93349a4fb8521108ffc933109',
    'iceberg_inten': 'b0d87deabc470dfa8379287f443067cfc2bec4999f17ef0f507702b3e4640b5b',
}
SNAPSHOT = 'casmi26/docs/source_snapshots/stage5_forward_sim_wrapper_before_root_guard.py'
PROBE_CODE = 'casmi26/scripts/probe_stage5_root_guard_gpu_v1.py'
WRAPPER = 'casmi26/src/models/forward_sim_wrapper.py'
SHA = re.compile(r'[a-f0-9]{64}')


def need(value, reason):
    if not value:
        raise ValueError(reason)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        need(key not in result, 'duplicate_JSON_key')
        result[key] = value
    return result


def read(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=unique_pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite_JSON')))


def safe(path):
    need(isinstance(path, str) and path and '\\' not in path,
         'explicit_safe_relative_path_required')
    parts = PurePosixPath(path).parts
    need(not path.startswith('/') and all(p not in ('.', '..') for p in parts),
         'unsafe_relative_path')
    return path


def artifact(path, expected=None, size=None):
    path = Path(path)
    need(path.is_absolute() and path.is_file() and not path.is_symlink(),
         'actual_absolute_regular_artifact_required')
    before = path.stat()
    digest = sha(path)
    after = path.stat()
    need((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) ==
         (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns),
         'artifact_changed_during_full_hash')
    need(expected is None or digest == expected, 'actual_artifact_SHA_mismatch')
    need(size is None or before.st_size == size, 'actual_artifact_size_mismatch')
    return {'path': str(path), 'sha256': digest, 'size_bytes': before.st_size}


def linked(actual, descriptor):
    need(isinstance(descriptor, dict) and descriptor.get('sha256') == actual['sha256']
         and Path(descriptor.get('path', '')).is_absolute()
         and Path(descriptor['path']).resolve() == Path(actual['path']).resolve(),
         'actual_receipt_input_path_or_SHA_mismatch')


def proof(descriptor, bundle_path):
    safe(bundle_path)
    return {**descriptor, 'bundle_path': bundle_path}


def validate_probe(probe, compat, exit_record):
    need(probe.get('format') == 'casmi26-stage5-forward-root-admissibility-probe-v1'
         and probe.get('status') == 'ACTUAL_CUDA_FORWARD_ROOT_GUARD_COMPATIBILITY_VERIFIED',
         'actual_completed_R8_probe_required')
    for field in ('actual_cuda', 'torch_snapshot_preserved', 'source_delta_scope_validated'):
        need(probe.get(field) is True, 'actual_probe_contract_missing:' + field)
    need(probe.get('old_wrapper_sha256') == PINS['old_wrapper']
         and probe.get('new_wrapper_sha256') == PINS['new_wrapper']
         and probe.get('probe_source_sha256') == PINS['probe_code']
         and probe.get('rdkit_version') == '2026.03.3'
         and set(probe.get('real_forward_channels', [])) == {'iceberg', 'glacier'},
         'actual_probe_source_or_backend_changed')
    need(probe.get('unchanged_source_files') == FIXED_CORE
         and probe.get('checkpoint_sha256') == WEIGHTS, 'actual_core_or_weights_changed')
    need(probe.get('source_commit') == 'e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6'
         and probe.get('source_tree_sha256') == '9e03117d6e375948d2dddd36ac86a61327b63c40bc544028b2a138c39d24dbe7'
         and probe.get('source_license_sha256') == '611892e1b74471385c70d627fbc8466ba143ff6e92a17e32e9d937da67c62d0c',
         'actual_author_identity_changed')
    need(probe.get('source_delta', {}).get('existing_module_AST_identical_after_removing_only_guard_additions') is True,
         'actual_scientific_delta_not_verified')
    fingerprints = probe.get('model_fingerprints', {})
    need(isinstance(fingerprints.get('new'), dict) and set(fingerprints['new']) == {'iceberg', 'glacier'}
         and fingerprints.get('old') == fingerprints['new']
         and all(isinstance(x, str) and SHA.fullmatch(x) for x in fingerprints['new'].values()),
         'actual_model_fingerprints_changed')
    numeric = probe.get('valid_cuda_comparison', {})
    need(numeric.get('channel') == 'iceberg' and numeric.get('requests') == 6
         and numeric.get('all_close') is True and numeric.get('raw_smiles_unchanged') is True
         and numeric.get('numeric_cache_used') is False, 'actual_uncached_six_request_parity_missing')
    for field in ('max_abs_mz_difference', 'max_abs_intensity_difference'):
        value = numeric.get(field)
        need(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 2e-6,
             'actual_parity_tolerance_failed')
    bad = probe.get('unsupported_root', {})
    need(bad.get('source') == 'public_MSG4M_not_CASMI'
         and bad.get('public_source_sha256') == PINS['public_fixture']
         and bad.get('public_source_line') == 46779 and bad.get('raw_atoms') == 16
         and bad.get('author_root_atoms') == 0 and bad.get('old_backend_failed_as_expected') is True
         and bad.get('new_iceberg_available') is False and bad.get('new_glacier_available') is True
         and bad.get('new_reason') == 'iceberg_empty_author_root'
         and probe.get('new_glacier_real_valid_requests') == 6, 'actual_public_fixture_boundary_changed')
    boundary = probe.get('backend_error_boundary', {})
    need(all(boundary.get(x) is True for x in ('explicitly_injected_after_numerical_probe',
         'valid_request_error_propagated_unchanged', 'injected_error_is_a_boundary_test_not_a_model_failure'))
         and boundary.get('numeric_inference_error_suppressed') is False,
         'actual_backend_exception_boundary_missing')
    need(probe.get('full_CV_or_400_or_Kaggle_completed') is False
         and probe.get('old_contexts_recomputed_or_relabelled_here') is False,
         'probe_must_not_claim_CV_or_historical_rerun')
    need(exit_record.get('status') == 'SUCCEEDED' and exit_record.get('exit_code') == 0
         and exit_record.get('child_returncode') == 0 and exit_record.get('running') is False
         and exit_record.get('smoke_only') is True
         and exit_record.get('scientific_completion_verified') is False,
         'actual_probe_job_success_required_not_scientific_completion')
    need(compat.get('format') == 'stage5-r8-wrapper-compatibility-actual-v1'
         and compat.get('old_wrapper_sha256') == PINS['old_wrapper']
         and compat.get('new_wrapper_sha256') == PINS['new_wrapper']
         and compat.get('source_r7_inventory_sha256') == PINS['r7_inventory']
         and compat.get('source_r8_inventory_sha256') == PINS['r8_inventory'],
         'actual_compatibility_source_binding_changed')
    for field in ('actual_probe_completed', 'supported_numeric_path_unchanged',
                  'empty_author_root_is_unavailable', 'genuine_backend_errors_propagate',
                  'binding_omits_wrapper_sha256_disclosed'):
        need(compat.get(field) is True, 'actual_compatibility_contract_missing:' + field)
    scope = compat.get('scope')
    need(isinstance(scope, dict) and scope.get('training_or_indices_rebuilt') is False
         and scope.get('full_CV_or_native400_or_Kaggle_success_claimed') is False
         and all(isinstance(scope.get(k), str) and scope[k].strip() for k in
                 ('supported_numeric_claim', 'error_boundary', 'unavailable_case', 'old_contexts'))
         and compat.get('old_contexts_executed_under_new_wrapper') is False,
         'actual_finite_compatibility_scope_dict_required')
    need(compat.get('unchanged_source_files') == FIXED_CORE
         and compat.get('checkpoint_sha256') == WEIGHTS, 'compatibility_core_or_weights_changed')


def producer(receipt, inputs, scope):
    return {'kind': 'producer_metadata', 'receipt': {k: receipt[k] for k in ('path', 'sha256', 'size_bytes')},
            'output_is_receipt_bytes': True, 'output_sha_patterns': [],
            'inputs': [{'sha_pattern': p, 'category': c} for p, c in inputs],
            'source_evidence_scope': scope}


def matches(document, expression):
    """The reviewer's explicit RFC6901 one-level wildcard semantics."""
    need(expression == '' or (isinstance(expression, str) and expression.startswith('/')),
         'explicit_inventory_member_pointer_required')
    states = [('', document)]
    for encoded in expression.split('/')[1:] if expression else []:
        key = encoded.replace('~1', '/').replace('~0', '~')
        following = []
        for prefix, value in states:
            if key == '*':
                values = enumerate(value) if isinstance(value, list) else value.items() if isinstance(value, dict) else []
                for k, v in values:
                    escaped = str(k).replace('~', '~0').replace('/', '~1')
                    following.append((prefix + '/' + escaped, v))
            else:
                v = value[int(key)] if isinstance(value, list) else value[key]
                following.append((prefix + '/' + encoded, v))
        states = following
    return states


def existing_authored_code(context, base_path, digest):
    """Reuse an actually verified prior code member, never add a competing claim."""
    found = []
    for inventory in context['inventories']:
        if inventory.get('author') != 'project_authored':
            continue
        descriptor = inventory['artifact']
        p = Path(descriptor['path'])
        if not p.is_absolute():
            p = Path(base_path).parent / p
        artifact(p, descriptor['sha256'], descriptor.get('size_bytes'))
        document = read(p)
        for pointer, member_sha in matches(document, inventory['member_sha_pattern']):
            if member_sha != digest:
                continue
            direct = inventory.get('mapping_values_are_digests') is True
            suffix = '/' + inventory.get('sha_field', 'sha256')
            need(direct or pointer.endswith(suffix), 'registered_inventory_digest_pointer_invalid')
            prefix = pointer if direct else pointer[:-len(suffix)]
            if inventory.get('path_from_mapping_key'):
                name = prefix.rsplit('/', 1)[-1].replace('~1', '/').replace('~0', '~')
            else:
                name = matches(document, prefix + '/' + inventory.get('path_field', 'path'))[0][1]
            if inventory.get('member_path_regex') and re.fullmatch(inventory['member_path_regex'], name) is None:
                continue
            need(isinstance(name, str) and name.endswith('.py'), 'compatibility_generator_prior_origin_must_be_code')
            found.append({'inventory': copy.deepcopy(inventory), 'member_sha_pointer': pointer, 'member_path': name})
    return found


def prepare(args):
    original_desc = artifact(args.original_fragment, PINS['original_fragment'])
    original = read(args.original_fragment)
    base_desc = artifact(args.base_context)
    context = read(args.base_context)
    need(isinstance(context, dict) and 'stage5_r8_recovery' not in context,
         'unmodified_base_context_without_existing_R8_adoption_required')
    for field in ('inventories', 'producers'):
        need(isinstance(context.get(field), list), 'actual_context_list_required:' + field)
    need(isinstance(context.get('source_registry'), dict)
         and any(row.get('sha256') == PINS['public_fixture'] for row in context['source_registry'].values()),
         'preserved_reviewed_public_MSG4M_source_required')
    rows = original.get('assets')
    need(isinstance(rows, list) and len(rows) == 21, 'original_exact_21_assets_required')
    seen = set()
    for row in rows:
        name = safe(row.get('path'))
        need(name not in seen and row.get('role') in {'proof', 'license', 'license_and_provenance'},
             'duplicate_or_invalid_original_evidence_role')
        seen.add(name)
        artifact(row.get('source', ''), row.get('sha256'), row.get('size_bytes'))
    need(any(x['path'] == 'provenance/COMPLIANCE_AUDIT.md' and x['sha256'] == PINS['compliance'] for x in rows),
         'original_compliance_58c_must_be_preserved')
    r7 = artifact(args.r7_inventory, PINS['r7_inventory'])
    r8 = artifact(args.r8_inventory, PINS['r8_inventory'])
    old, new = read(args.r7_inventory), read(args.r8_inventory)
    need(isinstance(old, dict) and isinstance(new, dict) and len(old) == 345 and len(new) == 347
         and set(old) <= set(new) and set(new) - set(old) == {SNAPSHOT, PROBE_CODE},
         'exact_sealed_R7_to_R8_two_addition_topology_required')
    need(old[WRAPPER]['sha256'] == PINS['old_wrapper'] and new[WRAPPER]['sha256'] == PINS['new_wrapper'],
         'actual_single_wrapper_delta_required')
    for name, row in old.items():
        need(name == WRAPPER or row == new[name], 'unrelated_R7_member_changed')
    project = Path(args.r8_source)
    need(project.is_absolute() and project.is_dir(), 'actual_R8_project_root_required')
    for name, row in new.items():
        need(name.startswith('casmi26/'), 'exact_R8_member_prefix_required')
        relative = safe(name[len('casmi26/'):])
        artifact(project / relative, row['sha256'], row.get('size_bytes', row.get('bytes')))
    for name, digest in FIXED_CORE.items():
        need(new['casmi26/' + name]['sha256'] == digest, 'R8_fixed_core_must_remain_original')
    snapshot = artifact(project / SNAPSHOT[len('casmi26/'):], PINS['old_wrapper'])
    probe_code = artifact(project / PROBE_CODE[len('casmi26/'):], PINS['probe_code'])
    generator = artifact(args.compat_generator, PINS['compat_generator'])
    compat = artifact(args.compatibility, PINS['compatibility'])
    probe = artifact(args.probe, PINS['probe'])
    probe_exit = artifact(args.probe_exit, PINS['probe_exit'])
    compat_doc, probe_doc, exit_doc = read(args.compatibility), read(args.probe), read(args.probe_exit)
    validate_probe(probe_doc, compat_doc, exit_doc)
    for actual, field in ((probe, 'actual_probe'), (probe_exit, 'actual_probe_job_exit'),
                          (probe_code, 'actual_probe_source'), (generator, 'compatibility_generator')):
        linked(actual, compat_doc.get(field))
    recovery = {'original_evidence_fragment': original_desc,
        'source_r7_inventory': r7, 'source_inventory': r8,
        'allowed_r8_source_additions': sorted([SNAPSHOT, PROBE_CODE]),
        'compatibility_receipt': proof(compat, 'proofs/stage5_r8_wrapper_compatibility_actual.json'),
        'actual_probe': proof(probe, 'proofs/stage5_r8_forward_root_probe_actual.json'),
        'old_wrapper_snapshot': proof(snapshot, 'proofs/stage5_forward_sim_wrapper_before_root_guard.py'),
        'actual_probe_code': proof(probe_code, 'proofs/probe_stage5_root_guard_gpu_v1.py'),
        'compatibility_generator': proof(generator, 'proofs/write_r8_compatibility_actual_v1.py'),
        'actual_probe_exit': probe_exit,
        'proof_producers': {}}
    recovery['proof_producers'] = {
        'actual_probe': producer(probe, [('/old_wrapper_sha256', 'code'), ('/new_wrapper_sha256', 'code'),
             ('/probe_source_sha256', 'code'), ('/unchanged_source_files/*', 'code'),
             ('/checkpoint_sha256/*', 'model'), ('/unsupported_root/public_source_sha256', 'data')],
             'Actual uncached finite CUDA probe using a public MSG4M fixture; no CV/native400/Kaggle completion.'),
        'compatibility_receipt': producer(compat, [('/old_wrapper_sha256', 'code'), ('/new_wrapper_sha256', 'code'),
             ('/compatibility_generator/sha256', 'code'), ('/actual_probe/sha256', 'data')],
             'Actual compatibility-metadata producer bound to its own source and completed finite public CUDA probe; historical contexts retain original execution provenance.')}
    fragment = copy.deepcopy(original)
    for key in ('compatibility_receipt', 'actual_probe', 'old_wrapper_snapshot', 'actual_probe_code', 'compatibility_generator'):
        row = recovery[key]
        need(row['bundle_path'] not in seen, 'new_proof_destination_collides_with_original_evidence')
        seen.add(row['bundle_path'])
        fragment['assets'].append({'path': row['bundle_path'], 'role': 'proof', 'source': row['path'],
                                   'sha256': row['sha256'], 'size_bytes': row['size_bytes']})
    need(fragment['assets'][:21] == rows and len(fragment['assets']) == 26,
         'original_rows_not_preserved_or_expanded_roster_wrong')
    fragment.update(stage5_r8_recovery=recovery, original_21_fragment=original_desc,
        original_21_rows_preserved_exactly=True, all_26_remote_full_sha_verified=True,
        full_CV_or_native400_or_Kaggle_success_claimed=False,
        source_context_R8_finalizer_registration_pending=True)
    code_inventory = {'format': 'stage5-r8-compatibility-generator-code-inventory-v1',
        'members': [{'path': 'operator/write_r8_compatibility_actual_v1.py',
                     'sha256': generator['sha256'], 'size_bytes': generator['size_bytes'], 'source': generator['path']}]}
    result_context = copy.deepcopy(context)
    result_context['stage5_r8_recovery'] = copy.deepcopy(recovery)
    inventory_bytes = json_bytes(code_inventory)
    inventory_path = Path(args.output_code_inventory)
    inventory_desc = {'path': str(inventory_path), 'sha256': hashlib.sha256(inventory_bytes).hexdigest(),
                      'size_bytes': len(inventory_bytes)}
    previous_code = existing_authored_code(context, args.base_context, generator['sha256'])
    if not previous_code:
        result_context['inventories'].append({'artifact': inventory_desc, 'author': 'project_authored',
            'member_sha_pattern': '/members/*/sha256', 'path_field': 'path'})
    need(result_context['inventories'][:len(context['inventories'])] == context['inventories']
         and result_context['producers'] == context['producers']
         and result_context['source_registry'] == context['source_registry'],
         'base_registry_inventory_or_producer_prefix_changed')
    # The finalizer registers R8inventory and both producers after it has measured
    # these proofs in dev. Registering them here would create duplicate candidates.
    for field in context:
        if field != 'inventories':
            need(result_context[field] == context[field], 'original_context_field_changed')
    receipt = {'status': 'ACTUAL_R8_EXPANDED_EVIDENCE_INPUTS_VERIFIED_NOT_SCIENTIFIC_COMPLETION',
        'original_fragment': original_desc, 'base_context': base_desc,
        'original_rows_preserved': 21, 'actual_expanded_rows': 26,
        'actual_R8_source_members_full_sha_verified': len(new),
        'original_context_lists_preserved_as_prefix': True,
        'R8_inventory_and_two_producers_registration': 'pending_downstream_actual_dev_finalizer',
        'compatibility_generator_inventory': inventory_desc,
        'compatibility_generator_prior_registered_members': previous_code,
        'compatibility_generator_inventory_appended': not bool(previous_code),
        'full_CV_or_native400_or_Kaggle_success_claimed': False}
    return fragment, result_context, code_inventory, receipt


def json_bytes(document):
    return (json.dumps(document, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def write_new(path, data):
    path = Path(path)
    need(path.is_absolute() and not path.exists() and not path.is_symlink(), 'fresh_absolute_output_required')
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('original-fragment', 'base-context', 'compatibility', 'probe', 'probe-exit',
                  'r7-inventory', 'r8-inventory', 'r8-source', 'compat-generator',
                  'output-fragment', 'output-context', 'output-code-inventory'):
        parser.add_argument('--' + field, required=True, type=Path)
    args = parser.parse_args(argv)
    os.umask(0o077)
    outputs = [args.output_fragment, args.output_context, args.output_code_inventory,
               Path(str(args.output_context) + '.receipt.json')]
    need(len({str(x) for x in outputs}) == 4 and all(x.is_absolute() and not x.exists() and not x.is_symlink() for x in outputs),
         'all_outputs_must_be_distinct_fresh_absolute_paths')
    fragment, context, inventory, receipt = prepare(args)
    # Verify all inputs first; any later I/O failure retains explicit partial
    # outputs and is not an automatically resumable or successful preparation.
    write_new(args.output_code_inventory, json_bytes(inventory))
    write_new(args.output_fragment, json_bytes(fragment))
    write_new(args.output_context, json_bytes(context))
    receipt['output_fragment'] = artifact(args.output_fragment)
    receipt['output_context'] = artifact(args.output_context)
    write_new(outputs[3], json_bytes(receipt))
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
