#!/usr/bin/env python3
"""Generate a fresh R8 finalizer from the exact reviewed historical source.

Preparation only: no remote, API, Git, model imports, or execution of a produced
finalizer. Original source and old terminal evidence are never rewritten.
The new source context must independently register actual R8 inventory and
compatibility proof; this builder does not invent that evidence.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re

ORIGINAL_SHA256 = '785afdf0ec2a8bfbff2cd591735ebbb6ccd5ef9ab3f4e48701edd1fdfc83983d'
OLD_EVAL_WRAPPER = 'a80d359866637bb4889226e907debdf9cc9f1b996282d856a8402579c2c1b20a'
OLD_EVAL_PLAN = 'a951a0f5ea7ad6ebe3fba6f96d5ba51ae9b430ffe54a7b755d3975f8f03cf95f'
OLD_RUNTIME_WRAPPER = 'e5937dfc09d477b93e84e94422897bbf7dd762a1dbf143ff75aede156a3c3268'
OLD_RUNTIME_PLAN = '444d4eb915a39e69e19fe40a1fd4c26969b655009e79faf914f0dd8b515b2ec9'
OLD_FORWARD_WRAPPER = 'c3881ed8bc8fda9882e2822a6763a3084fe43b49c2ecbfaa9875b36aeda96037'
HASH_KEYS = ('eval_wrapper_sha256', 'eval_plan_sha256', 'runtime_wrapper_sha256',
             'runtime_plan_sha256', 'forward_wrapper_sha256')
HEX = re.compile(r'[a-f0-9]{64}')

# Inserted into a generated NEW finalizer. These checks add provenance gates;
# none replace or relax the unchanged scientific/source/license resolver.
RECOVERY_GUARD = r'''

R8_OLD_WRAPPER = __OLD_WRAPPER_LITERAL__
R8_NEW_WRAPPER = __NEW_WRAPPER_LITERAL__
R8_R7_INVENTORY = '926007d95323e743154e6d65ea55b08d9f5f947e5630f57ea10ddcb8a6a63265'
R8_PROBE_SOURCE = 'bfbb5ff16ec9db744eee9a544d98c1e7096d745d19cda7a7ea46b5907dccd8d0'
R8_FIXED_CORE = {
 'src/pipeline/stage5_evaluation.py':'b35335e253b7fbbfb7d3c086d2ced52056c28bc3cc7b175eacfd49eb09b5b808',
 'src/inference/stage5_runtime.py':'56dd03a2685ee5e4c2b70a91dbab632cce4c2707aac19c11d0b857a82ae9d35f',
 'src/pipeline/stage5_features.py':'41ec1fa96c37f3075c5731e330ae0eccfde52f6bf000506e005e4dc936e12183',
 'src/models/stage5_iceberg_tensor.py':'7cc84bd8711a696aa224c62a56f149af56616334545fb8908be88bd32c7c1353',
 'src/models/stage5_glacier_tensor.py':'f03f771403816719ce30aff22ece440c6cbd54964e1e55153e90124f3f3cc716',
 'src/reranker/stage5_ranker.py':'8d0153300d291873f0cb956b21198b90e98603163c5306c494d3fb1224bc0ee0'}

def r8_descriptor(row):
 need(isinstance(row,dict) and Path(row.get('path','')).is_absolute()
  and HEX.fullmatch(row.get('sha256','')) and type(row.get('size_bytes')) is int,
  'R8_actual_full_descriptor_required')
 p=Path(row['path']);need(p.is_file() and not p.is_symlink()
  and p.stat().st_size==row['size_bytes'] and sha(p)==row['sha256'],
  'R8_actual_descriptor_bytes_changed')
 return p

def r8_measured_proof(a,row,rows,declared):
 p=r8_descriptor(row);name=row.get('bundle_path');safe(name)
 need(name in rows and rows[name].get('role')=='proof' and name in declared,
  'R8_compatibility_evidence_must_be_measured_dev_proof')
 d=declared[name];r=rows[name]
 need(Path(d.get('source','')).resolve()==p.resolve()
  and d.get('role')==r.get('role')=='proof'
  and d.get('sha256')==r.get('sha256')==row['sha256']
  and d.get('size_bytes')==r.get('size_bytes')==row['size_bytes']
  and sha(a.dev_bundle/name)==row['sha256'],
  'R8_measured_proof_exact_source_SHA_size_required')
 return p

def r8_probe_checks(probe,forward_identity):
 need(probe.get('format')=='casmi26-stage5-forward-root-admissibility-probe-v1'
  and probe.get('status')=='ACTUAL_CUDA_FORWARD_ROOT_GUARD_COMPATIBILITY_VERIFIED'
  and probe.get('actual_cuda') is True and probe.get('torch_snapshot_preserved') is True
  and probe.get('source_delta_scope_validated') is True
  and set(probe.get('real_forward_channels',[]))=={'iceberg','glacier'}
  and probe.get('old_wrapper_sha256')==R8_OLD_WRAPPER
  and probe.get('new_wrapper_sha256')==R8_NEW_WRAPPER,
  'R8_actual_CUDA_probe_and_source_delta_required')
 need(probe.get('probe_source_sha256')==R8_PROBE_SOURCE
  and probe.get('rdkit_version')=='2026.03.3',
  'R8_actual_probe_source_hash_required')
 unchanged=probe.get('unchanged_source_files',{})
 need(all(unchanged.get(k)==h for k,h in R8_FIXED_CORE.items()),
  'R8_probe_fixed_core_SHA_mismatch')
 need(probe.get('source_commit')=='e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6'
  and probe.get('source_tree_sha256')=='9e03117d6e375948d2dddd36ac86a61327b63c40bc544028b2a138c39d24dbe7'
  and probe.get('source_license_sha256')=='611892e1b74471385c70d627fbc8466ba143ff6e92a17e32e9d937da67c62d0c',
  'R8_author_source_identity_must_remain_original')
 expected_weights={'2752e31fb7acbc51ce7c7b4de089fd57dbb66ce93349a4fb8521108ffc933109',
  'b0d87deabc470dfa8379287f443067cfc2bec4999f17ef0f507702b3e4640b5b',
  '59c8d1d7f8838fda53282bed99af3988d070f1c9928a4d78d8a96b4d7265dd2a'}
 weights=probe.get('checkpoint_sha256',{})
 need(isinstance(weights,dict) and len(weights)==3 and set(weights.values())==expected_weights,
  'R8_three_original_checkpoint_SHA_required')
 fingerprints=probe.get('model_fingerprints',{})
 need(fingerprints.get('old')==fingerprints.get('new')==forward_identity
  and set(forward_identity)=={'iceberg','glacier'},
  'R8_original_actual_model_fingerprints_must_match_dev')
 numeric=probe.get('valid_cuda_comparison',{})
 need(numeric.get('channel')=='iceberg' and numeric.get('requests')==6 and numeric.get('all_close') is True
  and numeric.get('raw_smiles_unchanged') is True and numeric.get('numeric_cache_used') is False,
  'R8_real_six_request_uncached_CUDA_parity_required')
 need(probe.get('new_glacier_real_valid_requests')==6,
  'R8_six_actual_new_GLACIER_controls_required_not_old_new_GLACIER_parity')
 root=probe.get('unsupported_root',{})
 need(root.get('source')=='public_MSG4M_not_CASMI' and root.get('raw_atoms')==16
  and root.get('author_root_atoms')==0 and root.get('old_backend_failed_as_expected') is True
  and root.get('new_iceberg_available') is False
  and root.get('new_reason')=='iceberg_empty_author_root'
  and root.get('new_glacier_available') is True
  and root.get('public_source_sha256')=='1f8ca23530d594836a29f7b07daff3698b558135604d957d3c5d82b58ff95e5f'
  and root.get('public_source_line')==46779,
  'R8_public_counterexample_not_actual_failed_CASMI_request_required')
 boundary=probe.get('backend_error_boundary',{})
 need(boundary.get('explicitly_injected_after_numerical_probe') is True
  and boundary.get('valid_request_error_propagated_unchanged') is True
  and boundary.get('injected_error_is_a_boundary_test_not_a_model_failure') is True
  and boundary.get('numeric_inference_error_suppressed') is False,
  'R8_actual_reviewed_probe_fault_injection_boundary_required')

def verify_r8_recovery(a,context,rows,declared):
 d=context.get('stage5_r8_recovery')
 need(isinstance(d,dict),'R8_explicit_recovery_source_context_required')
 old_path=r8_descriptor(d.get('source_r7_inventory'))
 new_path=r8_descriptor(d.get('source_inventory'))
 need(sha(old_path)==R8_R7_INVENTORY,'R8_original_sealed_R7_inventory_required')
 compat_path=r8_measured_proof(a,d.get('compatibility_receipt'),rows,declared)
 probe_path=r8_measured_proof(a,d.get('actual_probe'),rows,declared)
 snapshot=r8_measured_proof(a,d.get('old_wrapper_snapshot'),rows,declared)
 need(sha(snapshot)==R8_OLD_WRAPPER,'R8_historical_wrapper_snapshot_must_be_original_bytes')
 compat=read(compat_path);probe=read(probe_path)
 need(compat.get('format')=='stage5-r8-wrapper-compatibility-actual-v1'
  and compat.get('old_wrapper_sha256')==R8_OLD_WRAPPER
  and compat.get('new_wrapper_sha256')==R8_NEW_WRAPPER
  and compat.get('source_r7_inventory_sha256')==sha(old_path)
  and compat.get('source_r8_inventory_sha256')==sha(new_path),
  'R8_compatibility_exact_wrapper_and_inventory_binding_required')
 for key in ('actual_probe_completed','supported_numeric_path_unchanged',
  'empty_author_root_is_unavailable','genuine_backend_errors_propagate',
  'binding_omits_wrapper_sha256_disclosed'):
  need(compat.get(key) is True,'R8_compatibility_contract_missing:'+key)
 need(compat.get('old_contexts_executed_under_new_wrapper') is False,
  'R8_historical_contexts_must_not_be_relabelled_new_execution')
 bounded=compat.get('scope')
 need(isinstance(bounded,str) and bounded.strip(),
  'R8_finite_probe_and_unchanged_numeric_path_scope_must_be_disclosed')
 actual=compat.get('actual_probe',{})
 need(Path(actual.get('path','')).resolve()==probe_path.resolve()
  and actual.get('sha256')==sha(probe_path),'R8_compatibility_must_pin_actual_probe_bytes')
 old,new=read(old_path),read(new_path)
 need(set(old)<=set(new),'R8_cannot_delete_original_R7_source_members')
 additions=set(new)-set(old);allowed=d.get('allowed_r8_source_additions')
 need(isinstance(allowed,list) and len(allowed)==len(set(allowed))
  and additions==set(allowed)
  and additions=={'casmi26/docs/source_snapshots/stage5_forward_sim_wrapper_before_root_guard.py'},
  'R8_only_explicit_historical_snapshot_source_addition_allowed')
 wrapper='casmi26/src/models/forward_sim_wrapper.py'
 need(old.get(wrapper,{}).get('sha256')==R8_OLD_WRAPPER
  and new.get(wrapper,{}).get('sha256')==R8_NEW_WRAPPER,
  'R8_only_actual_wrapper_delta_may_replace_original_member')
 for name,entry in old.items():
  if name!=wrapper:need(new[name]==entry,'R8_changed_unrelated_original_R7_source:'+name)
 for name,entry in new.items():
  need(name.startswith('casmi26/'),'R8_inventory_member_prefix_required')
  relative=name[len('casmi26/'):];safe(relative);p=a.source_project/relative
  need(p.is_file() and not p.is_symlink()
   and p.stat().st_size==entry.get('size_bytes',entry.get('bytes')) and sha(p)==entry['sha256'],
   'R8_actual_frozen_source_inventory_bytes_changed:'+name)
 need(new[next(iter(additions))]['sha256']==sha(snapshot),
  'R8_snapshot_inventory_must_match_measured_proof')
 for name,h in R8_FIXED_CORE.items():
  need(new.get('casmi26/'+name,{}).get('sha256')==h,
   'R8_fixed_core_must_remain_original:'+name)
 runtime=read(a.dev_bundle/'runtime_config.json')
 r8_probe_checks(probe,runtime['model_score_binding']['forward_checkpoints_sha256'])
 producers=d.get('proof_producers')
 need(isinstance(producers,dict) and set(producers)=={'actual_probe','compatibility_receipt'},
  'R8_explicit_actual_proof_producer_descriptors_required')
 for name in ('actual_probe','compatibility_receipt'):
  descriptor=producers[name];asset=d[name]
  need(descriptor.get('kind')=='producer_metadata' and descriptor.get('output_is_receipt_bytes') is True
   and descriptor.get('receipt',{}).get('sha256')==asset['sha256']
   and Path(descriptor.get('receipt',{}).get('path','')).resolve()==Path(asset['path']).resolve(),
   'R8_proof_producer_must_bind_exact_measured_receipt')
  inputs=descriptor.get('inputs',[])
  required={('/old_wrapper_sha256','code'),('/new_wrapper_sha256','code')}
  if name=='actual_probe':required|={('/probe_source_sha256','code'),('/unchanged_source_files/*','code'),('/checkpoint_sha256/*','model'),('/unsupported_root/public_source_sha256','data')}
  else:required.add(('/actual_probe/sha256','data'))
  observed={(x.get('sha_pattern'),x.get('category')) for x in inputs}
  need(required<=observed and {'data','code'}<={x.get('category') for x in inputs},
   'R8_proof_real_data_code_and_model_lineage_required')
  context.setdefault('producers',[]).append(descriptor)
 context.setdefault('inventories',[]).append({'artifact':d['source_inventory'],
  'author':'project_authored','member_sha_pattern':'/*/sha256','path_from_mapping_key':True})
 # Keep all original registry entries, inventories, model/data producers, and
 # the original three scientific_disclosures untouched. Independent closure
 # still rejects missing source/fixture/probe producer lineage.
 return {'R8_inventory_sha256':sha(new_path),'compatibility_receipt':evidence(compat_path),
  'actual_probe':evidence(probe_path),'old_wrapper_snapshot':evidence(snapshot),
  'historical_contexts_relabelled_as_new_execution':False}

'''


def need(value, reason):
    if not value:
        raise ValueError(reason)


def replace_exact(source, old, new, count):
    need(source.count(old) == count, 'original_literal_count_changed:' + old)
    return source.replace(old, new)


def build(source_text, pins):
    """Return new source only after authenticating the original and all pins.

    Required pins: five HASH_KEYS plus eval_phase_id/runtime_phase_id. Each new
    phase and hash must differ from the original; old failed jobs stay immutable.
    """
    need(hashlib.sha256(source_text.encode()).hexdigest() == ORIGINAL_SHA256,
         'exact_original_finalizer_source_required')
    for key in HASH_KEYS:
        need(isinstance(pins.get(key), str) and HEX.fullmatch(pins[key])
             and pins[key] != '0' * 64, 'actual_new_hash_pin_required:' + key)
    need(re.fullmatch(r'stage5-r8-eval-[a-z0-9-]{1,35}', pins.get('eval_phase_id', '')),
         'fresh_R8_eval_phase_required')
    need(re.fullmatch(r'stage5-r8-release-runtime-[a-z0-9-]{1,35}',
                      pins.get('runtime_phase_id', '')), 'fresh_R8_runtime_phase_required')
    replacements = [
        (OLD_EVAL_WRAPPER, pins['eval_wrapper_sha256'], 1),
        (OLD_EVAL_PLAN, pins['eval_plan_sha256'], 1),
        (OLD_RUNTIME_WRAPPER, pins['runtime_wrapper_sha256'], 1),
        (OLD_RUNTIME_PLAN, pins['runtime_plan_sha256'], 1),
        (OLD_FORWARD_WRAPPER, pins['forward_wrapper_sha256'], 1),
        ('stage5-r6-eval-v2-evaluate', pins['eval_phase_id'] + '-evaluate', 3),
        ('stage5-r7-release-runtime-v1-native400', pins['runtime_phase_id'] + '-native400', 1),
    ]
    result = source_text
    for old, new, count in replacements:
        need(old != new, 'historical_failed_scope_cannot_be_reused:' + old)
        result = replace_exact(result, old, new, count)
    guard = RECOVERY_GUARD.replace('__OLD_WRAPPER_LITERAL__', repr(OLD_FORWARD_WRAPPER))
    guard = guard.replace('__NEW_WRAPPER_LITERAL__', repr(pins['forward_wrapper_sha256']))
    result = replace_exact(result, 'def complete(a):', guard + '\ndef complete(a):', 1)
    needle = "need(not a.output.exists(),'fresh_source_context_output_required');context,manifest,spec,rows,declared=verify_actual_inputs(a)"
    result = replace_exact(result, needle,
        needle + '\n recovery=verify_r8_recovery(a,context,rows,declared)', 1)
    result = replace_exact(result, "'core_known_candidates_preserved':len(known),",
        "'core_known_candidates_preserved':len(known),'R8_recovery_binding':recovery,", 1)
    ast.parse(result)
    return result


def write_new(path, raw):
    path = Path(path)
    need(not path.exists(), 'preserve_existing_finalizer_or_receipt_choose_new_output')
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open('xb') as stream:
        os.chmod(path, 0o600)
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--pins', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    os.umask(0o077)
    pins = json.loads(args.pins.read_text())
    body = build(args.original.read_text(), pins).encode()
    write_new(args.output, body)
    receipt = {'status': 'R8_FINALIZER_SOURCE_GENERATED_NOT_EXECUTED',
               'original_finalizer_sha256': ORIGINAL_SHA256,
               'generated_finalizer_sha256': hashlib.sha256(body).hexdigest(),
               'pins': pins, 'source_context_registration_required': True,
               'compatibility_or_scientific_success_claimed': False,
               'actual_R8_source_inventory_or_compatibility_receipt_created': False}
    write_new(str(args.output) + '.generation_receipt.json',
              (json.dumps(receipt, sort_keys=True, indent=2) + '\n').encode())
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
