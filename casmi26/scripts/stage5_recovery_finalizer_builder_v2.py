#!/usr/bin/env python3
"""Generate a new exact-topology R8 guard; keep the sealed v1 builder intact.

Preparation only. Root selected exactly two additional source members. Both
their paths and SHA values are fixed below; no arbitrary or optional additions
are accepted. No source context, proof, or runtime success is created.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re

BASE_SHA256 = '4cc8f008037043d5de1d2f0fab1a86249085265b509420a331571f9f4ef192c3'
PROBE_SHA256 = 'bfbb5ff16ec9db744eee9a544d98c1e7096d745d19cda7a7ea46b5907dccd8d0'
SNAPSHOT_SHA256 = 'c3881ed8bc8fda9882e2822a6763a3084fe43b49c2ecbfaa9875b36aeda96037'
FORWARD_WRAPPER_SHA256 = '79680a4dade1aaa963c59ab472c06dc7ec16d0aa57ab3d8b24539ca38b6414c1'
OLD_RELEASE_HELPER_SHA256 = 'b31beeeafa6973e5a012b4c74f41d9c0fa805ae3b6e02e0a34b4ea951a26367b'
R8_INVENTORY_SHA256 = '99ec141b7f5a88eeca12fb70a5d29e8fc33237fe39e5c29cbcc40f1e1d163935'
R8_ADDITIONS = {
    'casmi26/docs/source_snapshots/stage5_forward_sim_wrapper_before_root_guard.py': SNAPSHOT_SHA256,
    'casmi26/scripts/probe_stage5_root_guard_gpu_v1.py': PROBE_SHA256,
}
BASE_PATH = Path(__file__).with_name('stage5_recovery_finalizer_builder.py')


def need(value, reason):
    if not value:
        raise ValueError(reason)


def base():
    need(BASE_PATH.is_file() and not BASE_PATH.is_symlink()
         and hashlib.sha256(BASE_PATH.read_bytes()).hexdigest() == BASE_SHA256,
         'sealed_v1_builder_SHA_required')
    spec = importlib.util.spec_from_file_location('sealed_r8_finalizer_builder_v1', BASE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def additions(pins):
    mapping = pins.get('r8_source_additions')
    need(isinstance(mapping, dict) and mapping == R8_ADDITIONS,
         'actual_exact_R8_source_additions_mapping_required')
    for name in mapping:
        p = PurePosixPath(name)
        need(isinstance(name, str) and p.as_posix() == name and not p.is_absolute()
             and '..' not in p.parts and '\\' not in name
             and name.startswith('casmi26/') and p.suffix == '.py',
             'actual_normalized_R8_added_source_path_required')
    return dict(sorted(mapping.items()))


def build(source_text, pins):
    module = base()
    expected = additions(pins)
    need(pins.get('forward_wrapper_sha256') == FORWARD_WRAPPER_SHA256,
         'Root_exact_R8_forward_wrapper_SHA_required')
    release_helper = pins.get('release_helper_sha256', '')
    need(isinstance(release_helper, str) and re.fullmatch('[a-f0-9]{64}', release_helper)
         and release_helper not in {'0'*64, OLD_RELEASE_HELPER_SHA256},
         'actual_new_portable_release_helper_SHA_required')
    source = module.build(source_text, pins)
    source = module.replace_exact(source, OLD_RELEASE_HELPER_SHA256, release_helper, 1)
    source = module.replace_exact(source, "new_path=r8_descriptor(d.get('source_inventory'))",
        "new_path=r8_descriptor(d.get('source_inventory'))\n need(sha(new_path)==" + repr(R8_INVENTORY_SHA256)
        + ",'R8_actual_Root_frozen_347_member_inventory_SHA_required')", 1)
    source = module.replace_exact(source, 'R8_FIXED_CORE = {',
        'R8_EXPECTED_ADDITIONS = ' + repr(expected) + '\nR8_FIXED_CORE = {', 1)
    old = """ need(isinstance(allowed,list) and len(allowed)==len(set(allowed))
  and additions==set(allowed)
  and additions=={'casmi26/docs/source_snapshots/stage5_forward_sim_wrapper_before_root_guard.py'},
  'R8_only_explicit_historical_snapshot_source_addition_allowed')"""
    new = """ need(isinstance(allowed,list) and len(allowed)==len(set(allowed))
  and additions==set(allowed)==set(R8_EXPECTED_ADDITIONS),
  'R8_only_Root_exact_two_reviewed_source_additions_allowed')
 for name,h in R8_EXPECTED_ADDITIONS.items():
  need(new[name].get('sha256')==h,'R8_actual_added_source_SHA_not_reviewed:'+name)"""
    source = module.replace_exact(source, old, new, 1)
    old = """ need(new[next(iter(additions))]['sha256']==sha(snapshot),
  'R8_snapshot_inventory_must_match_measured_proof')"""
    new = """ for name,h in R8_EXPECTED_ADDITIONS.items():
  if h==R8_OLD_WRAPPER:
   need(new[name]['sha256']==sha(snapshot),'R8_exact_snapshot_inventory_must_match_measured_proof')
 # The old snapshot proof and the reviewed probe source have separate exact
 # inventory members; no set iteration order selects either artifact."""
    source = module.replace_exact(source, old, new, 1)
    ast.parse(source)
    return source


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original', type=Path, required=True)
    p.add_argument('--pins', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(argv); os.umask(0o077)
    pins = json.loads(a.pins.read_text())
    body = build(a.original.read_text(), pins).encode()
    module = base(); module.write_new(a.output, body)
    receipt = {'status': 'R8_FINALIZER_V2_SOURCE_GENERATED_NOT_EXECUTED',
               'sealed_v1_builder_sha256': BASE_SHA256,
               'original_finalizer_sha256': module.ORIGINAL_SHA256,
               'generated_finalizer_sha256': hashlib.sha256(body).hexdigest(),
               'actual_exact_source_additions': additions(pins),
               'actual_Root_frozen_R8_inventory_sha256': R8_INVENTORY_SHA256,
               'release_helper_sha256': pins['release_helper_sha256'],
               'source_context_registration_required': True,
               'compatibility_or_scientific_success_claimed': False}
    module.write_new(str(a.output) + '.generation_receipt.json',
                     (json.dumps(receipt, sort_keys=True, indent=2) + '\n').encode())
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
