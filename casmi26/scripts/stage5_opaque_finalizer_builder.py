#!/usr/bin/env python3
"""Prepare a NEW opaque-layout finalizer from the immutable actual 4eed source.

Pure generation only. New runtime-v4/operator/plan/dev-builder pins must be
actual; this file never trains, runs inference, calls API, or rewrites source.
The original R8 source guard, CV lineage, true native400 checks, author records,
and independent 573d source/license gate are preserved.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re

TEMPLATE_SHA256 = '4eedc40cc90cb3f0f3fb2cb3c1654805dd18dc7cf3d55faf31544503c688fa9c'
OLD_RUNTIME_WRAPPER_SHA256 = '27e21438be733ca569341ad020ca666e0712572f46f57f8b6c5a53a0f7733225'
OLD_RUNTIME_PLAN_SHA256 = '29c2790d5d32ae8fea1f9e59da2cefa1c6e085090a71137825d23aaaf3b47f7f'
OLD_DEV_BUILDER_SHA256 = 'd3f70b9d8fd4d9548f4829b160cb9c9662b4b1b64474c48b06238d82ec6ed4af'
OLD_LEDGER = 'provenance/massbank-attributions/massbank_attribution_accepted_pool.jsonl.gz'
NEW_LEDGER = OLD_LEDGER + '.bin'
HEX = re.compile('[a-f0-9]{64}')


def need(value, reason):
    if not value:
        raise ValueError(reason)


def replace_exact(source, old, new, count=1):
    need(source.count(old) == count, 'exact_original_literal_count_required:' + old)
    return source.replace(old, new)


def build(template, pins):
    need(hashlib.sha256(template.encode()).hexdigest() == TEMPLATE_SHA256,
         'actual_immutable_4eed_finalizer_template_required')
    replacements = [
        ('runtime_wrapper_sha256', OLD_RUNTIME_WRAPPER_SHA256),
        ('runtime_plan_sha256', OLD_RUNTIME_PLAN_SHA256),
        ('dev_builder_sha256', OLD_DEV_BUILDER_SHA256),
    ]
    text = template
    for key, old in replacements:
        new = pins.get(key)
        need(isinstance(new, str) and HEX.fullmatch(new) and new not in {old, '0'*64},
             'actual_new_opaque_deployment_pin_required:' + key)
        text = replace_exact(text, old, new)
    need(pins.get('runtime_phase_id') == 'stage5-r8-release-runtime-v4',
         'Root_exact_new_runtime_v4_scope_required')
    text = replace_exact(text, 'stage5-r8-release-runtime-v3-native400',
                         'stage5-r8-release-runtime-v4-native400')

    # The main helper really copies the five fixed metadata documents into the
    # new dev-spec-stem metadata folder. Keep project_inventory's exact original
    # source-origin guard; no generic declared-source exemption is introduced.
    text = replace_exact(text, 'def massbank_credit_descriptors(a,context,rows,known):',
                         'def massbank_credit_descriptors(a,context,rows,known,declared):')
    text = replace_exact(text, 'massbank_credit_descriptors(a,context,rows,known)',
                         'massbank_credit_descriptors(a,context,rows,known,declared)')
    marker = "prefix='provenance/massbank-attributions/';folder=a.dev_bundle/prefix\n receipt=folder/'massbank_attribution_receipt.json'"
    inserted = "prefix='provenance/massbank-attributions/';folder=a.dev_bundle/prefix\n"
    inserted += " need(context.get('massbank')=={" + \
        "'ledger':" + repr(NEW_LEDGER) + "," + \
        "'notice':prefix+'MASSBANK_ATTRIBUTION_NOTICE.md'," + \
        "'receipt':prefix+'massbank_attribution_receipt.json'," + \
        "'handoff':prefix+'massbank_attribution_actual_handoff.json'}," + \
        "'exact_one_opaque_MassBank_ledger_review_mapping_required')\n"
    inserted += " receipt=folder/'massbank_attribution_receipt.json'"
    text = replace_exact(text, marker, inserted)
    old = """  info=d[key];name=prefix+info['file'];safe(name);need(Path(info['file']).name==info['file'] and name in rows,'actual_MassBank_credit_asset_missing')
  row=rows[name];file=folder/info['file'];need(row.get('role') in {'license','license_and_provenance'},'MassBank_credit_output_cannot_approve_model_or_numeric_role');need(row['sha256']==info['sha256'] and file.is_file() and not file.is_symlink()
   and file.stat().st_size==row['size_bytes'],'actual_MassBank_credit_roster_differs_from_original_receipt')"""
    new = """  info=d[key];original_name=prefix+info['file'];safe(original_name)
  need(Path(info['file']).name==info['file'],'actual_MassBank_credit_basename_required')
  if key=='ledger':
   need(original_name==__OLD_LEDGER__,'only_exact_original_MassBank_ledger_may_map_to_opaque')
   name=__NEW_LEDGER__
   need(original_name not in rows,'opaque_dev_cannot_ship_duplicate_ledger_alias')
  else:name=original_name
  need(name in rows and name in declared,'actual_MassBank_credit_asset_missing')
  row=rows[name];source=Path(declared[name].get('source',''))
  need(source.is_absolute() and source.is_file() and not source.is_symlink(),
   'opaque_MassBank_original_compressed_source_required')
  file=exact_source(a,row,declared,source)
  need(row.get('role') in {'license','license_and_provenance'} and declared[name].get('role')==row['role'],
   'MassBank_credit_output_cannot_approve_model_or_numeric_role')
  need(row['sha256']==info['sha256'] and file.stat().st_size==row['size_bytes'],
   'actual_MassBank_credit_roster_differs_from_original_receipt')"""
    new = new.replace('__OLD_LEDGER__', repr(OLD_LEDGER)).replace('__NEW_LEDGER__', repr(NEW_LEDGER))
    text = replace_exact(text, old, new)
    ast.parse(text)
    return text


def write_new(path, body):
    p = Path(path)
    need(not p.exists(), 'preserve_prior_generated_source_or_receipt')
    p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with p.open('xb') as stream:
        os.chmod(p, 0o600); stream.write(body); stream.flush(); os.fsync(stream.fileno())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--template', type=Path, required=True)
    parser.add_argument('--pins', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv); os.umask(0o077)
    pins = json.loads(args.pins.read_text()); body = build(args.template.read_text(), pins).encode()
    write_new(args.output, body)
    receipt = {'status': 'OPAQUE_DEPLOYMENT_FINALIZER_SOURCE_GENERATED_NOT_EXECUTED',
               'immutable_template_sha256': TEMPLATE_SHA256,
               'generated_source_sha256': hashlib.sha256(body).hexdigest(), 'pins': pins,
               'exact_ledger_alias': {OLD_LEDGER: NEW_LEDGER},
               'source_R9_or_scientific_code_changed': False,
               'native400_or_compliance_success_claimed': False}
    write_new(str(args.output) + '.generation_receipt.json',
              (json.dumps(receipt, sort_keys=True, indent=2) + '\n').encode())
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
