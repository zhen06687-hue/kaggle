#!/usr/bin/env python3
"""Add structured-scope validation to a NEW R8 finalizer; preserve v1/v2.

This local source builder never edits the actual compatibility receipt, old
finalizers/builders, or an active evaluation plan. It retains v2's exact347
source topology, actual helper pin, all proof checks and source-closure rules.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path

BASE_V2_SHA256='8e952e163dcfe732bea3eb175c28ab0350d700f90f2121f8ecb7bc3e8db07af5'
BASE_V2_PATH=Path(__file__).with_name('stage5_recovery_finalizer_builder_v2.py')
ACTUAL_COMPATIBILITY_SHA256='42d64103c9e212decbbcd531bd5e6af2dcd72c8c108b693ff3c551e08bba0e4a'

STRUCTURED_SCOPE_GUARD=r'''
def r8_structured_scope_checks(bounded):
 text_fields=('supported_numeric_claim','error_boundary','unavailable_case','old_contexts')
 false_fields=('training_or_indices_rebuilt','full_CV_or_native400_or_Kaggle_success_claimed')
 need(isinstance(bounded,dict) and set(bounded)==set(text_fields+false_fields),
  'R8_exact_six_field_structured_scope_required')
 for key in text_fields:
  need(isinstance(bounded[key],str) and bounded[key].strip(),
   'R8_nonempty_bounded_scope_explanation_required:'+key)
 for key in false_fields:
  need(bounded[key] is False,'R8_scope_cannot_claim_rebuild_or_later_success:'+key)
 return bounded

'''

def need(value,reason):
    if not value:raise ValueError(reason)

def base():
    p=BASE_V2_PATH
    need(p.is_file() and not p.is_symlink()
        and hashlib.sha256(p.read_bytes()).hexdigest()==BASE_V2_SHA256,
        'sealed_v2_finalizer_builder_SHA_required')
    spec=importlib.util.spec_from_file_location('sealed_r8_finalizer_builder_v2_for_v3',p)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def build(source_text,pins):
    v2=base();v1=v2.base();source=v2.build(source_text,pins)
    source=v1.replace_exact(source,'def r8_descriptor(row):',
        STRUCTURED_SCOPE_GUARD+'\ndef r8_descriptor(row):',1)
    old=""" bounded=compat.get('scope')
 need(isinstance(bounded,str) and bounded.strip(),
  'R8_finite_probe_and_unchanged_numeric_path_scope_must_be_disclosed')"""
    source=v1.replace_exact(source,old," r8_structured_scope_checks(compat.get('scope'))",1)
    ast.parse(source);return source

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original',type=Path,required=True)
    p.add_argument('--pins',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(argv);os.umask(0o077)
    pins=json.loads(a.pins.read_text());body=build(a.original.read_text(),pins).encode()
    v2=base();v1=v2.base();v1.write_new(a.output,body)
    receipt={'status':'R8_FINALIZER_V3_SOURCE_GENERATED_NOT_EXECUTED',
        'sealed_v2_builder_sha256':BASE_V2_SHA256,'original_finalizer_sha256':v1.ORIGINAL_SHA256,
        'generated_finalizer_sha256':hashlib.sha256(body).hexdigest(),
        'actual_exact_source_additions':v2.additions(pins),
        'actual_Root_frozen_R8_inventory_sha256':v2.R8_INVENTORY_SHA256,
        'release_helper_sha256':pins['release_helper_sha256'],
        'scope_contract':'exact_four_nonempty_explanations_and_two_explicit_false_fields',
        'actual_compatibility_receipt_changed':False,'source_context_registration_required':True,
        'compatibility_or_scientific_success_claimed':False}
    v1.write_new(str(a.output)+'.generation_receipt.json',
        (json.dumps(receipt,sort_keys=True,indent=2)+'\n').encode())
    print(json.dumps(receipt,sort_keys=True));return 0

if __name__=='__main__':raise SystemExit(main())
