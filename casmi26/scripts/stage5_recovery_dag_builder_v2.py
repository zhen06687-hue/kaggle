#!/usr/bin/env python3
"""Additive R8 DAG revision for a new explicit portable-descriptor helper.

Preserves the first reviewed builder and every historical operator/plan. It
performs local preparation only; actual helper/inventory/fragment hashes must
be supplied. The actual eval candidate is unchanged.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re

BASE_SHA='44e322ef78a8346aaa5b97d78d51c6c8c05dd1f46c2ed2c79cc120b5780ae3bc'
OLD_RELEASE_HELPER='b31beeeafa6973e5a012b4c74f41d9c0fa805ae3b6e02e0a34b4ea951a26367b'
HEX=re.compile('[0-9a-f]{64}')

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def require(v,reason):
    if not v:raise ValueError(reason)

def base():
    p=Path(__file__).with_name('stage5_recovery_dag_builder.py')
    require(p.is_file() and not p.is_symlink() and sha(p)==BASE_SHA,'immutable_first_recovery_builder_changed')
    s=importlib.util.spec_from_file_location('_sealed_stage5_recovery_builder_v1',p)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def new_helper(h):
    require(isinstance(h,str) and HEX.fullmatch(h) and h not in {OLD_RELEASE_HELPER,'0'*64},
        'actual_new_portable_release_helper_SHA_required')
    return h

def replace_helper(text,h):
    new_helper(h)
    require(text.count(OLD_RELEASE_HELPER)==1,'old_exact_release_helper_pin_count_changed')
    return text.replace(OLD_RELEASE_HELPER,h)

def build_eval(path):return base().build_eval(path)

def build_runtime(path,r8_inventory_sha,fragment_sha,fragment_count,fragment_name,release_helper_sha):
    return replace_helper(base().build_runtime(path,r8_inventory_sha,fragment_sha,fragment_count,fragment_name),release_helper_sha)

def build_formal(path,r8_inventory_sha,runtime_sha,runtime_plan_sha,
                 fragment_sha,fragment_count,fragment_name,release_helper_sha):
    return replace_helper(base().build_formal(path,r8_inventory_sha,runtime_sha,runtime_plan_sha,
        fragment_sha,fragment_count,fragment_name),release_helper_sha)

def eval_config(*args,**kwargs):return base().eval_config(*args,**kwargs)

def helper_descriptor(config,h):
    new_helper(h);s=Path(config['root'])/'stage5'
    return {'path':str(s/'runtime/operator_scripts'/(h+'.py')),'sha256':h}

def runtime_config(original,operator_sha,r8_inventory_sha,fragment,release_helper_sha):
    d=base().runtime_config(original,operator_sha,r8_inventory_sha,fragment)
    d['release_helper']=helper_descriptor(d,release_helper_sha);return d

def formal_config(original,operator_sha,r8_inventory_sha,runtime_operator_sha,runtime_plan,
                  finalizer,source_context,fragment,release_helper_sha):
    d=base().formal_config(original,operator_sha,r8_inventory_sha,runtime_operator_sha,runtime_plan,
        finalizer,source_context,fragment)
    d['release_helper']=helper_descriptor(d,release_helper_sha);return d

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind',choices=('eval','runtime','formal'),required=True)
    p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--r8-inventory-sha256');p.add_argument('--runtime-sha256');p.add_argument('--runtime-plan-sha256')
    p.add_argument('--fragment-sha256');p.add_argument('--fragment-count',type=int);p.add_argument('--fragment-filename')
    p.add_argument('--release-helper-sha256')
    a=p.parse_args(argv)
    if a.kind=='eval':text=build_eval(a.base)
    elif a.kind=='runtime':text=build_runtime(a.base,a.r8_inventory_sha256 or '',a.fragment_sha256,
        a.fragment_count,a.fragment_filename,a.release_helper_sha256)
    else:text=build_formal(a.base,a.r8_inventory_sha256 or '',a.runtime_sha256 or '',a.runtime_plan_sha256 or '',
        a.fragment_sha256,a.fragment_count,a.fragment_filename,a.release_helper_sha256)
    result=base().write_new(a.output,text)
    print(json.dumps({'status':'NEW_PORTABLE_HELPER_OPERATOR_PREPARED_ONLY','operator':result,
        'old_builder_sha256':BASE_SHA,'release_helper_sha256':a.release_helper_sha256,
        'launched':False,'scientific_completion_claimed':False},sort_keys=True));return 0

if __name__=='__main__':raise SystemExit(main())
