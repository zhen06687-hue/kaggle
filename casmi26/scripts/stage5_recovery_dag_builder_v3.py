#!/usr/bin/env python3
"""Prepare fresh post-CV runtime/formal v3 identities after packaging failure.

Only local source/config preparation occurs. The sealed v2 builder, old failed
plans, completed evaluation, model/helper/source pins and actual data are never
changed. A plan is not a claim that the LICENSE supplement or science finished.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re

BASE_V2_SHA='b1523806cc6110b4b339cb7236e812cdf6b1d845eee42d2709216c9e8d9074d1'
EVAL_PHASE='stage5-r8-eval-v3'
OLD_RUNTIME_PHASE='stage5-r8-release-runtime-v2'
RUNTIME_PHASE='stage5-r8-release-runtime-v3'
FORMAL_PHASE='stage5-r8-formal-close-v3'
HEX=re.compile('[0-9a-f]{64}')

def require(value,reason):
    if not value:raise ValueError(reason)

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def base():
    p=Path(__file__).with_name('stage5_recovery_dag_builder_v2.py')
    require(p.is_file() and not p.is_symlink() and sha(p)==BASE_V2_SHA,'sealed_v2_recovery_DAG_builder_SHA_required')
    s=importlib.util.spec_from_file_location('_sealed_stage5_dag_builder_v2_for_v3',p)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def build_runtime(*args,**kwargs):
    # The immutable runtime operator uses plan.phase_id/work throughout. A
    # fresh v3 plan therefore legitimately reuses identical operator bytes.
    text=base().build_runtime(*args,**kwargs)
    require(OLD_RUNTIME_PHASE not in text,'runtime_identity_must_remain_plan_driven')
    return text

def build_formal(*args,**kwargs):
    text=base().build_formal(*args,**kwargs)
    require(text.count(OLD_RUNTIME_PHASE)==4,'exact_four_prior_runtime_identity_references_required')
    return text.replace(OLD_RUNTIME_PHASE,RUNTIME_PHASE)

def attach_license_receipt(config,descriptor):
    if descriptor is None:return config
    require(isinstance(descriptor,dict) and Path(descriptor.get('path','')).is_absolute()
        and '..' not in Path(descriptor['path']).parts
        and HEX.fullmatch(descriptor.get('sha256','')) and descriptor['sha256']!='0'*64,
        'explicit_actual_LICENSE_supplement_receipt_descriptor_required')
    config['license_supplement_receipt']=json.loads(json.dumps(descriptor))
    return config

def runtime_config(*args,license_supplement_receipt=None,**kwargs):
    d=base().runtime_config(*args,**kwargs);s=Path(d['root'])/'stage5'
    d.update(phase_id=RUNTIME_PHASE,work=str(s/'release'/RUNTIME_PHASE))
    require(d['evaluation_work']==str(s/'evaluation'/EVAL_PHASE),'actual_completed_evaluation_scope_must_remain_unchanged')
    return attach_license_receipt(d,license_supplement_receipt)

def formal_config(*args,license_supplement_receipt=None,**kwargs):
    d=base().formal_config(*args,**kwargs);s=Path(d['root'])/'stage5'
    require(d['runtime_plan']['path']==str(s/'runtime/release-plans'/(RUNTIME_PHASE+'.json')),
        'actual_new_runtime_v3_plan_descriptor_required')
    d.update(phase_id=FORMAL_PHASE,work=str(s/'release'/FORMAL_PHASE),runtime_work=str(s/'release'/RUNTIME_PHASE))
    require(d['evaluation_work']==str(s/'evaluation'/EVAL_PHASE),'actual_completed_evaluation_scope_must_remain_unchanged')
    return attach_license_receipt(d,license_supplement_receipt)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind',choices=('runtime','formal'),required=True)
    p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--r8-inventory-sha256',required=True)
    p.add_argument('--runtime-sha256');p.add_argument('--runtime-plan-sha256')
    p.add_argument('--fragment-sha256',required=True);p.add_argument('--fragment-count',type=int,required=True)
    p.add_argument('--fragment-filename',required=True);p.add_argument('--release-helper-sha256',required=True)
    a=p.parse_args(argv)
    if a.kind=='runtime':text=build_runtime(a.base,a.r8_inventory_sha256,a.fragment_sha256,
        a.fragment_count,a.fragment_filename,a.release_helper_sha256)
    else:text=build_formal(a.base,a.r8_inventory_sha256,a.runtime_sha256 or '',a.runtime_plan_sha256 or '',
        a.fragment_sha256,a.fragment_count,a.fragment_filename,a.release_helper_sha256)
    result=base().base().write_new(a.output,text)
    print(json.dumps({'status':'FRESH_RUNTIME_FORMAL_V3_OPERATOR_PREPARED_ONLY','operator':result,
        'evaluation_phase_unchanged':EVAL_PHASE,'required_runtime_phase':RUNTIME_PHASE,
        'required_formal_phase':FORMAL_PHASE,'old_failed_states_changed':False,
        'jobs_launched':False,'scientific_or_LICENSE_completion_claimed':False},sort_keys=True));return 0

if __name__=='__main__':raise SystemExit(main())
