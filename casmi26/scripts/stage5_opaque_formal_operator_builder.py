#!/usr/bin/env python3
"""Pure generation of the fresh runtime-v4 -> formal-v6 opaque deployment DAG.

The unchanged actual 00ad operator is the sole template. Its machine_commands,
verify_machine, source/license guard, and failure/lock semantics stay intact.
No deployment, API, power, Git, or model/inference execution occurs here.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re

TEMPLATE_SHA256='00ad85b1dffa7afdda66c0d0b3743c7a440c024ee4112affe0b962d7785de9f4'
OLD_RUNTIME_WRAPPER='27e21438be733ca569341ad020ca666e0712572f46f57f8b6c5a53a0f7733225'
OLD_RUNTIME_PLAN='29c2790d5d32ae8fea1f9e59da2cefa1c6e085090a71137825d23aaaf3b47f7f'
OLD_HELPER='d3f70b9d8fd4d9548f4829b160cb9c9662b4b1b64474c48b06238d82ec6ed4af'
HEX=re.compile('[a-f0-9]{64}')


def need(value,reason):
    if not value:raise ValueError(reason)


def replace_exact(text,old,new,count=1):
    need(text.count(old)==count,'exact_original_formal_operator_literal_count_required:'+old)
    return text.replace(old,new)


def function_source(text,name):
    nodes=[n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name]
    need(len(nodes)==1,'exact_original_function_required:'+name)
    return ast.get_source_segment(text,nodes[0])


FORMAL_COMMAND='''def formal_command(plan,p):
 return [plan['python'],plan['release_helper']['path'],'--source',plan['source'],'--release-stage','formal',
  '--previous-dev-spec',str(p['dev_spec']),'--previous-dev-spec-sha256',sha(p['dev_spec']),
  '--development-bundle',str(p['dev']),'--offline400-root',str(p['native']),
  '--native400-proof',str(p['native_proof']),'--compliance',str(p['compliance']),
  '--output',str(p['formal_spec']),'--build-output',str(p['formal_bundle']),
  '--notebook',str(p['formal_notebook']),'--python',plan['python']]'''


def build(template,pins):
    need(hashlib.sha256(template.encode()).hexdigest()==TEMPLATE_SHA256,
         'actual_immutable_00ad_formal_operator_template_required')
    text=template
    for key,old in [('runtime_wrapper_sha256',OLD_RUNTIME_WRAPPER),
                    ('runtime_plan_sha256',OLD_RUNTIME_PLAN),('release_helper_sha256',OLD_HELPER)]:
        new=pins.get(key)
        need(isinstance(new,str) and HEX.fullmatch(new) and new not in {old,'0'*64},
             'actual_new_opaque_formal_dependency_pin_required:'+key)
        text=replace_exact(text,old,new)
    need(pins.get('formal_phase_id')=='stage5-r8-formal-close-v6',
         'Root_exact_fresh_formal_v6_scope_required')
    text=replace_exact(text,'stage5-r8-release-runtime-v3','stage5-r8-release-runtime-v4',4)
    old="need(re.fullmatch(r'stage5-r8-formal-close-[a-z0-9-]{1,32}',d.get('phase_id','')),'new_safe_formal_close_phase_required')"
    new="need(d.get('phase_id')=='stage5-r8-formal-close-v6','exact_fresh_opaque_formal_v6_phase_required')"
    text=replace_exact(text,old,new)
    text=replace_exact(text,function_source(template,'formal_command'),FORMAL_COMMAND)
    for name in ('machine_commands','verify_machine','verify_formal','validate_files','supervision','dependencies'):
        need(function_source(text,name)==function_source(template,name),
             'unchanged_actual_machine_audit_and_supervision_function_required:'+name)
    ast.parse(text)
    return text


def write_new(path,body):
    p=Path(path);need(not p.exists(),'preserve_previous_operator_or_generation_receipt')
    p.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    with p.open('xb') as stream:
        os.chmod(p,0o600);stream.write(body);stream.flush();os.fsync(stream.fileno())


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--template',type=Path,required=True)
    parser.add_argument('--pins',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv);os.umask(0o077)
    pins=json.loads(args.pins.read_text());body=build(args.template.read_text(),pins).encode()
    write_new(args.output,body)
    receipt={'status':'OPAQUE_FORMAL_V6_OPERATOR_SOURCE_GENERATED_NOT_LAUNCHED',
             'actual_original_operator_sha256':TEMPLATE_SHA256,
             'generated_operator_sha256':hashlib.sha256(body).hexdigest(),'pins':pins,
             'runtime_phase_id':'stage5-r8-release-runtime-v4','formal_phase_id':'stage5-r8-formal-close-v6',
             'machine_commands_and_verify_machine_unchanged':True,
             'original_science_or_previous_job_records_modified':False,
             'native400_or_compliance_or_formal_success_claimed':False,
             'API_Git_or_power_operations_performed':False}
    write_new(str(args.output)+'.generation_receipt.json',
              (json.dumps(receipt,sort_keys=True,indent=2)+'\n').encode())
    print(json.dumps(receipt,sort_keys=True));return 0


if __name__=='__main__':raise SystemExit(main())
