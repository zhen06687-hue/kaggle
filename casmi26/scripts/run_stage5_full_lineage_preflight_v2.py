#!/usr/bin/env python3
"""Run the unchanged three-step machine audit against a NEW candidate context.

Root invokes this under the existing supervisor and inherited main GPU lock.
This is an independent preflight: it never launches formal jobs, rewrites a
formal plan/exit, trains a model, or operates API/Git/power.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

sys.dont_write_bytecode = True
OPERATOR_SHA256 = '00ad85b1dffa7afdda66c0d0b3743c7a440c024ee4112affe0b962d7785de9f4'
PLAN_SHA256 = '9e96553bd7989ff2940dbf92600a9e7fe178b2e7a1cd2f587c1ffa8b0bf01429'
FINALIZER_SHA256 = '4eedc40cc90cb3f0f3fb2cb3c1654805dd18dc7cf3d55faf31544503c688fa9c'
REVIEW_BUILDER_SHA256 = 'a3a95a9c5f142d7b511a6a67c64defc16b36f47adb9ca8703bf30a82716a52ff'
GATE_SHA256 = '573d4fa45d56dbe42ee10d239ce2cb211723b77bfa398af64c278d6a63c7df10'
HEX = re.compile(r'[a-f0-9]{64}')


def need(value, reason):
    if not value:
        raise ValueError(reason)


def sha(path):
    p = Path(path)
    need(p.is_file() and not p.is_symlink(), 'actual_regular_file_required')
    before = p.stat()
    with p.open('rb') as stream:
        value = hashlib.file_digest(stream, 'sha256').hexdigest()
    after = p.stat()
    need((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
         == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns),
         'input_changed_during_full_SHA')
    return value


def evidence(path):
    p = Path(path)
    return {'path': str(p), 'sha256': sha(p), 'size_bytes': p.stat().st_size}


def read(path):
    sha(path)
    value = json.loads(Path(path).read_bytes())
    need(isinstance(value, dict), 'actual_JSON_object_required')
    return value


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_new(path, value):
    p = Path(path)
    body = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    with p.open('xb') as stream:
        os.chmod(p, 0o600); stream.write(body); stream.flush(); os.fsync(stream.fileno())
    fd = os.open(p.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def load_operator(path):
    need(sha(path) == OPERATOR_SHA256, 'exact_unchanged_00ad_operator_required')
    spec = importlib.util.spec_from_file_location('stage5_actual_machine_preflight_operator', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    need(sha(module.__file__) == OPERATOR_SHA256, 'actual_loaded_operator_SHA_changed')
    return module


def clone_context_only(plan, descriptor):
    effective = copy.deepcopy(plan)
    effective['source_context'] = dict(descriptor)
    need({k: v for k, v in effective.items() if k != 'source_context'}
         == {k: v for k, v in plan.items() if k != 'source_context'},
         'only_candidate_source_context_may_change')
    return effective


def preflight_paths(module, plan, output):
    original = module.paths(plan, 'machine-gate')
    redirected = dict(original)
    redirected.update(context_work=Path(output) / 'actual-context',
                      review_work=Path(output) / 'actual-review',
                      compliance=Path(output) / 'stage5_compliance_preflight_actual.json')
    need(all(redirected[k] == original[k] for k in original
             if k not in {'context_work', 'review_work', 'compliance'}),
         'measured_dev_and_native_runtime_paths_must_stay_original')
    return redirected


def reserve_output(plan, output):
    output = Path(output)
    parent = Path(plan['root']) / 'stage5/preflight'
    need(output.is_absolute() and output.parent == parent
         and re.fullmatch(r'full-lineage-preflight-[a-z0-9-]{1,40}', output.name),
         'dedicated_fresh_full_lineage_preflight_output_required')
    need(not output.exists() and not output.is_symlink(), 'preserve_existing_preflight_choose_new_output')
    need(parent.is_dir() and not parent.is_symlink(), 'existing_actual_preflight_parent_required')
    output.mkdir(mode=0o700)
    return output


def actual_supervision(module, plan):
    supervisor = str(Path(plan['source']) / 'scripts/supervise_stage4_job.py')
    parts = Path('/proc', str(os.getppid()), 'cmdline').read_bytes().split(b'\0')
    need(supervisor.encode() in parts and b'--spec' in parts,
         'unchanged_supervisor_actual_child_required')
    index = parts.index(b'--spec')
    need(index + 1 < len(parts), 'actual_supervisor_spec_argument_required')
    spec_path = Path(os.fsdecode(parts[index + 1]))
    need(spec_path.parent == Path(plan['jobs']), 'actual_supervisor_jobs_directory_required')
    spec = module.read(spec_path)
    actual_argv = [plan['python'], *getattr(sys, 'orig_argv', [sys.executable, *sys.argv])[1:]]
    need(spec.get('command') == actual_argv
         and spec.get('cwd') == plan['source'] and spec.get('smoke_only') is False
         and spec.get('gpu_lock') == plan['gpu_lock'],
         'actual_preflight_command_scope_and_main_lock_required')
    lock = Path(plan['gpu_lock'])
    need(lock.is_file() and not lock.is_symlink(), 'actual_regular_main_GPU_lock_required')
    held = False
    for item in Path('/proc/self/fd').iterdir():
        try:
            fd = int(item.name)
            if os.path.samestat(os.fstat(fd), lock.stat()):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                held = True
                break
        except (OSError, ValueError):
            pass
    need(held, 'actual_inherited_held_main_GPU_lock_required')
    base = module.base(plan)
    digest = base.command_digest(spec)
    base.wait_running_heartbeat(spec['running'], child_pid=os.getpid(),
        supervisor_pid=os.getppid(), expected_command=digest)
    return {'job_id': spec['job_id'], 'actual_supervisor_pid': os.getppid(),
            'actual_child_pid': os.getpid(), 'command_sha256': digest,
            'spec': evidence(spec_path), 'inherited_main_GPU_lock_verified': True}


class ObservedSubprocessProxy:
    """Forward every original subprocess attribute, replacing only run."""
    def __init__(self, original, observed_run):
        self._original = original
        self.run = observed_run

    def __getattr__(self, name):
        return getattr(self._original, name)


@contextmanager
def observe_real_child_exits(module, records):
    """Observe original m.run's real subprocess result; never execute twice."""
    original = module.subprocess

    def observed(*args, **kwargs):
        started = time.monotonic()
        value = original.run(*args, **kwargs)
        records.append({'command': list(args[0]), 'actual_exit_code': value.returncode,
                        'elapsed_seconds': time.monotonic() - started})
        return value

    module.subprocess = ObservedSubprocessProxy(original, observed)
    try:
        yield
    finally:
        module.subprocess = original


def execute_machine_chain(module, plan, paths, manifest_sha, records):
    expected = [plan['finalizer']['path'], plan['review_builder']['path'], plan['gate']['path']]
    commands = []
    with observe_real_child_exits(module, records):
        for index, command in enumerate(module.machine_commands(plan, paths, manifest_sha)):
            need(index < 3 and len(command) > 1 and command[0] == plan['python']
                 and command[1] == expected[index], 'only_three_unchanged_machine_audit_children_allowed')
            before = len(records)
            actual = module.run(command, plan['source'])
            need(len(records) == before + 1 and records[-1]['actual_exit_code'] == 0
                 and actual.get('actual_exit_code') == 0,
                 'one_actual_successful_child_exit_required_per_machine_command')
            commands.append(actual)
    need(len(commands) == len(records) == 3, 'all_three_actual_machine_audit_children_required')
    return commands


def run(args):
    need(args.plan_sha256 == PLAN_SHA256 and sha(args.plan) == PLAN_SHA256,
         'exact_original_actual_formal4_plan_SHA_required')
    need(HEX.fullmatch(args.source_context_sha256 or '')
         and sha(args.source_context) == args.source_context_sha256,
         'actual_candidate_source_context_SHA_required')
    module = load_operator(args.operator)
    original = module.load_plan(args.plan, args.plan_sha256)
    need(original['phase_id'] == 'stage5-r8-formal-close-v4'
         and original['wrapper']['sha256'] == OPERATOR_SHA256,
         'actual_original_formal4_scope_required')
    for name, h in [('finalizer', FINALIZER_SHA256), ('review_builder', REVIEW_BUILDER_SHA256),
                    ('gate', GATE_SHA256)]:
        need(original[name]['sha256'] == h, 'unchanged_machine_audit_source_pin_required:' + name)
    candidate = evidence(args.source_context)
    read(args.source_context)
    original_evidence = evidence(args.plan)
    operator_evidence = evidence(args.operator)
    plan = clone_context_only(original, candidate)
    output = reserve_output(plan, args.output)
    children = []; started = time.monotonic(); supervision = None
    try:
        module.validate_files(plan)  # Uses the loaded 00ad module's real __file__.
        supervision = actual_supervision(module, plan)
        paths = preflight_paths(module, plan, output)
        manifest = paths['dev'] / 'stage5_bundle_manifest.json'
        manifest_sha = sha(manifest); dev = module.read(manifest)
        need(len(dev.get('files', [])) == 385, 'actual_complete_385_asset_development_roster_required')
        write_new(output / 'effective_parameters_preflight_only.json', plan)
        commands = execute_machine_chain(module, plan, paths, manifest_sha, children)
        gate = module.verify_machine(plan, paths, manifest_sha)
        need(len(gate.get('audited_assets', [])) == 388,
             'complete_388_asset_independent_machine_audit_required')
        need(sha(args.plan) == args.plan_sha256 and sha(args.operator) == OPERATOR_SHA256
             and sha(args.source_context) == candidate['sha256'],
             'original_plan_operator_or_candidate_changed_during_preflight')
        receipt = {'status': 'STAGE5_FULL_LINEAGE_PREFLIGHT_ACTUAL_MACHINE_GATE_PASSED',
                   'completed_at_utc': utc(), 'elapsed_seconds': time.monotonic() - started,
                   'runner_source_sha256': sha(__file__), 'original_formal4_plan': evidence(args.plan),
                   'operator': evidence(args.operator), 'candidate_source_context': candidate,
                   'actual_supervision': supervision, 'actual_child_exits': children,
                   'commands': commands, 'actual_checked_roster_assets': len(gate['audited_assets']),
                   'actual_asset_roster_sha256': gate['actual_asset_roster_sha256'],
                   'actual_gate_script_sha256': gate['audit_script_sha256'],
                   'actual_all_asset_bytes_checked_once_in_this_gate': gate['all_actual_bytes_sha256_checked_once'],
                   'compliance': evidence(paths['compliance']),
                   'actual_completed_context': evidence(paths['context_work'] / 'actual_source_context.json'),
                   'actual_asset_review': evidence(paths['review_work'] / 'asset_review_actual.json'),
                   'original_formal_plan_rewritten': False, 'formal_phase_success_claimed': False,
                   'formal_jobs_launched': False, 'science_or_native400_rerun': False,
                   'API_Git_or_power_operations_performed': False}
        write_new(output / 'preflight_actual_receipt.json', receipt)
        return receipt, 0
    except Exception as exc:
        receipt = {'status': 'STAGE5_FULL_LINEAGE_PREFLIGHT_BLOCKED' if isinstance(exc, module.Blocked)
                   else 'STAGE5_FULL_LINEAGE_PREFLIGHT_FAILED',
                   'observed_at_utc': utc(), 'elapsed_seconds': time.monotonic() - started,
                   'error_class': type(exc).__name__, 'reason': str(exc),
                   'original_formal4_plan': original_evidence, 'operator': operator_evidence,
                   'candidate_source_context': candidate, 'actual_supervision': supervision,
                   'actual_child_exits': children, 'independent_machine_gate_success_claimed': False,
                   'original_formal_plan_rewritten': False, 'formal_phase_success_claimed': False,
                   'formal_jobs_launched': False, 'science_or_native400_rerun': False,
                   'API_Git_or_power_operations_performed': False}
        write_new(output / 'preflight_failed_receipt.json', receipt)
        return receipt, 78 if isinstance(exc, module.Blocked) else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--operator', type=Path, required=True)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--plan-sha256', required=True)
    p.add_argument('--source-context', type=Path, required=True)
    p.add_argument('--source-context-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(argv); os.umask(0o077)
    receipt, code = run(a)
    print(json.dumps({'status': receipt['status'], 'output': str(a.output),
                      'actual_child_exits': [r['actual_exit_code'] for r in receipt['actual_child_exits']],
                      'formal_phase_success_claimed': False}, sort_keys=True))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
