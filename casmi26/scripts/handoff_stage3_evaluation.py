#!/usr/bin/env python3
"""Plan, or explicitly execute, an audited evaluation-controller handoff.

The default is read-only. During --execute the foreground coordinator freezes
the old local guardian, waits for an operator's remote-retirement receipt, and
starts one replacement guardian. It never signals a remote process. A failed
handoff cannot resume the old guardian after its remote task was retired.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import uuid

PROJECT = Path(__file__).resolve().parents[1]
CONTROLLER = PROJECT / 'scripts/control_stage3_session.py'
DEFAULT_REMOTE_PYTHON = '/root/autodl-tmp/casmi26/venv/bin/python'
ID = re.compile(r'[A-Za-z0-9_-]{1,80}')
SHA = re.compile(r'[0-9a-f]{64}')


class HandoffError(RuntimeError):
    def __init__(self, category):
        self.category = category
        super().__init__(category)


def read_json(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name + '-', dir=path.parent)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, 'w') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try: os.fsync(directory)
        finally: os.close(directory)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


def controller_validate(queue, session):
    # Import the actual scheduler validator without creating bytecode in plan mode.
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(PROJECT))
    try:
        from scripts.control_stage3_session import _validate_plan
        _validate_plan(queue, session)
    finally:
        sys.path.pop(0)
        sys.dont_write_bytecode = previous


def rewrite_plan(queue, session, *, old_id, new_id, replacement_command,
                 retirement_receipt, new_queue=None):
    """Pure transaction preparation; a real143 remains outside operational phases."""
    queue, session = copy.deepcopy(queue), copy.deepcopy(session)
    if not ID.fullmatch(old_id) or not ID.fullmatch(new_id) or old_id == new_id:
        raise HandoffError('invalid_phase_identity')
    if (session.get('error') or session.get('finished_at_utc') or queue.get('finish') is not False
            or old_id not in session.get('active_phases', {})
            or any(item.get('exit_code') != 0 for item in session.get('phases', []))
            or any(item.get('id') in {old_id, new_id} for item in session.get('phases', []))
            or new_id in session.get('active_phases', {})):
        raise HandoffError('session_not_eligible')
    old = session['active_phases'][old_id]
    if (retirement_receipt.get('old_phase') != old_id
            or type(retirement_receipt.get('actual_exit_code')) is not int
            or retirement_receipt['actual_exit_code'] != 143
            or retirement_receipt.get('wrapper_pid') != old.get('pid')):
        raise HandoffError('unverified_retirement')
    if not isinstance(replacement_command, str) or not replacement_command.strip():
        raise HandoffError('missing_replacement_command')
    if new_queue is None:
        if any(item.get('id') == new_id for item in queue['phases']):
            raise HandoffError('replacement_id_collision')
        found = 0
        for item in queue['phases']:
            if item['id'] == old_id:
                item.update(id=new_id, command=replacement_command, background=False)
                item.pop('adopt_existing', None)
                found += 1
            item['depends_on'] = [new_id if dep == old_id else dep for dep in item.get('depends_on', [])]
        if found != 1: raise HandoffError('old_phase_missing_or_duplicated')
    else:
        queue = copy.deepcopy(new_queue)
        selected = [item for item in queue.get('phases', []) if item.get('id') == new_id]
        if (queue.get('finish') is not False or len(selected) != 1
                or any(item.get('id') == old_id or old_id in item.get('depends_on', []) for item in queue['phases'])
                or selected[0].get('command') != replacement_command
                or selected[0].get('background', False) or selected[0].get('adopt_existing')):
            raise HandoffError('invalid_replacement_queue')
    del session['active_phases'][old_id]
    retained = {key: copy.deepcopy(retirement_receipt[key]) for key in
        ('old_phase', 'wrapper_pid', 'actual_exit_code', 'evaluator_pid', 'evaluator_start_ticks',
         'context_receipt_sha256') if key in retirement_receipt}
    session.setdefault('intentional_retirements', []).append({
        **retained, 'id': old_id, 'replacement_id': new_id,
        'old_job': old, 'retired_at_utc': datetime.now(timezone.utc).isoformat()})
    phases = queue['phases']; ids = [item['id'] for item in phases]
    if len(ids) != len(set(ids)): raise HandoffError('duplicate_phase')
    if not set(session['active_phases']).issubset(ids):
        raise HandoffError('replacement_queue_omits_active_job')
    for item in phases:
        if item['id'] == 'archive-final':
            item['depends_on'] = [name for name in ids if name != 'archive-final']
    controller_validate(queue, session)
    return queue, session


@dataclass
class Config:
    queue: Path
    output: Path
    env_file: Path
    controller_pid_file: Path
    old_phase: str
    new_phase: str
    new_command_file: Path
    retirement_receipt: Path
    status: Path
    context_receipts: list[Path] = field(default_factory=list)
    required_contexts: tuple[str, ...] = ('fold_0', 'fold_1')
    snapshot_fingerprint: str = ''
    remote_project: str = ''
    remote_manifest: str = ''
    remote_output: str = ''
    remote_snapshot: str = ''
    remote_python: str = DEFAULT_REMOTE_PYTHON
    evaluator_pid: int = 0
    new_queue_file: Path | None = None
    controller_script: Path = CONTROLLER
    execute: bool = False
    receipt_wait_seconds: float = 180.
    adoption_wait_seconds: float = 180.


def context_receipts(config):
    values = []
    for path in config.context_receipts:
        value = read_json(path)
        values.extend(value if isinstance(value, list) else [value])
    by_scope = {item.get('scope'): item for item in values}
    if (not SHA.fullmatch(config.snapshot_fingerprint) or len(by_scope) != len(values)
            or not config.required_contexts or len(set(config.required_contexts)) != len(config.required_contexts)
            or any(not isinstance(scope, str) or not re.fullmatch(r'(?:fold_[0-4]|outer_[0-4]_inner_[0-4])', scope)
                   for scope in by_scope)
            or set(by_scope) != set(config.required_contexts)):
        raise HandoffError('context_receipt_set_mismatch')
    for scope, item in by_scope.items():
        if item.get('fingerprint_sha256') != config.snapshot_fingerprint:
            raise HandoffError('context_snapshot_mismatch')
        provenance = item.get('provenance', {})
        if not all(isinstance(provenance.get(kind), dict)
                   and SHA.fullmatch(str(provenance[kind].get('checkpoint_sha256', '')))
                   for kind in ('retriever', 'formula')):
            raise HandoffError('context_provenance_missing')
        for contrast in ('original', 'expanded'):
            entry = item.get('files', {}).get(contrast, {})
            if (entry.get('name') != scope + '_' + contrast + '.json'
                    or not SHA.fullmatch(str(entry.get('sha256', '')))
                    or type(entry.get('bytes')) is not int or entry['bytes'] < 1
                    or entry.get('molecules') != 250):
                raise HandoffError('context_artifact_incomplete')
    return by_scope


class LocalControl:
    def process(self, pid):
        try:
            raw = (Path('/proc') / str(pid) / 'stat').read_text()
            values = raw[raw.rfind(')') + 2:].split()
            argv = [v.decode(errors='replace') for v in
                    (Path('/proc') / str(pid) / 'cmdline').read_bytes().split(b'\0') if v]
            return {'state': values[0], 'start_ticks': int(values[19]), 'argv': argv}
        except (OSError, ValueError): return None

    def guardian_pids(self, config):
        found = []
        for entry in Path('/proc').iterdir():
            if not entry.name.isdigit(): continue
            process = self.process(int(entry.name))
            if not process or process['state'] == 'Z': continue
            argv = process['argv']
            guardian_entry = (str(config.controller_script) in argv[1:3] or '--guardian-child' in argv)
            if guardian_entry and str(config.controller_script) in argv and '--queue' in argv and '--output' in argv:
                try:
                    if (Path(argv[argv.index('--queue') + 1]).resolve() == config.queue.resolve()
                            and Path(argv[argv.index('--output') + 1]).resolve() == config.output.resolve()):
                        found.append(int(entry.name))
                except (IndexError, ValueError): pass
        return sorted(found)

    def freeze(self, pid, start_ticks):
        self.freeze_signal_sent = False
        process = self.process(pid)
        if not process or process['start_ticks'] != start_ticks: raise HandoffError('guardian_identity_changed')
        os.kill(pid, signal.SIGSTOP)
        self.freeze_signal_sent = True
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            process = self.process(pid)
            if process and process['start_ticks'] == start_ticks and process['state'] in {'T', 't'}: return
            time.sleep(.05)
        raise HandoffError('guardian_freeze_unconfirmed')

    def kill_frozen(self, pid, start_ticks):
        process = self.process(pid)
        if not process or process['start_ticks'] != start_ticks or process['state'] not in {'T', 't'}:
            raise HandoffError('old_guardian_not_frozen')
        os.kill(pid, signal.SIGKILL)

    def spawn(self, config, marker, token):
        log = config.controller_pid_file.parent / 'controller_continuation.log'
        with log.open('ab', buffering=0) as stream:
            return subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--execute', '--guardian-child',
                '--controller-script', str(config.controller_script), '--queue', str(config.queue),
                '--output', str(config.output), '--env-file', str(config.env_file),
                '--power-marker', str(marker), '--handoff-token', token],
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True, cwd=str(PROJECT.parent))


class RemoteControl:
    def __init__(self, config):
        self.remote_python = str(config.remote_python)
        if not Path(self.remote_python).is_absolute() or '\0' in self.remote_python:
            raise HandoffError('absolute_remote_python_required')
        if config.env_file.stat().st_mode & 0o077: raise HandoffError('environment_file_not_private')
        os.environ.update(read_json(config.env_file))
        sys.path.insert(0, str(PROJECT))
        from src.utils.autodl_remote import RemoteExecutor
        self.executor = RemoteExecutor.from_environment()

    def read(self, source, timeout=60):
        # All failures are categorized by the caller; never emit response bodies.
        failure = None
        for attempt in range(5):
            original_config = self.executor.config
            if original_config.jupyter_url:
                self.executor.config = replace(original_config, host='')
            try:
                return json.loads(self.executor.run(shlex.quote(self.remote_python) + ' -c ' + shlex.quote(source),
                    timeout=timeout, max_output_bytes=65536).stdout)
            except Exception as error:
                failure = type(error).__name__
                try: self.executor.close()
                except Exception: pass
                if attempt < 4: time.sleep(2 ** attempt)
            finally:
                self.executor.config = original_config
        raise HandoffError('remote_read_exhausted_' + str(failure)) from None

    def verify_before(self, config, session, receipts):
        # Consume the pipeline's actual receipt validator; counts alone are insufficient.
        for scope, receipt in receipts.items():
            source = ("import sys,json,hashlib;from pathlib import Path;sys.path.insert(0," + repr(config.remote_project) + ");"
                "from src.pipeline.stage3_feature_artifacts import ordered_contexts,context_provenance,truth_records,load_context_artifact;"
                "p=Path(" + repr(config.remote_manifest) + ");s=json.loads(p.read_text());"
                "snap=json.loads(Path(" + repr(config.remote_snapshot) + ").read_text());"
                "assert snap['fingerprint_sha256']==" + repr(config.snapshot_fingerprint) + ";"
                "t=next(t for t in ordered_contexts(s) if t['scope']==" + repr(scope) + ");"
                "proof=context_provenance(s,p.parent,t,snap);truth=truth_records(s,p.parent,t);"
                "load_context_artifact(Path(" + repr(config.remote_output) + "),t,snap,proof,truth);"
                "r=json.loads((Path(" + repr(config.remote_output) + ")/'private_features'/" + repr(scope + '.receipt.json') + ").read_text());"
                "assert hashlib.sha256(json.dumps(r,sort_keys=True,separators=(',',':')).encode()).hexdigest()==" + repr(digest(receipt)) + ";"
                "print(json.dumps({'verified':True}))")
            if self.read(source, timeout=180).get('verified') is not True: raise HandoffError('remote_context_unverified')
        job = session['active_phases'][config.old_phase]
        source = ("import json;from pathlib import Path;w=" + str(int(job['pid'])) + ";e=" + str(config.evaluator_pid) + ";"
            "p=Path('/proc');d={int(x.name):x for x in p.iterdir() if x.name.isdigit()};v={};"
            "exec(\"for k,x in d.items():\\n try:\\n  z=(x/'stat').read_text();a=z[z.rfind(')')+2:].split();v[k]={'pid':k,'parent':int(a[1]),'pgid':int(a[2]),'start_ticks':int(a[19]),'state':a[0]}\\n except (OSError,ValueError):pass\");"
            "assert int(Path(" + repr(job['pid_path']) + ").read_text())==w and not Path(" + repr(job['pid_path'] + '.exit') + ").exists();"
            "assert e!=w and e in v and w in v;chain=[];q=e;"
            "exec(\"while q in v and q not in chain:\\n chain.append(q);q=v[q]['parent']\");"
            "assert w in chain;cmd=(p/str(e)/'cmdline').read_bytes().split(b'\\0');assert any(Path(a.decode()).name=='evaluate_stage3.py' for a in cmd if a);"
            "owned={e};exec(\"while True:\\n more={k for k,a in v.items() if a['parent'] in owned}-owned\\n if not more:break\\n owned|=more\");"
            "print(json.dumps({'wrapper_pid':w,'wrapper_pgid':v[w]['pgid'],'evaluator_pid':e,'evaluator_start_ticks':v[e]['start_ticks'],'parent_chain':chain,'processes':[v[k] for k in sorted(owned)]}))")
        return self.read(source)

    def verify_retirement(self, config, receipt, audit, job):
        source = ("import json;from pathlib import Path;assert int(Path(" + repr(job['pid_path'] + '.exit') + ").read_text())==143;"
            "items=" + repr(audit['processes']) + ";"
            "exec(\"for item in items:\\n p=Path('/proc')/str(item['pid'])/'stat'\\n if p.exists():\\n  z=p.read_text();a=z[z.rfind(')')+2:].split();assert int(a[19])!=item['start_ticks'] or a[0]=='Z'\");"
            "print(json.dumps({'actual_exit_code':143,'owned_processes_gone':True}))")
        result = self.read(source)
        if result.get('actual_exit_code') != 143 or result.get('owned_processes_gone') is not True:
            raise HandoffError('remote_retirement_unverified')

    def shutdown(self):
        return self.executor.shutdown_and_verify(authorized=True)

    def close(self):
        self.executor.close()


def plan_handoff(config):
    queue, session = read_json(config.queue), read_json(config.output / 'session.json')
    receipts = context_receipts(config)
    command = config.new_command_file.read_text().strip()
    planned = {'old_phase': config.old_phase, 'wrapper_pid': session['active_phases'][config.old_phase]['pid'],
               'actual_exit_code': 143, 'proof_status': 'REQUIRED_BEFORE_COMMIT'}
    proposed, _ = rewrite_plan(queue, session, old_id=config.old_phase, new_id=config.new_phase,
        replacement_command=command, retirement_receipt=planned,
        new_queue=read_json(config.new_queue_file) if config.new_queue_file else None)
    return {'status': 'PLAN_ONLY', 'mutations_performed': False, 'old_phase': config.old_phase,
        'new_phase': config.new_phase, 'required_contexts': sorted(receipts),
        'phases': [{'id': item['id'], 'depends_on': item.get('depends_on', [])} for item in proposed['phases']],
        'finish': proposed['finish']}


def execute_handoff(config, *, local=None, remote=None, clock=time.monotonic, sleep=time.sleep):
    if not config.execute: return plan_handoff(config)
    if (not 0 < config.receipt_wait_seconds <= 600 or not 0 < config.adoption_wait_seconds <= 600
            or config.evaluator_pid < 1): raise HandoffError('invalid_handoff_limits')
    plan_handoff(config)
    marker = config.status.with_name(config.status.name + '.power-dispatch.json')
    if config.retirement_receipt.exists() or marker.exists():
        raise HandoffError('handoff_requires_fresh_receipt_paths')
    local = local or LocalControl()
    remote = remote or RemoteControl(config)
    token = uuid.uuid4().hex
    record = {'status': 'PREPARING', 'shutdown_owner': 'old_guardian', 'shutdown_attempted': False,
              'token': token, 'old_phase': config.old_phase, 'new_phase': config.new_phase}
    old = int(config.controller_pid_file.read_text().strip())
    new = None; frozen = False
    previous_signals = {}
    def interrupted(signum, frame):
        raise HandoffError('coordinator_interrupted')
    for signum in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        try: previous_signals[signum] = signal.signal(signum, interrupted)
        except ValueError: pass
    lock_path = config.controller_pid_file.with_name(config.controller_pid_file.name + '.handoff.lock')
    try:
        with lock_path.open('a+') as maintenance:
            os.chmod(lock_path, 0o600)
            fcntl.flock(maintenance, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if local.guardian_pids(config) != [old]: raise HandoffError('guardian_not_unique')
            identity = local.process(old)
            if not identity or identity['state'] in {'Z', 'T', 't'}: raise HandoffError('guardian_not_running')
            session = read_json(config.output / 'session.json')
            if any(type(item.get('pid')) is not int or item['pid'] < 1
                   for item in session.get('active_phases', {}).values()):
                raise HandoffError('active_job_not_yet_observed')
            receipts = context_receipts(config)
            audit = remote.verify_before(config, session, receipts)
            try:
                local.freeze(old, identity['start_ticks'])
            finally:
                observed = local.process(old)
                frozen = bool(observed and observed['start_ticks'] == identity['start_ticks']
                              and (observed['state'] in {'T', 't'}
                                   or getattr(local, 'freeze_signal_sent', False)))
            if not frozen: raise HandoffError('guardian_freeze_unconfirmed')
            # Refresh after STOP: the previous in-memory checkpoint is no longer a writer.
            session = read_json(config.output / 'session.json'); queue = read_json(config.queue)
            job = session['active_phases'][config.old_phase]
            if audit['wrapper_pid'] != job['pid']: raise HandoffError('remote_job_changed')
            atomic_json(config.status.with_name(config.status.name + '.backup.json'), {'queue': queue, 'session': session})
            record.update(status='FROZEN_AWAITING_RETIREMENT_RECEIPT', shutdown_owner='coordinator',
                old_guardian_pid=old, old_guardian_start_ticks=identity['start_ticks'], remote_audit=audit,
                context_receipt_sha256=digest(receipts), session_started_at_utc=session['started_at_utc'])
            atomic_json(config.status, record)
            deadline = clock() + config.receipt_wait_seconds
            receipt = None
            while clock() < deadline:
                if config.retirement_receipt.exists():
                    receipt = read_json(config.retirement_receipt); break
                sleep(.2)
            if receipt is None: raise HandoffError('retirement_receipt_deadline')
            if (receipt.get('token') != token or receipt.get('old_phase') != config.old_phase
                    or receipt.get('wrapper_pid') != job['pid'] or receipt.get('actual_exit_code') != 143
                    or receipt.get('evaluator_pid') != config.evaluator_pid
                    or receipt.get('evaluator_start_ticks') != audit['evaluator_start_ticks']
                    or receipt.get('context_receipt_sha256') != record['context_receipt_sha256']):
                raise HandoffError('retirement_receipt_mismatch')
            remote.verify_retirement(config, receipt, audit, job)
            with config.queue.with_name(config.queue.name + '.lock').open('a+') as queue_lock:
                os.chmod(queue_lock.name, 0o600); fcntl.flock(queue_lock, fcntl.LOCK_EX)
                if read_json(config.output / 'session.json') != session or read_json(config.queue) != queue:
                    raise HandoffError('frozen_state_changed')
                proposed, resumed = rewrite_plan(queue, session, old_id=config.old_phase, new_id=config.new_phase,
                    replacement_command=config.new_command_file.read_text().strip(), retirement_receipt=receipt,
                    new_queue=read_json(config.new_queue_file) if config.new_queue_file else None)
                atomic_json(config.queue, proposed)
                atomic_json(config.output / 'session.json', resumed)
            record.update(status='STATE_COMMITTED'); atomic_json(config.status, record)
            remaining_active = {name: item for name, item in session['active_phases'].items()
                                if name != config.old_phase}
            started = datetime.now(timezone.utc).isoformat()
            new = local.spawn(config, marker, token)
            record.update(status='NEW_GUARDIAN_STARTING', shutdown_owner='new_guardian', new_guardian_pid=new.pid)
            atomic_json(config.status, record)
            deadline = clock() + config.adoption_wait_seconds
            while clock() < deadline:
                if new.poll() is not None: raise HandoffError('new_guardian_exited')
                state = read_json(config.output / 'session.json')
                if state.get('error') or state.get('finished_at_utc'): raise HandoffError('new_guardian_failed')
                if state.get('started_at_utc') != session['started_at_utc']:
                    raise HandoffError('session_replaced_during_handoff')
                replacement = state.get('active_phases', {}).get(config.new_phase, {})
                completed = {item['id']: item for item in state.get('phases', [])}
                others_adopted = all(
                    (name in state.get('active_phases', {})
                     and state['active_phases'][name].get('pid') == item.get('pid')
                     and state['active_phases'][name].get('last_polled_at_utc', '') > started)
                    or (name in completed and completed[name].get('exit_code') == 0
                        and completed[name].get('completed_at_utc', '') > started)
                    for name, item in remaining_active.items())
                if (replacement.get('state') == 'running' and isinstance(replacement.get('pid'), int)
                        and replacement['pid'] != job['pid'] and replacement.get('last_polled_at_utc', '') > started
                        and len(state.get('resumptions', [])) > len(session.get('resumptions', []))
                        and others_adopted):
                    break
                sleep(.2)
            else: raise HandoffError('new_guardian_adoption_deadline')
            if sorted(local.guardian_pids(config)) != sorted([old, new.pid]):
                raise HandoffError('unexpected_guardian_during_handoff')
            local.kill_frozen(old, identity['start_ticks'])
            # PID pointer changes only after actual adoption and non-finalizing old cleanup.
            descriptor, temporary = tempfile.mkstemp(prefix='.controller-pid-', dir=config.controller_pid_file.parent)
            with os.fdopen(descriptor, 'w') as stream:
                os.fchmod(stream.fileno(), 0o600); stream.write(str(new.pid) + '\n'); stream.flush(); os.fsync(stream.fileno())
            os.replace(temporary, config.controller_pid_file)
            record.update(status='HANDOFF_COMPLETE', replacement_pid=replacement['pid'], old_guardian_reaped=True,
                          other_active_jobs_adopted=list(remaining_active))
            atomic_json(config.status, record)
            return record
    except BaseException as error:
        for signum in previous_signals:
            signal.signal(signum, signal.SIG_IGN)
        record.update(status='HANDOFF_FAILED', error_class=type(error).__name__,
            error_category=error.category if isinstance(error, HandoffError) else 'operation_failed')
        def persist_failure():
            try: atomic_json(config.status, record)
            except Exception as write_error:
                record['status_write_error_class'] = type(write_error).__name__
        # No SIGCONT path exists: a retirement can race a missing/invalid receipt.
        if frozen:
            if new is not None and new.poll() is None:
                record.update(shutdown_owner='new_guardian', shutdown_attempted=marker.exists())
            elif marker.exists():
                # Even an unreadable marker is ambiguous dispatch evidence;
                # never repeat a potentially issued power command.
                record.update(shutdown_owner='new_guardian', shutdown_attempted=True,
                              shutdown_outcome='recorded_dispatch_no_repeat')
            else:
                record.update(shutdown_owner='coordinator', shutdown_method_attempted=True,
                              shutdown_attempted=False)
                persist_failure()
                try:
                    result = remote.shutdown()
                    record['shutdown_attempted'] = result.get('shutdown_command_attempted') is True
                    record['shutdown_verified'] = result.get('autodl_shutdown_verified') is True
                except BaseException as stop_error:
                    record['shutdown_error_class'] = type(stop_error).__name__
                    record['shutdown_attempted'] = None  # A transport loss can make dispatch ambiguous.
        persist_failure()
        return record
    finally:
        try: remote.close()
        except Exception: pass
        for signum, handler in previous_signals.items():
            signal.signal(signum, handler)


def guardian_child(args):
    """Run the original guardian; commit a marker BEFORE any power dispatch."""
    if not args.execute or not args.power_marker or not args.handoff_token:
        raise HandoffError('internal_child_requires_execute')
    sys.path.insert(0, str(PROJECT))
    from src.utils.autodl_remote import RemoteExecutor
    original = RemoteExecutor.run
    def marked_run(self, command, *positional, **keywords):
        if command == '/usr/bin/shutdown -h now':
            atomic_json(args.power_marker, {'token': args.handoff_token, 'pid': os.getpid(),
                                          'power_command_attempted': True})
        return original(self, command, *positional, **keywords)
    RemoteExecutor.run = marked_run
    sys.argv = [str(args.controller_script), '--queue', str(args.queue), '--output', str(args.output),
                '--env-file', str(args.env_file), '--jupyter-only', '--resume']
    runpy.run_path(str(args.controller_script), run_name='__main__')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('queue', 'output', 'env-file', 'controller-pid-file', 'new-command-file',
                 'retirement-receipt', 'status', 'new-queue-file', 'remote-project', 'remote-manifest',
                 'remote-output', 'remote-snapshot'):
        parser.add_argument('--' + name, type=Path if not name.startswith('remote-') else str)
    parser.add_argument('--old-phase'); parser.add_argument('--new-phase')
    parser.add_argument('--context-receipt', action='append', type=Path, default=[])
    parser.add_argument('--required-contexts', nargs='+', default=['fold_0', 'fold_1'])
    parser.add_argument('--snapshot-fingerprint', default='')
    parser.add_argument('--remote-python', default=DEFAULT_REMOTE_PYTHON,
                        help='Explicit remote interpreter containing the evaluation dependencies')
    parser.add_argument('--evaluator-pid', type=int, default=0)
    parser.add_argument('--receipt-wait-seconds', type=float, default=180.)
    parser.add_argument('--adoption-wait-seconds', type=float, default=180.)
    parser.add_argument('--controller-script', type=Path, default=CONTROLLER)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--guardian-child', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--power-marker', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--handoff-token', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.guardian_child: return guardian_child(args)
        required = ('queue', 'output', 'env_file', 'controller_pid_file', 'old_phase', 'new_phase',
                    'new_command_file', 'retirement_receipt', 'status')
        if any(getattr(args, name) is None for name in required): parser.error('Missing handoff path or phase arguments')
        values = vars(args).copy()
        for name in ('guardian_child', 'power_marker', 'handoff_token'): values.pop(name)
        values['context_receipts'] = values.pop('context_receipt')
        values['required_contexts'] = tuple(values['required_contexts'])
        config = Config(**values)
        if config.execute and any(not getattr(config, name) for name in
                ('remote_project', 'remote_manifest', 'remote_output', 'remote_snapshot')):
            parser.error('Execute requires explicit remote artifact paths')
        result = execute_handoff(config)
        # No command bodies, remote response payloads, credentials or endpoint config.
        print(json.dumps({key: value for key, value in result.items() if key in
            {'status', 'mutations_performed', 'old_phase', 'new_phase', 'required_contexts', 'phases',
             'finish', 'shutdown_owner', 'shutdown_attempted', 'shutdown_verified', 'error_class', 'error_category'}}))
        return 0 if result['status'] in {'PLAN_ONLY', 'HANDOFF_COMPLETE'} else 1
    except Exception as error:
        print(json.dumps({'status': 'HANDOFF_REJECTED', 'error_class': type(error).__name__,
            'error_category': error.category if isinstance(error, HandoffError) else 'validation_failed'}))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
