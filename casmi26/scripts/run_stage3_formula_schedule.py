#!/usr/bin/env python3
"""Adaptively dispatch isolated CF runner children while NN phases finish.

Parent imports are standard-library only. Scientific validation, actual training,
recall evaluation and opt-in examples cleanup remain in the existing CF runner.
Raw child output stays in per-job .log files; failure events expose categories
and paths, never a raw log tail. Only groups created by this invocation are
terminated on failure or cancellation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
NN_PHASES = ('retriever-shard0', 'retriever-shard1', 'retriever-tail-parallel')
GIB = 1024 ** 3


class ScheduleError(RuntimeError):
    def __init__(self, category, **details):
        super().__init__(category)
        self.category, self.details = category, details


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.pending')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def process_group_alive(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def flag_value(argv, flag):
    positions = [i for i, value in enumerate(argv) if value == flag]
    if len(positions) != 1 or positions[0] + 1 >= len(argv):
        raise ScheduleError('invalid_plan_argument', flag=flag)
    return argv[positions[0] + 1]


def formula_jobs(plan, excluded):
    jobs = [job for job in plan.get('jobs', []) if job.get('kind') == 'formula']
    names = [job.get('name') for job in jobs]
    if (not jobs or any(not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', name) for name in names)
            or len(set(names)) != len(names)):
        raise ScheduleError('invalid_formula_job_names')
    if set(excluded) - set(names):
        raise ScheduleError('unknown_excluded_formula_job')
    # Fold0 is a separately guarded phase and must never be dispatched here.
    selected = [job for job in jobs if job['name'] not in set(excluded) | {'fold_0_formula'}]
    for job in selected:
        argv = job.get('argv')
        if (not isinstance(argv, list) or len(argv) < 3 or any(not isinstance(value, str) for value in argv)
                or Path(argv[1]).resolve() != (PROJECT / 'scripts/train_stage3_formula.py').resolve()
                or flag_value(argv, '--mode') != 'train'):
            raise ScheduleError('invalid_formula_job_argv', job=job['name'])
        source = Path(flag_value(argv, '--init-spectrum-checkpoint')).resolve()
        matches = [candidate for candidate in plan.get('jobs', []) if candidate.get('kind') == 'retriever'
                   and Path(candidate.get('expected_checkpoint', '')).resolve() == source]
        if len(matches) > 1:
            raise ScheduleError('ambiguous_initialization_source', job=job['name'])
        report = Path(matches[0]['training_report']).resolve() if matches else source.parent / 'training_report.json'
        job = dict(job)
        job['_source_checkpoint'], job['_source_report'] = str(source), str(report)
        yield job


class FormulaScheduler:
    def __init__(self, *, root, plan_path, journal_path, output_dir, nn_exit_files, exclude=(),
                 evaluation_output=None, reserve_gb=16., poll_seconds=10., heartbeat_seconds=60.,
                 terminate_grace_seconds=15., popen_factory=subprocess.Popen,
                 disk_free=None, monotonic=time.monotonic, sleep=time.sleep, signal_group=os.killpg,
                 group_alive=process_group_alive):
        self.root, self.plan_path = Path(root).resolve(), Path(plan_path).resolve()
        self.journal_path, self.output_dir = Path(journal_path).resolve(), Path(output_dir).resolve()
        self.nn_exit_files = [Path(path).resolve() for path in nn_exit_files]
        if not self.nn_exit_files or len(set(self.nn_exit_files)) != len(self.nn_exit_files):
            raise ScheduleError('invalid_nn_exit_files')
        if (not 0 < poll_seconds <= 60 or not 0 < heartbeat_seconds <= 60
                or not 0 <= terminate_grace_seconds <= 30 or not 0 < reserve_gb < 1000):
            raise ScheduleError('invalid_scheduler_limits')
        plan = json.loads(self.plan_path.read_text())
        self.jobs = list(formula_jobs(plan, exclude))
        self.pending, self.active = list(self.jobs), {}
        self.evaluation_output = Path(evaluation_output).resolve() if evaluation_output else self.root / 'stage3/formula_cv'
        self.reserve_bytes = int(reserve_gb * GIB)
        self.poll_seconds, self.heartbeat_seconds, self.grace = poll_seconds, heartbeat_seconds, terminate_grace_seconds
        self.popen_factory, self.monotonic, self.sleep, self.signal_group = popen_factory, monotonic, sleep, signal_group
        self.group_alive = group_alive
        self.disk_free = disk_free or (lambda: shutil.disk_usage(self.root).free)
        self._hash_cache, self._stop_signal = {}, None
        self.last_nn, self.last_limit, self.last_blocked = {}, 1, None
        signature_payload = {'jobs': self.jobs, 'nn_exit_files': list(map(str, self.nn_exit_files)),
                             'evaluation_output': str(self.evaluation_output), 'reserve_bytes': self.reserve_bytes}
        signature = hashlib.sha256(json.dumps(signature_payload, sort_keys=True).encode()).hexdigest()
        if self.journal_path.exists():
            self.journal = json.loads(self.journal_path.read_text())
            if self.journal.get('schedule_sha256') != signature:
                raise ScheduleError('scheduler_journal_conflict', journal_path=str(self.journal_path))
        else:
            self.journal = {'version': 1, 'schedule_sha256': signature, 'jobs': {}, 'status': 'created'}
        # Previous status is not trusted for skipping: each new child revalidates
        # actual completion/resume state using the existing strict CF runner.
        self.journal.update(status='created', pending_jobs=[job['name'] for job in self.pending],
                            previous_process_ids_not_adopted=True)

    def event(self, event, **details):
        value = {'event': event, 'time_utc': datetime.now(timezone.utc).isoformat(), **details}
        print(json.dumps(value), flush=True)
        self.journal['last_event'] = value
        self.journal['pending_jobs'] = [job['name'] for job in self.pending]
        self.journal['active_jobs'] = list(self.active)
        write_json(self.journal_path, self.journal)

    def nn_state(self):
        state = {}
        for path in self.nn_exit_files:
            text = path.read_text().strip() if path.is_file() else ''
            if not text:
                state[str(path)] = None
                continue
            try:
                code = int(text)
            except ValueError as exc:
                raise ScheduleError('invalid_nn_exit_record', exit_file=str(path)) from exc
            state[str(path)] = code
            if code != 0:
                raise ScheduleError('nn_phase_failed', exit_file=str(path), returncode=code)
        self.last_nn = state
        return all(code == 0 for code in state.values())

    def known_hash(self, path):
        path = Path(path)
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        if key not in self._hash_cache:
            self._hash_cache[key] = file_sha256(path)
        return self._hash_cache[key]

    def source_ready(self, job):
        checkpoint, report_path = Path(job['_source_checkpoint']), Path(job['_source_report'])
        if not checkpoint.is_file() or not report_path.is_file():
            return False
        if checkpoint.stat().st_size == 0:
            return False
        try:
            report = json.loads(report_path.read_text())
        except (ValueError, OSError) as exc:
            raise ScheduleError('invalid_nn_source_report', job=job['name'], source_report=str(report_path)) from exc
        binding = report.get('training_provenance', {})
        if (report.get('kind') != 'retriever_training'
                or report.get('completed_phases') != ['pretrain', 'domain_finetune']
                or report.get('config', {}).get('smoke_seconds') is not None
                or type(report.get('optimizer_steps')) is not int or report['optimizer_steps'] < 1
                or not set(job.get('excluded_training_folds', [])) <= set(binding.get('excluded_training_folds', []))
                or report.get('checkpoint_sha256') != self.known_hash(checkpoint)):
            raise ScheduleError('nn_source_checkpoint_conflict', job=job['name'], source_report=str(report_path),
                                source_checkpoint=str(checkpoint))
        return True

    def launch(self, job):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        name = job['name']
        log_path = self.output_dir / (name + '.log')
        child_journal = self.output_dir / (name + '.runner.json')
        argv = [job['argv'][0], str(PROJECT / 'scripts/run_stage3_formula_plan.py'),
            '--plan', str(self.plan_path), '--journal', str(child_journal), '--include', name,
            '--evaluate-single-folds', '--cleanup-examples', '--evaluation-output', str(self.evaluation_output)]
        handle = log_path.open('ab', buffering=0)
        try:
            process = self.popen_factory(argv, cwd=str(PROJECT), stdout=handle,
                stderr=subprocess.STDOUT, start_new_session=True)
        except BaseException:
            handle.close()
            raise
        record = {'process': process, 'log': handle, 'log_path': str(log_path), 'journal_path': str(child_journal)}
        self.active[name] = record
        self.pending.remove(job)
        self.journal['jobs'][name] = {'status': 'running', 'pid': process.pid,
            'log_path': str(log_path), 'runner_journal': str(child_journal)}
        self.event('formula_schedule_child_started', job=name, pid=process.pid, log_path=str(log_path),
                   concurrency_limit=self.last_limit)

    def tick(self):
        if self._stop_signal is not None:
            raise ScheduleError('scheduler_cancelled', signal=self._stop_signal)
        nn_done = self.nn_state()
        self.last_limit = 3 if nn_done else 1
        for name, record in list(self.active.items()):
            code = record['process'].poll()
            if code is None:
                continue
            if code != 0:
                # Keep this group in active until termination also reaches any
                # surviving preparation descendants of a failed group leader.
                raise ScheduleError('formula_child_failed', job=name, returncode=code, log_path=record['log_path'])
            record['log'].close()
            del self.active[name]
            self.journal['jobs'][name].update(status='completed', returncode=0)
            self.event('formula_schedule_child_completed', job=name, log_path=record['log_path'])
        self.last_blocked = None
        for job in list(self.pending):
            if len(self.active) >= self.last_limit:
                break
            if not self.source_ready(job):
                continue
            # Never stop running children as free space changes. Their verified
            # cleanup can release space, then the next tick permits a third.
            if len(self.active) >= 2 and self.disk_free() <= 2 * self.reserve_bytes:
                self.last_blocked = 'third_child_disk_reserve'
                break
            self.launch(job)
        return not self.pending and not self.active and nn_done

    def heartbeat(self):
        self.event('formula_schedule_heartbeat', pending=len(self.pending), active=len(self.active),
            concurrency_limit=self.last_limit, nn_exit_codes=self.last_nn,
            disk_free_bytes=self.disk_free(), blocked=self.last_blocked)

    def terminate_owned(self):
        records = list(self.active.items())
        for _, record in records:
            try:
                self.signal_group(record['process'].pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = self.monotonic() + self.grace
        while records and self.monotonic() < deadline:
            for _, record in records:
                record['process'].poll()  # Reap dead leaders without assuming workers also exited.
            if all(not self.group_alive(record['process'].pid) for _, record in records):
                break
            self.sleep(min(.2, max(0., deadline - self.monotonic())))
        for name, record in records:
            # A reaped leader does not imply its group is empty: spawned CPU
            # preparation workers can outlive it and ignore graceful signals.
            if self.group_alive(record['process'].pid):
                try:
                    self.signal_group(record['process'].pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            try:
                record['process'].wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
            record['log'].close()
            self.journal['jobs'][name].update(status='terminated_after_scheduler_failure',
                returncode=record['process'].poll())
        self.active.clear()
        if records:
            try:
                self.event('formula_schedule_owned_children_terminated', child_groups=len(records))
            except OSError:
                print(json.dumps({'event': 'formula_schedule_cleanup_journal_write_failed',
                                  'journal_path': str(self.journal_path)}), flush=True)

    def request_stop(self, signum, frame=None):
        self._stop_signal = signum

    def run(self):
        self.journal_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.journal_path.with_name(self.journal_path.name + '.lock')
        with lock_path.open('a+') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ScheduleError('scheduler_already_running', journal_path=str(self.journal_path)) from exc
            self.journal['status'] = 'running'
            self.event('formula_schedule_started', formula_jobs=len(self.pending),
                       nn_exit_files=list(map(str, self.nn_exit_files)))
            next_heartbeat = self.monotonic()
            try:
                while not self.tick():
                    if self.monotonic() >= next_heartbeat:
                        self.heartbeat()
                        next_heartbeat = self.monotonic() + self.heartbeat_seconds
                    self.sleep(self.poll_seconds)
                self.journal['status'] = 'completed'
                self.event('formula_schedule_completed', formula_jobs=len(self.jobs))
                return self.journal
            except BaseException as exc:
                category = exc.category if isinstance(exc, ScheduleError) else 'scheduler_exception'
                details = exc.details if isinstance(exc, ScheduleError) else {'error_class': type(exc).__name__}
                self.journal['status'] = 'failed'
                try:
                    self.event('formula_schedule_failed', category=category, **details)
                except OSError:
                    # A full data disk must not bypass process-group cleanup.
                    print(json.dumps({'event': 'formula_schedule_journal_write_failed',
                                      'journal_path': str(self.journal_path)}), flush=True)
                finally:
                    self.terminate_owned()
                raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--session-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--journal', type=Path)
    parser.add_argument('--exclude', nargs='+', default=[])
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--nn-phase', action='append', help='Phase ID within --session-dir (repeat)')
    group.add_argument('--nn-exit-file', type=Path, action='append', help='Exact NN .pid.exit path (repeat)')
    parser.add_argument('--reserve-gb', type=float, default=16.)
    parser.add_argument('--poll-seconds', type=float, default=10.)
    parser.add_argument('--heartbeat-seconds', type=float, default=60.)
    parser.add_argument('--terminate-grace-seconds', type=float, default=15.)
    args = parser.parse_args(argv)
    session = args.session_dir or args.root / 'runtime/session'
    output = args.output_dir or session
    phases = args.nn_phase or NN_PHASES
    if any(not re.fullmatch(r'[A-Za-z0-9_.-]+', phase) for phase in phases):
        parser.error('--nn-phase requires plain phase IDs')
    exits = args.nn_exit_file or [session / (phase + '.pid.exit') for phase in phases]
    scheduler = None
    previous = {}
    try:
        scheduler = FormulaScheduler(root=args.root, plan_path=args.plan, output_dir=output,
            journal_path=args.journal or output / 'formula_schedule.json', nn_exit_files=exits,
            exclude=args.exclude, reserve_gb=args.reserve_gb, poll_seconds=args.poll_seconds,
            heartbeat_seconds=args.heartbeat_seconds, terminate_grace_seconds=args.terminate_grace_seconds)
        for signum in (signal.SIGTERM, signal.SIGHUP):
            previous[signum] = signal.signal(signum, scheduler.request_stop)
        scheduler.run()
        return 0
    except BaseException as exc:
        details = exc.details if isinstance(exc, ScheduleError) else {}
        print(json.dumps({'event': 'formula_schedule_exit_failed', 'error_class': type(exc).__name__,
            'category': exc.category if isinstance(exc, ScheduleError) else 'scheduler_exception', **details}), flush=True)
        return 1
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


if __name__ == '__main__':
    raise SystemExit(main())
