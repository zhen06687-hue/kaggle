#!/usr/bin/env python3
"""Private control-plane receiver: verify final public evidence, then close the queue.

No job dispatch, Kaggle action, Git write, or power command is performed here.
The existing controller remains responsible for its final shutdown. Keep the
launch configuration/environment and runtime receipts outside Git.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import sys
import tempfile
import time

DEFAULT_PROJECT = Path('/workspace/kaggle/casmi26')
DEFAULT_SESSION = Path('/workspace/private-autodl/session.json')
DEFAULT_QUEUE = Path('/workspace/private-autodl/queue_continuation.json')
DEFAULT_RETURN = Path('/workspace/private-autodl/returned')


class ReceiptRejected(RuntimeError):
    pass


class ReadAttemptsExhausted(ReceiptRejected):
    def __init__(self, operation, attempts):
        self.operation, self.attempts = operation, attempts
        super().__init__('Read-only receipt operation exhausted its attempt budget: ' + operation)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name + '-', dir=path.parent)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, 'w') as handle:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


def now():
    return datetime.now(timezone.utc).isoformat()


def bounded_read(label, callback, *, journal, reconnect=None, attempts=5, base_delay=1.):
    if not re.fullmatch(r'[a-z_-]{1,60}', label) or not 1 <= attempts <= 5:
        raise ReceiptRejected('Invalid bounded read policy')
    for attempt in range(1, attempts + 1):
        try:
            if attempt > 1 and reconnect is not None: reconnect()
            return callback()
        except Exception as error:
            entry = {'operation': label, 'attempt': attempt, 'error_class': type(error).__name__, 'at_utc': now()}
            journal.append(entry)
            print(json.dumps({'read_retry': entry}), flush=True)
            if attempt == attempts:
                raise ReadAttemptsExhausted(label, attempts) from None
            if base_delay: time.sleep(min(8., base_delay * 2 ** (attempt - 1)))


def read_session(path):
    return json.loads(Path(path).read_text())


def completed_archive(session, *, phase_id='archive-final'):
    phases = [item for item in session.get('phases', []) if item.get('id') == phase_id]
    if not phases: return None
    if len(phases) != 1 or phases[0].get('exit_code') != 0:
        raise ReceiptRejected('Final archive phase failed or has ambiguous completion records')
    if not isinstance(phases[0].get('completed_at_utc'), str):
        raise ReceiptRejected('Final archive phase has no completion timestamp')
    return phases[0]


def _same_completion(session, started, completion):
    return (session.get('started_at_utc') == started and completed_archive(session) == completion)


@contextmanager
def queue_lock(queue):
    """Other queue writers must use this sidecar lock for a strict CAS contract."""
    lock = Path(queue).with_name(Path(queue).name + '.lock')
    with lock.open('a+') as handle:
        os.chmod(lock, 0o600)
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try: yield
        finally: fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def finish_queue(queue, session_path, *, started, completion, receipt):
    queue = Path(queue)
    with queue_lock(queue):
        for _ in range(5):
            session = read_session(session_path)
            if not _same_completion(session, started, completion) or session.get('active_phases'):
                raise ReceiptRejected('Session changed or still has running jobs before receipt commit')
            original = queue.read_bytes()
            plan = json.loads(original)
            done = {item['id'] for item in session.get('phases', []) if item.get('exit_code') == 0}
            if (len([item for item in plan.get('phases', []) if item.get('id') == 'archive-final']) != 1
                    or any(item.get('id') not in done for item in plan.get('phases', []))):
                raise ReceiptRejected('Queue contains unfinished or changed work after final archival')
            if plan.get('finish') is True:
                return {'already_finished': True}
            plan['finish'] = True
            plan['verified_archive_receipt'] = receipt
            # Re-read before atomic replacement; cooperating writers also hold
            # the sidecar lock. Never replace a snapshot already known stale.
            if queue.read_bytes() != original: continue
            atomic_json(queue, plan)
            return {'already_finished': False}
    raise ReceiptRejected('Queue changed repeatedly before verified receipt commit')


def queue_receipt_failure(queue, session_path, *, started, completion, run_id, operation):
    """Ask the existing guardian to fail safely; never issue a power command."""
    queue = Path(queue)
    name = 'archive-receipt-failed-' + hashlib.sha256(run_id.encode()).hexdigest()[:12]
    with queue_lock(queue):
        for _ in range(5):
            session = read_session(session_path)
            if not _same_completion(session, started, completion):
                raise ReceiptRejected('Archive completion changed before the receipt failure signal')
            original = queue.read_bytes()
            plan = json.loads(original)
            if plan.get('finish') is True: return False
            existing = [item for item in plan.get('phases', []) if item.get('id') == name]
            if existing:
                if len(existing) != 1 or existing[0].get('command') != 'exit 1':
                    raise ReceiptRejected('Conflicting guardian receipt-failure phase')
                return True
            done = {item['id'] for item in session.get('phases', []) if item.get('exit_code') == 0}
            if session.get('active_phases') or any(item.get('id') not in done for item in plan.get('phases', [])):
                raise ReceiptRejected('Other work remains; receipt failure cannot stop the guardian')
            plan['phases'].append({'id': name, 'command': 'exit 1', 'depends_on': ['archive-final'],
                'receipt_failure': {'run_id': run_id, 'operation': operation, 'attempts_exhausted': 5}})
            if queue.read_bytes() != original: continue
            atomic_json(queue, plan)
            return True
    raise ReceiptRejected('Queue changed repeatedly before the receipt-failure signal')


def load_archive_module(project):
    path = Path(project) / 'scripts/archive_stage3_run.py'
    spec = importlib.util.spec_from_file_location('_stage3_public_archive_validation', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def receive(executor, *, project, session_path, queue, remote_manifest, output,
            run_id, receipt_nonce, timeout_seconds=0., poll_seconds=10., retry_delay=1., attempts=5,
            jupyter_only=True, shutdown_on_receipt_failure=False):
    if (not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', run_id)
            or not re.fullmatch(r'[0-9a-f]{32,64}', receipt_nonce)):
        raise ReceiptRejected('Receipt requires a safe run ID and its precommitted hexadecimal nonce')
    remote_path = PurePosixPath(remote_manifest)
    if not remote_path.is_absolute() or '..' in remote_path.parts or remote_path.name != 'archive_manifest.json':
        raise ReceiptRejected('Remote manifest must be an absolute normalized archive_manifest.json path')
    if timeout_seconds < 0 or poll_seconds < 0 or not 0 <= retry_delay <= 8 or not 1 <= attempts <= 5:
        raise ReceiptRejected('Invalid bounded watchdog timing policy')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True); output.chmod(0o700)
    status_path = output / (run_id + '-receipt-status.json')
    journal, connected, completion = [], False, None
    record = {'status': 'WAITING_FOR_ARCHIVE_FINAL', 'run_id': run_id, 'started_at_utc': now(),
              'queue_finish_written': False, 'shutdown_action_performed': False, 'read_retry_journal': journal}
    deadline = time.monotonic() + timeout_seconds if timeout_seconds else None
    started = None
    def connect():
        nonlocal connected
        original = getattr(executor, 'config', None)
        if jupyter_only and original is not None:
            executor.config = replace(original, host='')
        try:
            result = executor.connect()
            connected = True
            return result
        finally:
            if original is not None: executor.config = original
    def reconnect():
        executor.close(); connect()
    try:
        atomic_json(status_path, record)
        initial = bounded_read('local_session', lambda: read_session(session_path), journal=journal,
                               attempts=attempts, base_delay=retry_delay)
        started = initial.get('started_at_utc')
        if not isinstance(started, str): raise ReceiptRejected('Local controller session has no stable run timestamp')
        while True:
            session = bounded_read('local_session', lambda: read_session(session_path), journal=journal,
                                   attempts=attempts, base_delay=retry_delay)
            if session.get('started_at_utc') != started:
                raise ReceiptRejected('The local controller session was replaced while waiting')
            completion = completed_archive(session)
            if completion is not None: break
            if 'error' in session or 'finished_at_utc' in session:
                raise ReceiptRejected('Controller stopped before a successful final archive')
            if deadline is not None and time.monotonic() >= deadline:
                raise ReceiptRejected('Watchdog deadline expired before final archive completion')
            if poll_seconds:
                time.sleep(poll_seconds if deadline is None else min(poll_seconds, max(0., deadline - time.monotonic())))
        validation = load_archive_module(project)
        record['archive_phase_completed_at_utc'] = completion['completed_at_utc']
        def fetch_manifest():
            if not connected: connect()
            result = executor.run('cat -- ' + shlex.quote(str(remote_path)), timeout=30, max_output_bytes=512 * 1024)
            return json.loads(result.stdout)
        manifest = bounded_read('archive_manifest', fetch_manifest, journal=journal, reconnect=reconnect,
                                attempts=attempts, base_delay=retry_delay)
        # Validate identity and small size before choosing a local target path.
        artifact = manifest.get('archive', {})
        if (manifest.get('run_id') != run_id or manifest.get('receipt_nonce') != receipt_nonce
                or not re.fullmatch(r'[0-9a-f]{64}', str(artifact.get('sha256', '')))
                or not isinstance(artifact.get('bytes'), int) or not 0 < artifact['bytes'] < validation.MAX_ARCHIVE_BYTES
                or not re.fullmatch(r'[A-Za-z0-9_.-]+\.tar\.gz', str(artifact.get('name', '')))):
            raise ReceiptRejected('Remote evidence manifest does not match the current receipt request')
        final = output / (run_id + '-' + artifact['sha256'][:16] + '.tar.gz')
        if not (final.is_file() and not final.is_symlink() and final.stat().st_size == artifact['bytes']
                and validation.sha256(final) == artifact['sha256']):
            descriptor, temporary = tempfile.mkstemp(prefix='.' + run_id + '-', suffix='.tar.gz', dir=output)
            os.close(descriptor)
            try:
                remote_archive = str(remote_path.parent / artifact['name'])
                def download_verified():
                    executor.download(remote_archive, Path(temporary))
                    return validation.validate_returned_archive(temporary, manifest,
                        expected_run_id=run_id, expected_nonce=receipt_nonce)
                verified = bounded_read('archive_download', download_verified, journal=journal,
                    reconnect=reconnect, attempts=attempts, base_delay=retry_delay)
                os.replace(temporary, final)
            finally:
                if os.path.exists(temporary): os.unlink(temporary)
        else:
            verified = validation.validate_returned_archive(final, manifest, expected_run_id=run_id, expected_nonce=receipt_nonce)
        atomic_json(output / (run_id + '-archive_manifest.json'), manifest)
        receipt = {'run_id': run_id, 'archive_sha256': verified['sha256'], 'archive_bytes': verified['bytes'],
                   'received_at_utc': now(), 'archive_phase_completed_at_utc': completion['completed_at_utc']}
        # Store verified receipt before telling the guardian it can finish.
        record.update(status='ARCHIVE_RECEIVED_AND_VERIFIED', archive=receipt, local_archive=str(final))
        atomic_json(status_path, record)
        finish_queue(queue, session_path, started=started, completion=completion, receipt=receipt)
        record.update(status='VERIFIED_RECEIPT_QUEUE_FINISHED', queue_finish_written=True, finished_at_utc=now())
        atomic_json(status_path, record)
        print(json.dumps({'status': record['status'], 'run_id': run_id, 'archive_sha256': verified['sha256'],
                          'shutdown_action_performed': False}), flush=True)
        return record
    except BaseException as error:
        record.update(status='ARCHIVE_RECEIPT_FAILED', error_class=type(error).__name__, finished_at_utc=now())
        if (shutdown_on_receipt_failure and completion is not None and isinstance(error, ReadAttemptsExhausted)
                and error.attempts == 5 and error.operation in {'archive_manifest', 'archive_download'}):
            try:
                record['guardian_failure_phase_queued'] = queue_receipt_failure(queue, session_path,
                    started=started, completion=completion, run_id=run_id, operation=error.operation)
            except Exception as queue_error:
                record['failure_queue_error_class'] = type(queue_error).__name__
        atomic_json(status_path, record)
        print(json.dumps({'status': record['status'], 'error_class': type(error).__name__,
                          'queue_finish_written': False, 'shutdown_action_performed': False}), flush=True)
        return record
    finally:
        if connected:
            try: executor.close()
            except Exception as close_error:
                record['close_error_class'] = type(close_error).__name__
                atomic_json(status_path, record)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=DEFAULT_PROJECT)
    parser.add_argument('--session', type=Path, default=DEFAULT_SESSION)
    parser.add_argument('--queue', type=Path, default=DEFAULT_QUEUE)
    parser.add_argument('--output', type=Path, default=DEFAULT_RETURN)
    parser.add_argument('--remote-manifest', required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--receipt-nonce', required=True)
    parser.add_argument('--env-file', type=Path)
    parser.add_argument('--timeout-seconds', type=float, default=0., help='Optional local wait limit; 0 waits for long formal work without a deadline')
    parser.add_argument('--poll-seconds', type=float, default=10.)
    parser.add_argument('--all-transports', action='store_true')
    parser.add_argument('--shutdown-on-receipt-failure', action='store_true',
                        help='After archive-final success and five exhausted receipt reads, queue exit1 for the existing guardian')
    args = parser.parse_args(argv)
    if args.env_file:
        if args.env_file.stat().st_mode & 0o077:
            parser.error('Private environment file must have mode0600')
        os.environ.update(json.loads(args.env_file.read_text()))
    sys.path.insert(0, str(args.project_root))
    from src.utils.autodl_remote import RemoteExecutor
    result = receive(RemoteExecutor.from_environment(), project=args.project_root, session_path=args.session,
        queue=args.queue, remote_manifest=args.remote_manifest, output=args.output, run_id=args.run_id,
        receipt_nonce=args.receipt_nonce, timeout_seconds=args.timeout_seconds, poll_seconds=args.poll_seconds,
        jupyter_only=not args.all_transports, shutdown_on_receipt_failure=args.shutdown_on_receipt_failure)
    return 0 if result.get('queue_finish_written') is True else 1


if __name__ == '__main__':
    raise SystemExit(main())
