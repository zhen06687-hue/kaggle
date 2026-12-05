#!/usr/bin/env python3
"""Private, explicitly started asset receiver. No queue, power, or ACK actions."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import stat
import struct
import sys
import tempfile
import threading
import time
import zipfile

PRIVATE = Path('/workspace/private-autodl')
PROJECT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = '/root/autodl-tmp/casmi26'
MARGIN = 1024 ** 3
SHA = re.compile(r'[0-9a-f]{64}')
MAX_CENTRAL_BYTES = 64 * 1024 ** 2
MAX_MEMBERS = 100000
MAX_MANIFEST_BYTES = 16 * 1024 ** 2


class SyncError(RuntimeError):
    def __init__(self, category):
        self.category = category
        super().__init__(category)


def safe_path(path, *, directory=False):
    path = Path(path)
    if not path.is_absolute() or '..' in path.parts: raise SyncError('absolute_path_required')
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current /= part
        if current.is_symlink(): raise SyncError('symlink_path_rejected')
    if path.exists() and ((directory and not path.is_dir())
            or (not directory and (not path.is_file() or path.stat().st_nlink != 1))):
        raise SyncError('single_regular_file_or_directory_required')
    return path


def atomic_json(path, value):
    path = safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name + '-', dir=path.parent)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, 'w') as stream:
            json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')
            stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


def file_sha256(path):
    digest = hashlib.sha256()
    with safe_path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b''): digest.update(block)
    return digest.hexdigest()


def read_session(path, started=None):
    state = json.loads(safe_path(path).read_text())
    if (not isinstance(state.get('started_at_utc'), str)
            or (started is not None and state['started_at_utc'] != started)):
        raise SyncError('controller_session_replaced')
    if state.get('error') is not None or 'finished_at_utc' in state:
        raise SyncError('controller_stopped_or_failed')
    return state


def completed(state, phase):
    found = [item for item in state.get('phases', []) if item.get('id') == phase]
    if len(found) > 1: raise SyncError('ambiguous_phase_completion')
    if not found: return False
    if type(found[0].get('exit_code')) is not int or found[0]['exit_code'] != 0:
        raise SyncError('required_phase_failed')
    return True


def validate_wrapper(wrapper):
    if (not isinstance(wrapper, dict) or wrapper.get('format') != 'casmi26-stage3-upload-v1'
            or not re.fullmatch(r'[A-Za-z0-9_.-]+\.zip', str(wrapper.get('archive', '')))
            or not SHA.fullmatch(str(wrapper.get('sha256', '')))
            or not SHA.fullmatch(str(wrapper.get('bundle_manifest_sha256', '')))
            or type(wrapper.get('size_bytes')) is not int or wrapper['size_bytes'] < 1
            or type(wrapper.get('uncompressed_bytes')) is not int or wrapper['uncompressed_bytes'] < 1
            or wrapper['uncompressed_bytes'] > wrapper['size_bytes']):
        raise SyncError('invalid_release_wrapper')
    return {key: wrapper[key] for key in ('format', 'archive', 'sha256', 'size_bytes',
                                        'bundle_manifest_sha256', 'uncompressed_bytes')}


def _member_name(name):
    p = PurePosixPath(name)
    if (not name or not p.parts or len(name) > 1024 or any(ord(c) < 32 or ord(c) == 127 for c in name)
            or '\\' in name or '\0' in name or p.is_absolute() or '..' in p.parts
            or p.as_posix() != name or p.parts[0].endswith(':')):
        raise SyncError('unsafe_zip_member')
    return name


def _central_budget(path):
    # Check EOCD/ZIP64 budgets before ZipFile allocates its central-directory list.
    size = path.stat().st_size
    with path.open('rb') as stream:
        stream.seek(max(0, size - 65557)); tail = stream.read(65557)
        position = tail.rfind(b'PK\x05\x06')
        if position < 0 or len(tail) < position + 22: raise SyncError('zip_end_record_missing')
        _, disk, central_disk, local_count, count, central_size, offset, comment = struct.unpack_from('<4s4H2LH', tail, position)
        absolute = size - len(tail) + position
        if disk or central_disk or absolute + 22 + comment != size: raise SyncError('multidisk_or_trailing_zip_rejected')
        if count == 0xFFFF or central_size == 0xFFFFFFFF or offset == 0xFFFFFFFF:
            stream.seek(absolute - 20)
            locator = stream.read(20)
            if len(locator) != 20: raise SyncError('zip64_locator_missing')
            magic, disk64, record_at, disks = struct.unpack('<4sLQL', locator)
            if magic != b'PK\x06\x07' or disk64 or disks != 1: raise SyncError('invalid_zip64_locator')
            stream.seek(record_at); record = stream.read(56)
            if len(record) != 56: raise SyncError('zip64_record_missing')
            values = struct.unpack('<4sQ2H2L4Q', record)
            if values[0] != b'PK\x06\x06' or values[1] < 44 or values[4] or values[5] or values[6] != values[7]:
                raise SyncError('invalid_zip64_record')
            count, central_size, offset = values[7:10]
        elif local_count != count: raise SyncError('inconsistent_zip_member_count')
        if not 0 < count <= MAX_MEMBERS or not 0 < central_size <= MAX_CENTRAL_BYTES or offset + central_size > absolute:
            raise SyncError('zip_central_directory_budget')


def validate_zip(path, wrapper):
    path = safe_path(path); before = path.stat()
    if before.st_size != wrapper['size_bytes']: raise SyncError('local_zip_size_mismatch')
    _central_budget(path)
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist(); names = set(); total = 0
        for entry in entries:
            name = _member_name(entry.filename)
            mode = (entry.external_attr >> 16) & 0o170000
            if (name in names or entry.is_dir() or mode not in (0, stat.S_IFREG)
                    or entry.flag_bits & 1 or entry.compress_type != zipfile.ZIP_STORED):
                raise SyncError('unsafe_duplicate_or_compressed_zip_member')
            names.add(name); total += entry.file_size
        if total != wrapper['uncompressed_bytes']: raise SyncError('zip_uncompressed_budget_mismatch')
        manifest_entry = archive.getinfo('stage3_bundle_manifest.json')
        if manifest_entry.file_size > MAX_MANIFEST_BYTES: raise SyncError('bundle_manifest_too_large')
        blob = archive.read(manifest_entry)
        if hashlib.sha256(blob).hexdigest() != wrapper['bundle_manifest_sha256']:
            raise SyncError('embedded_manifest_hash_mismatch')
        manifest = json.loads(blob)
        if (manifest.get('format') != 'casmi26-stage3-offline-v1'
                or manifest.get('status') != 'STAGE3_BUNDLE_PREPARED' or manifest.get('model_scope') != '5fold_ensemble'
                or not isinstance(manifest.get('files'), list) or len(manifest['files']) + 1 != len(entries)):
            raise SyncError('embedded_bundle_scope_mismatch')
        expected = {'stage3_bundle_manifest.json': len(blob)}
        for item in manifest['files']:
            name = _member_name(item['path'])
            if (name in expected or type(item.get('size_bytes')) is not int or item['size_bytes'] < 0
                    or not SHA.fullmatch(str(item.get('sha256', '')))):
                raise SyncError('invalid_bundle_file_inventory')
            expected[name] = item['size_bytes']
        if names != set(expected) or any(entry.file_size != expected[entry.filename] for entry in entries):
            raise SyncError('zip_inventory_differs_from_bundle')
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise SyncError('local_zip_entity_changed')
    return {'zip_entries': len(entries), 'bundle_manifest_sha256': wrapper['bundle_manifest_sha256'],
            'zip_uncompressed_bytes': total, 'archive_extracted': False}


@dataclass
class Config:
    session: Path = PRIVATE / 'session.json'
    env_file: Path = PRIVATE / 'environment.json'
    output: Path = PRIVATE / 'returned-assets'
    pid_file: Path = PRIVATE / 'return_stage3_gpu_assets.pid'
    report: Path = PRIVATE / 'return_stage3_gpu_assets_report.json'
    project_root: Path = PROJECT
    remote_wrapper: str = REMOTE_ROOT + '/release/stage3_attachment/stage3_runtime_archive.json'
    remote_python: str = REMOTE_ROOT + '/venv/bin/python'
    release_phase: str = 'release-package'
    run_id: str = 'stage3-gpu-assets'
    timeout_seconds: float = 86400.
    poll_seconds: float = 10.
    execute: bool = False


class RemoteClient:
    def __init__(self, config):
        if safe_path(config.env_file).stat().st_mode & 0o077: raise SyncError('environment_must_be_private')
        values = json.loads(config.env_file.read_text())
        sys.path.insert(0, str(config.project_root))
        from src.utils.autodl_remote import RemoteExecutor, RemoteConfig
        self.executor = RemoteExecutor(RemoteConfig(
            host=values.get('AUTODL_SSH_HOST', ''), port=int(values.get('AUTODL_SSH_PORT', 22)),
            user=values.get('AUTODL_SSH_USER', 'root'), password=values.get('AUTODL_SSH_PASSWORD', ''),
            key=values.get('AUTODL_SSH_KEY', ''), jupyter_url=values.get('AUTODL_JUPYTER_URL', ''), timeout=30.))

    def connect(self):
        original = self.executor.config
        if original.jupyter_url: self.executor.config = replace(original, host='')
        try: return self.executor.connect()
        finally: self.executor.config = original

    def fetch(self, config):
        import shlex
        self.connect()
        source = ("import json,hashlib;from pathlib import Path;w=Path(" + repr(config.remote_wrapper) + ");"
            "assert w.is_file() and not w.is_symlink() and w.stat().st_size<1048576;v=json.loads(w.read_text());"
            "n=v['archive'];assert Path(n).name==n;p=w.parent/n;assert p.is_file() and not p.is_symlink();a=p.stat();h=hashlib.sha256();"
            "exec(\"with p.open('rb') as f:\\n for b in iter(lambda:f.read(8388608),b''):h.update(b)\");"
            "b=p.stat();assert(a.st_dev,a.st_ino,a.st_size,a.st_mtime_ns,a.st_ctime_ns)==(b.st_dev,b.st_ino,b.st_size,b.st_mtime_ns,b.st_ctime_ns);"
            "print(json.dumps({'wrapper':v,'bytes':b.st_size,'sha256':h.hexdigest()}))")
        result = self.executor.run(shlex.quote(config.remote_python) + ' -c ' + shlex.quote(source), timeout=300, max_output_bytes=1048576)
        value = json.loads(result.stdout); wrapper = validate_wrapper(value['wrapper'])
        if value['bytes'] != wrapper['size_bytes'] or value['sha256'] != wrapper['sha256']:
            raise SyncError('remote_zip_differs_from_wrapper')
        return wrapper

    def download(self, config, remote, local, wrapper):
        self.connect()
        from src.utils.autodl_parallel_download import download_stream_parallel
        return download_stream_parallel(self.executor, remote, local,
            expected_sha256=wrapper['sha256'], expected_bytes=wrapper['size_bytes'],
            workers=16, segment_bytes=8 * 1024 ** 2, resume=True, keep_partial=True)

    def close(self): self.executor.close()


@contextmanager
def download_deadline(seconds):
    if signal.getitimer(signal.ITIMER_REAL) != (0., 0.): raise SyncError('existing_process_alarm')
    def expired(signum, frame): raise TimeoutError('asset_sync_deadline')
    original = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, max(.001, seconds))
    try: yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, original)


def run(config, *, client=None, downloader=None, disk_free=None, clock=time.monotonic, sleep=time.sleep):
    if not config.execute:
        return {'status': 'PLAN_ONLY', 'release_phase': config.release_phase, 'workers': 16, 'segment_bytes': 8 * 1024 ** 2,
                'download_started': False, 'ack_signed': False, 'queue_modified': False, 'shutdown_performed': False}
    if (type(config.timeout_seconds) not in (int, float) or not math.isfinite(config.timeout_seconds)
            or type(config.poll_seconds) not in (int, float) or not math.isfinite(config.poll_seconds)
            or not 0 < config.timeout_seconds <= 86400 or not 0 < config.poll_seconds <= 60
            or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', config.run_id)
            or not isinstance(config.release_phase, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', config.release_phase)):
        raise SyncError('invalid_sync_policy')
    for path in (config.session, config.env_file, config.pid_file, config.report): safe_path(path)
    safe_path(config.output, directory=True)
    config.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    if config.output.is_symlink(): raise SyncError('unsafe_output_directory')
    config.output.chmod(0o700)
    config.pid_file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock_path = config.pid_file.with_name(config.pid_file.name + '.lock')
    safe_path(lock_path)
    with lock_path.open('a+') as lock:
        os.chmod(lock_path, 0o600)
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: return {'status': 'SYNC_ALREADY_RUNNING', 'download_started': False}
        atomic_json(config.pid_file, os.getpid())
        report = {'status': 'WAITING_FOR_RELEASE_PACKAGE', 'run_id': config.run_id, 'release_phase': config.release_phase,
            'pid': os.getpid(), 'ack_signed': False, 'queue_modified': False, 'shutdown_performed': False,
            'download_started': False, 'retry_journal': []}
        deadline = clock() + config.timeout_seconds
        progress_stop = threading.Event(); writer = None; mutex = threading.Lock()
        def save():
            with mutex:
                report['updated_at_utc'] = datetime.now(timezone.utc).isoformat()
                atomic_json(config.report, dict(report))
        def retry(operation, callback):
            for attempt in range(1, 6):
                if clock() >= deadline: raise SyncError('sync_deadline')
                try: return callback()
                except SyncError: raise
                except Exception as error:
                    report['retry_journal'].append({'operation': operation, 'attempt': attempt,
                                                    'error_class': type(error).__name__})
                    save()
                    try: client.close()
                    except Exception: pass
                    if attempt == 5: raise SyncError('network_attempts_exhausted') from None
                    sleep(min(2 ** (attempt - 1), max(0., deadline - clock())))
        try:
            initial = read_session(config.session); started = initial['started_at_utc']
            report['session_started_at_utc'] = started; save()
            while not completed(read_session(config.session, started), config.release_phase):
                if clock() >= deadline: raise SyncError('release_wait_deadline')
                save()
                sleep(min(config.poll_seconds, max(0., deadline - clock())))
            read_session(config.session, started)  # Fail before constructing credentials/starting a copy.
            client = client or RemoteClient(config)
            wrapper = retry('remote_wrapper_and_sha256', lambda: client.fetch(config))
            wrapper = validate_wrapper(wrapper)
            destination = safe_path(config.output / wrapper['archive'])
            partial = safe_path(destination.with_name(destination.name + '.parallel.partial'))
            partial_state = safe_path(destination.with_name(destination.name + '.parallel.partial.json'))
            if destination.exists() and partial.exists(): raise SyncError('multiple_local_archive_entities')
            free = (disk_free or (lambda path: shutil.disk_usage(path).free))(config.output)
            retained = sum(min(path.stat().st_blocks * 512, wrapper['size_bytes'])
                           for path in (destination, partial) if path.exists())
            if free + retained < wrapper['size_bytes'] + MARGIN: raise SyncError('insufficient_cloud_disk')
            atomic_json(config.output / 'stage3_runtime_archive.json', wrapper)
            report.update(status='PREPARING_RELEASE_ZIP', archive_bytes=wrapper['size_bytes'],
                archive_sha256=wrapper['sha256'], cloud_free_bytes_before=free)
            save()
            def progress():
                while not progress_stop.wait(config.poll_seconds):
                    try:
                        if partial_state.is_file() and partial_state.stat().st_size < 8 * 1024 ** 2:
                            state = json.loads(partial_state.read_text())
                            segment = state.get('segment_bytes'); parts = state.get('completed')
                            if (state.get('expected_sha256') == wrapper['sha256']
                                    and type(segment) is int and 1 <= segment <= 64 * 1024 ** 2
                                    and isinstance(parts, dict) and len(parts) <= 65536
                                    and all(isinstance(key, str) and re.fullmatch(r'0|[1-9][0-9]{0,4}', key)
                                            and int(key) * segment < wrapper['size_bytes'] for key in parts)):
                                report['completed_segments_reported'] = len(parts)
                                report['segment_bytes'] = segment
                                report['completed_bytes_reported'] = sum(min(segment,
                                    wrapper['size_bytes'] - int(key) * segment) for key in parts)
                        save()
                    except Exception: pass
            writer = threading.Thread(target=progress, daemon=True, name='asset-return-progress'); writer.start()
            remote_path = str(PurePosixPath(config.remote_wrapper).parent / wrapper['archive'])
            def transfer():
                read_session(config.session, started)
                if destination.exists() and (destination.stat().st_size != wrapper['size_bytes']
                        or file_sha256(destination) != wrapper['sha256']):
                    raise SyncError('existing_local_archive_mismatch')
                report.update(status='DOWNLOADING_RELEASE_ZIP', download_started=True); save()
                with download_deadline(deadline - clock()):
                    value = (downloader or client.download)(config, remote_path, destination, wrapper)
                if (value.get('verified') is not True or value.get('bytes') != wrapper['size_bytes']
                        or value.get('sha256') != wrapper['sha256']): raise SyncError('download_verification_missing')
                return value
            value = retry('parallel_zip_download', transfer)
            progress_stop.set(); writer.join(timeout=config.poll_seconds + 1)
            report.update(status='ZIP_RETURN_VERIFIED_WAITING_FOR_OFFLINE400', cloud_copy_sha256=value['sha256'],
                cloud_copy_bytes=value['bytes'], resumed_bytes=value.get('resumed_bytes', 0),
                **validate_zip(destination, wrapper))
            save()
            while not completed(read_session(config.session, started), 'offline-400'):
                if clock() >= deadline: raise SyncError('offline400_wait_deadline')
                save()
                sleep(min(config.poll_seconds, max(0., deadline - clock())))
            report.update(status='ZIP_RETURN_VERIFIED_AWAITING_LOG_RETURN', offline400_exit_code=0,
                log_return_verified=False, root_must_verify_logs_before_signing_ack=True)
            save(); return report
        except Exception as error:
            report.update(status='ASSET_RETURN_FAILED', error_class=type(error).__name__,
                error_category=error.category if isinstance(error, SyncError) else 'asset_return_operation_failed')
            save(); return report
        finally:
            progress_stop.set()
            if writer is not None: writer.join(timeout=config.poll_seconds + 1)
            if client is not None:
                try: client.close()
                except Exception: pass
            config.pid_file.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = Config()
    for name in ('session', 'env-file', 'output', 'pid-file', 'report', 'project-root'):
        parser.add_argument('--' + name, type=Path, default=getattr(defaults, name.replace('-', '_')))
    for name in ('remote-wrapper', 'remote-python', 'run-id', 'release-phase'):
        parser.add_argument('--' + name, default=getattr(defaults, name.replace('-', '_')))
    parser.add_argument('--timeout-seconds', type=float, default=defaults.timeout_seconds)
    parser.add_argument('--poll-seconds', type=float, default=defaults.poll_seconds)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    try:
        report = run(Config(**vars(args)))
        print(json.dumps({key: report[key] for key in ('status', 'run_id', 'release_phase', 'archive_bytes', 'cloud_copy_bytes',
            'error_class', 'error_category', 'ack_signed', 'queue_modified', 'shutdown_performed') if key in report}))
        return 0 if report['status'] in {'PLAN_ONLY', 'SYNC_ALREADY_RUNNING', 'ZIP_RETURN_VERIFIED_AWAITING_LOG_RETURN'} else 1
    except Exception as error:
        print(json.dumps({'status': 'ASSET_RETURN_FAILED', 'error_class': type(error).__name__,
            'error_category': error.category if isinstance(error, SyncError) else 'asset_return_configuration_failed'}))
        return 1


if __name__ == '__main__': raise SystemExit(main())
