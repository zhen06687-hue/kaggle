#!/usr/bin/env python3
"""Verify a signed asset-return acknowledgement before the final archive phase.

Standard library only. This gate hashes the real deployment archive, waits for
the control plane's acknowledgement, and writes a small report. It never copies
assets, changes a queue, or powers off a host. The signing control plane must
finish both its verified archive download and log return before signing.
The wait timeout is capped at two hours; polling intervals at sixty seconds.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile
import time

RECEIPT_FIELDS = frozenset({'run_id', 'archive_sha256', 'archive_bytes',
    'cloud_copy_sha256', 'cloud_copy_bytes', 'completed_at_utc'})
SHA256 = re.compile(r'[0-9a-f]{64}')
MAX_JSON_BYTES = 64 * 1024
HASH_CHUNK_BYTES = 8 * 1024 * 1024


class AssetReturnError(RuntimeError):
    def __init__(self, category):
        self.category = category
        super().__init__(category)


def canonical_payload(payload):
    if not isinstance(payload, dict) or set(payload) != RECEIPT_FIELDS:
        raise AssetReturnError('receipt_schema_mismatch')
    return json.dumps(payload, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode('utf-8')


def receipt_hmac(payload, nonce):
    """Shared signer contract; the nonce is never included in the receipt."""
    return hmac.new(nonce.encode('utf-8'), canonical_payload(payload), hashlib.sha256).hexdigest()


def checked_path(path):
    path = Path(path)
    if not path.is_absolute() or '..' in path.parts:
        raise AssetReturnError('absolute_normalized_path_required')
    current = Path(path.anchor)
    for component in path.parts[1:]:
        current /= component
        if current.is_symlink():
            raise AssetReturnError('symlink_path_rejected')
    return path


def identity(status):
    return (status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns)


def read_json_file(path, *, private=False):
    path = checked_path(path)
    descriptor = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
    with os.fdopen(descriptor, 'rb') as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or (private and before.st_mode & 0o077):
            raise AssetReturnError('private_regular_config_required' if private else 'regular_receipt_required')
        content = stream.read(MAX_JSON_BYTES + 1)
        if len(content) > MAX_JSON_BYTES:
            raise AssetReturnError('json_size_limit')
        if identity(before) != identity(os.fstat(stream.fileno())) or identity(before) != identity(path.stat()):
            raise AssetReturnError('json_entity_changed')
    try:
        return json.loads(content)
    except (ValueError, UnicodeError):
        raise AssetReturnError('invalid_json') from None


@dataclass(frozen=True, repr=False)
class GateConfig:
    run_id: str
    receipt_nonce: str
    archive_path: Path
    receipt_path: Path
    report_path: Path
    timeout_seconds: float
    poll_seconds: float

    def __repr__(self):
        return 'GateConfig(private_values_omitted=True)'

    @classmethod
    def from_file(cls, path):
        value = read_json_file(path, private=True)
        fields = {'run_id', 'receipt_nonce', 'archive_path', 'receipt_path', 'report_path',
                  'timeout_seconds', 'poll_seconds'}
        if not isinstance(value, dict) or set(value) != fields:
            raise AssetReturnError('config_schema_mismatch')
        for key in ('archive_path', 'receipt_path', 'report_path'):
            value[key] = Path(value[key])
        config = cls(**value)
        config.validate()
        if checked_path(path) in {config.archive_path, config.receipt_path, config.report_path}:
            raise AssetReturnError('config_artifact_path_collision')
        return config

    def validate(self):
        if not isinstance(self.run_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', self.run_id):
            raise AssetReturnError('invalid_run_id')
        if (not isinstance(self.receipt_nonce, str) or not 32 <= len(self.receipt_nonce) <= 256
                or not self.receipt_nonce.isascii() or any(char.isspace() for char in self.receipt_nonce)):
            raise AssetReturnError('invalid_private_nonce')
        for number, limit in ((self.timeout_seconds, 7200), (self.poll_seconds, 60)):
            if type(number) not in (int, float) or not math.isfinite(number) or not 0 < number <= limit:
                raise AssetReturnError('invalid_wait_bounds')
        paths = [checked_path(path) for path in (self.archive_path, self.receipt_path, self.report_path)]
        if len(set(paths)) != 3:
            raise AssetReturnError('artifact_path_collision')


def write_report(path, report):
    path = checked_path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    checked_path(path)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name + '-', dir=path.parent)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, 'w') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try: os.fsync(directory)
        finally: os.close(directory)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


def validate_receipt(receipt, config, archive_sha256, archive_bytes):
    if not isinstance(receipt, dict) or set(receipt) != RECEIPT_FIELDS | {'hmac_sha256'}:
        raise AssetReturnError('receipt_schema_mismatch')
    payload = {key: receipt[key] for key in RECEIPT_FIELDS}
    signature = receipt['hmac_sha256']
    if not isinstance(signature, str) or not SHA256.fullmatch(signature):
        raise AssetReturnError('receipt_signature_invalid')
    try:
        expected = receipt_hmac(payload, config.receipt_nonce)
    except (ValueError, TypeError):
        raise AssetReturnError('receipt_payload_invalid') from None
    if not hmac.compare_digest(signature, expected):
        raise AssetReturnError('receipt_signature_mismatch')
    if (payload['run_id'] != config.run_id
            or payload['archive_sha256'] != archive_sha256 or payload['cloud_copy_sha256'] != archive_sha256
            or type(payload['archive_bytes']) is not int or type(payload['cloud_copy_bytes']) is not int
            or payload['archive_bytes'] != archive_bytes or payload['cloud_copy_bytes'] != archive_bytes):
        raise AssetReturnError('receipt_archive_binding_mismatch')
    try:
        completed = datetime.fromisoformat(payload['completed_at_utc'].replace('Z', '+00:00'))
        if completed.utcoffset() is None or completed.utcoffset().total_seconds() != 0:
            raise ValueError
    except (AttributeError, TypeError, ValueError):
        raise AssetReturnError('receipt_completion_time_invalid') from None
    return payload


def wait_for_asset_return(config, *, clock=time.monotonic, sleep=time.sleep):
    config.validate()
    deadline = clock() + config.timeout_seconds
    report = {'status': 'ASSETS_RETURN_FAILED', 'run_id': config.run_id,
              'actual_archive_hashed': False, 'signed_receipt_verified': False,
              'shutdown_performed': False, 'queue_modified': False}
    try:
        path = checked_path(config.archive_path)
        descriptor = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
        with os.fdopen(descriptor, 'rb') as archive:
            initial = os.fstat(archive.fileno())
            if not stat.S_ISREG(initial.st_mode) or initial.st_size < 1:
                raise AssetReturnError('nonempty_regular_archive_required')
            fingerprint = identity(initial)
            def unchanged():
                checked_path(path)
                if fingerprint != identity(path.stat()) or fingerprint != identity(os.fstat(archive.fileno())):
                    raise AssetReturnError('archive_entity_changed')
            digest = hashlib.sha256()
            count = 0
            while True:
                if clock() >= deadline: raise AssetReturnError('asset_return_timeout')
                block = archive.read(HASH_CHUNK_BYTES)
                if not block: break
                digest.update(block); count += len(block)
            unchanged()
            if count != initial.st_size: raise AssetReturnError('archive_entity_changed')
            actual_sha = digest.hexdigest()
            report.update(actual_archive_hashed=True, archive_sha256=actual_sha, archive_bytes=count)
            # A pre-existing receipt cannot bypass the complete real-file hash.
            while True:
                unchanged()
                if clock() >= deadline: raise AssetReturnError('asset_return_timeout')
                checked_path(config.receipt_path)
                if config.receipt_path.exists():
                    receipt = read_json_file(config.receipt_path)
                    payload = validate_receipt(receipt, config, actual_sha, count)
                    unchanged()
                    report.update(status='ASSETS_RETURN_VERIFIED', signed_receipt_verified=True,
                        cloud_copy_sha256=payload['cloud_copy_sha256'], cloud_copy_bytes=payload['cloud_copy_bytes'],
                        completed_at_utc=payload['completed_at_utc'])
                    break
                sleep(min(config.poll_seconds, max(0., deadline - clock())))
    except Exception as error:
        report.update(status='ASSETS_RETURN_FAILED', error_class=type(error).__name__,
            error_category=error.category if isinstance(error, AssetReturnError) else 'asset_verification_failed')
    write_report(config.report_path, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = wait_for_asset_return(GateConfig.from_file(args.config))
        print(json.dumps(report, allow_nan=False))
        return 0 if report['status'] == 'ASSETS_RETURN_VERIFIED' else 1
    except Exception as error:
        print(json.dumps({'status': 'ASSETS_RETURN_FAILED', 'error_class': type(error).__name__,
            'error_category': error.category if isinstance(error, AssetReturnError) else 'gate_configuration_or_report_failed'}))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
