"""Bounded authenticated Jupyter Range downloads with verified local recovery.

This is an explicit alternative to RemoteExecutor.download_stream. It never
falls back to a terminal and does not change the executor's existing methods.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import contextlib
import copy
from email.utils import parsedate_to_datetime
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import stat
import threading
import time
import uuid

from .autodl_remote import RemoteError


BLOCK_BYTES = 1024 * 1024
MAX_SEGMENTS = 65536
MAX_STATE_BYTES = 8 * 1024 * 1024
FORMAT = "casmi26-jupyter-parallel-stream-v1"


class _IntegrityError(RuntimeError):
    """Static reason for discarding unsafe transfer state."""


class _InterruptedError(RuntimeError):
    """Static reason for an interrupted, potentially recoverable transfer."""


def _validators(headers):
    etag, modified = headers.get("ETag"), headers.get("Last-Modified")
    for value in (etag, modified):
        if value is not None and (not isinstance(value, str) or len(value) > 1024
                                  or any(ord(c) < 32 or ord(c) == 127 for c in value)):
            raise _IntegrityError("Invalid HTTP entity validator")
    strong = etag if etag and not etag.startswith("W/") else None
    if strong and not re.fullmatch(r'"[^"\r\n]*"', strong):
        raise _IntegrityError("Invalid strong HTTP entity validator")
    if modified:
        try:
            if parsedate_to_datetime(modified).tzinfo is None:
                raise ValueError
        except (ValueError, TypeError, OverflowError):
            raise _IntegrityError("Invalid HTTP modification validator") from None
    value = {"etag": etag, "strong_etag": strong, "last_modified": modified}
    if not (strong or modified):
        raise _IntegrityError("Parallel ranges require a strong ETag or Last-Modified")
    return value


def _private_file(path):
    if path.is_symlink():
        raise _IntegrityError("Transfer state must not be a symbolic link")
    if path.exists():
        info = path.stat()
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                or info.st_nlink != 1):
            raise _IntegrityError("Transfer state must be an owned regular file with one link")
        path.chmod(0o600)


def _save_state(path, state):
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex)
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w") as handle:
            json.dump(state, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _clone_http_session(source):
    """Snapshot auth/cookies/TLS settings; never share mutable sessions in threads."""
    import requests
    target = requests.Session()
    target.headers.clear()
    target.headers.update(dict(source.headers))
    target.cookies = copy.deepcopy(source.cookies)
    target.auth = source.auth
    target.verify, target.cert = source.verify, source.cert
    target.proxies = dict(source.proxies)
    target.trust_env = source.trust_env
    return target


def _requester(executor):
    value = copy.copy(executor)
    value._http = _clone_http_session(executor._http)
    value._ssh = None
    return value


def _read_hash(descriptor, start, length):
    value = hashlib.sha256()
    while length:
        block = os.pread(descriptor, min(BLOCK_BYTES, length), start)
        if not block:
            raise _IntegrityError("Local partial ended before its declared segment")
        value.update(block)
        start += len(block)
        length -= len(block)
    return value.hexdigest()


def _pwrite_all(descriptor, block, offset):
    view = memoryview(block)
    while view:
        written = os.pwrite(descriptor, view, offset)
        if written <= 0:
            raise _InterruptedError("Local segment write did not make progress")
        offset += written
        view = view[written:]


def _check_response(response, start, end, total, validators=None):
    if response.status_code != 206:
        raise _IntegrityError("Server ignored the exact requested range or redirected it")
    headers = response.headers
    if headers.get("Content-Encoding", "identity").lower() != "identity":
        raise _IntegrityError("Compressed range responses are not raw artifact bytes")
    length = headers.get("Content-Length")
    if length is None or not re.fullmatch(r"[0-9]+", length) or int(length) != end - start + 1:
        raise _IntegrityError("HTTP range length differs from the exact segment")
    match = re.fullmatch(r"bytes ([0-9]+)-([0-9]+)/([0-9]+)", headers.get("Content-Range", ""))
    if not match or tuple(map(int, match.groups())) != (start, end, total):
        raise _IntegrityError("HTTP Content-Range differs from the exact segment and artifact")
    current = _validators(headers)
    if validators is not None and current != validators:
        raise _IntegrityError("HTTP entity changed between segments or resumptions")
    return current


def download_stream_parallel(executor, remote, local, *, expected_sha256,
                             expected_bytes, workers=8, segment_bytes=8 * 1024 * 1024,
                             resume=True, keep_partial=True):
    """Download exact ranges to a private local file, then verify and publish.

    At most 16 independent authenticated sessions and one 1-MiB block per worker
    are used. Sidecars contain only source/path hashes, entity validators and
    completed-segment SHA-256 values. Every completed segment is rehashed before
    reuse. Partially written or cancelled segments are never marked complete.
    Interruption may retain completed segments; protocol/integrity errors discard
    them. All requests use the executor's bounded timeout and forbid redirects.
    """
    started = time.monotonic()
    partial = state_path = descriptor = None
    own_state, state = False, None
    stop, integrity_failure = threading.Event(), threading.Event()
    active, active_lock, state_lock = set(), threading.Lock(), threading.Lock()
    clients = []
    pool = None
    resumed_bytes = 0

    def discard():
        if own_state:
            partial.unlink(missing_ok=True)
            state_path.unlink(missing_ok=True)

    def stop_workers():
        stop.set()
        with active_lock:
            responses = list(active)
        for response in responses:
            with contextlib.suppress(Exception):
                response.close()

    def track_response(response):
        with active_lock:
            active.add(response)
        return response

    def close_response(response):
        with active_lock:
            active.discard(response)
        with contextlib.suppress(Exception):
            response.close()

    def bounds(index):
        start = index * segment_bytes
        return start, min(start + segment_bytes, expected_bytes) - 1

    def result():
        return {"verified": True, "sha256": expected_sha256, "bytes": expected_bytes,
                "resumed_bytes": resumed_bytes, "downloaded_bytes": expected_bytes - resumed_bytes,
                "workers": workers, "segment_bytes": segment_bytes,
                "transport": "jupyter-https-parallel", "elapsed_seconds": time.monotonic() - started}

    def get_range(client, start, end, validators=None):
        headers = {"Accept-Encoding": "identity", "Range": f"bytes={start}-{end}"}
        if validators:
            headers["If-Range"] = validators["strong_etag"] or validators["last_modified"]
        # Reuse the executor's authenticated session and XSRF policy, but track
        # the raw response before checking status. Legacy _request checks HTTP
        # errors before returning, which would hide an unclosed streaming body.
        xsrf = next((cookie.value for cookie in client._http.cookies if cookie.name == "_xsrf"), None)
        if xsrf:
            headers["X-XSRFToken"] = xsrf
        response = track_response(client._http.request("GET", client._api_base + suffix,
            headers=headers, stream=True, allow_redirects=False, timeout=client.config.timeout))
        return response

    def run_worker(client, pending):
        try:
            while not stop.is_set():
                try:
                    index = pending.get_nowait()
                except queue.Empty:
                    return
                start, end = bounds(index)
                response = None
                try:
                    response = get_range(client, start, end, state["validators"])
                    _check_response(response, start, end, expected_bytes, state["validators"])
                    received, digest = 0, hashlib.sha256()
                    for block in response.iter_content(chunk_size=BLOCK_BYTES):
                        if stop.is_set():
                            return
                        if not block:
                            continue
                        if not isinstance(block, bytes) or len(block) > BLOCK_BYTES or received + len(block) > end - start + 1:
                            raise _IntegrityError("Range response exceeds its segment or bounded block size")
                        _pwrite_all(descriptor, block, start + received)
                        digest.update(block)
                        received += len(block)
                    if stop.is_set():
                        return
                    if received != end - start + 1:
                        raise _InterruptedError("HTTP body was truncated before the segment end")
                    with state_lock:
                        if stop.is_set():
                            return
                        os.fsync(descriptor)
                        updated = {**state, "completed": {**state["completed"], str(index): digest.hexdigest()}}
                        _save_state(state_path, updated)
                        state["completed"] = updated["completed"]
                finally:
                    if response is not None:
                        close_response(response)
        except BaseException as error:
            if isinstance(error, _IntegrityError):
                integrity_failure.set()
            stop_workers()
            raise

    try:
        timeout = executor.config.timeout
        if (not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256)
                or type(expected_bytes) is not int or expected_bytes < 0
                or type(workers) is not int or not 1 <= workers <= 16
                or type(segment_bytes) is not int or not 1 <= segment_bytes <= 64 * 1024 * 1024
                or type(resume) is not bool or type(keep_partial) is not bool
                or type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= 60
                or not hasattr(os, "pwrite") or not hasattr(os, "pread")):
            raise _IntegrityError("Expected hashes, sizes, worker/segment bounds and a bounded timeout are required")
        if not isinstance(remote, str) or any(ord(c) < 32 or ord(c) == 127 for c in remote):
            raise _IntegrityError("Transfer path must not contain control characters")
        contents = executor._contents_path(remote)
        suffix = "files/" + contents.removeprefix("api/contents/")
        count = (expected_bytes + segment_bytes - 1) // segment_bytes
        if count > MAX_SEGMENTS:
            raise _IntegrityError("Segment count exceeds the bounded resume manifest")
        local = Path(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        partial = local.with_name(local.name + ".parallel.partial")
        state_path = local.with_name(local.name + ".parallel.partial.json")
        for path in (local, partial, state_path):
            _private_file(path)
        own_state = True
        if local.is_file() and local.stat().st_size == expected_bytes:
            with local.open("rb") as handle:
                if _read_hash(handle.fileno(), 0, expected_bytes) == expected_sha256:
                    discard()
                    resumed_bytes = expected_bytes
                    return result()
        if expected_bytes == 0:
            if expected_sha256 != hashlib.sha256(b"").hexdigest():
                raise _IntegrityError("Empty artifact SHA-256 differs from expected bytes")
            descriptor = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            os.fsync(descriptor)
            os.close(descriptor)
            descriptor = None
            partial.replace(local)
            discard()
            return result()
        executor.connect()
        if executor.transport != "jupyter-https":
            raise _IntegrityError("Parallel raw-file download requires the Jupyter HTTPS transport")
        binding = {"format": FORMAT, "source_sha256": hashlib.sha256((executor._api_base + suffix).encode()).hexdigest(),
                   "remote_path_sha256": hashlib.sha256(remote.encode()).hexdigest(),
                   "expected_sha256": expected_sha256, "expected_bytes": expected_bytes, "segment_bytes": segment_bytes}
        if not resume:
            discard()
        if partial.exists() or state_path.exists():
            if not partial.is_file() or not state_path.is_file() or state_path.stat().st_size > MAX_STATE_BYTES:
                raise _IntegrityError("Partial and bounded resume metadata must both exist")
            try:
                state = json.loads(state_path.read_text())
            except (ValueError, UnicodeError):
                raise _IntegrityError("Invalid resume JSON metadata") from None
            if (not isinstance(state, dict) or set(state) != set(binding) | {"validators", "completed"}
                    or any(state.get(k) != v for k, v in binding.items())
                    or not isinstance(state["validators"], dict)
                    or set(state["validators"]) != {"etag", "strong_etag", "last_modified"}
                    or _validators({"ETag": state["validators"]["etag"], "Last-Modified": state["validators"]["last_modified"]}) != state["validators"]
                    or not isinstance(state["completed"], dict) or len(state["completed"]) > count
                    or partial.stat().st_size != expected_bytes):
                raise _IntegrityError("Resume state belongs to a different source, entity or artifact")
            descriptor = os.open(partial, os.O_RDWR | getattr(os, "O_NOFOLLOW", 0))
            for key, digest in state["completed"].items():
                if (not isinstance(key, str) or len(key) > 5 or not re.fullmatch(r"0|[1-9][0-9]*", key) or int(key) >= count
                        or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
                    raise _IntegrityError("Invalid completed-segment metadata")
                start, end = bounds(int(key))
                if _read_hash(descriptor, start, end - start + 1) != digest:
                    raise _IntegrityError("Completed local segment SHA-256 differs from its resume record")
                resumed_bytes += end - start + 1
        missing = [i for i in range(count) if state is None or str(i) not in state["completed"]]
        if missing:
            client = _requester(executor)
            clients.append(client)
            response = get_range(client, 0, 0, state["validators"] if state else None)
            try:
                validators = _check_response(response, 0, 0, expected_bytes, state["validators"] if state else None)
                probe_bytes = 0
                for block in response.iter_content(chunk_size=1):
                    if not isinstance(block, bytes) or len(block) > 1 or probe_bytes + len(block) > 1:
                        raise _IntegrityError("Range capability probe did not return exactly one byte")
                    probe_bytes += len(block)
                if probe_bytes != 1:
                    raise _InterruptedError("Range capability probe was truncated")
            finally:
                close_response(response)
            if state is None:
                descriptor = os.open(partial, os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
                os.ftruncate(descriptor, expected_bytes)
                os.fsync(descriptor)
                state = {**binding, "validators": validators, "completed": {}}
                _save_state(state_path, state)
            pending = queue.Queue()
            for index in missing:
                pending.put(index)
            for _ in range(min(workers, len(missing)) - 1):
                clients.append(_requester(executor))
            pool = ThreadPoolExecutor(max_workers=min(workers, len(missing)), thread_name_prefix="autodl-range")
            futures = [pool.submit(run_worker, value, pending) for value in clients]
            for future in as_completed(futures):
                future.result()
            pool.shutdown(wait=True, cancel_futures=True)
            pool = None
        if len(state["completed"]) != count or os.fstat(descriptor).st_size != expected_bytes:
            raise _IntegrityError("Completed segment coverage or local byte count is incomplete")
        os.fsync(descriptor)
        if _read_hash(descriptor, 0, expected_bytes) != expected_sha256:
            raise _IntegrityError("Whole downloaded artifact SHA-256 mismatch")
        os.close(descriptor)
        descriptor = None
        partial.replace(local)
        discard()
        return result()
    except BaseException as error:
        stop_workers()
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
            pool = None
        if descriptor is not None:
            with contextlib.suppress(Exception):
                os.close(descriptor)
            descriptor = None
        try:
            retain = (keep_partial and not isinstance(error, _IntegrityError) and not integrity_failure.is_set()
                      and own_state and isinstance(state, dict) and bool(state.get("completed"))
                      and partial.is_file() and not partial.is_symlink() and state_path.is_file())
        except Exception:
            retain = False
        cleanup_failed = False
        if not retain:
            try:
                discard()
            except Exception:
                cleanup_failed = True
        detail = str(error) if isinstance(error, (_IntegrityError, _InterruptedError)) else type(error).__name__
        if cleanup_failed:
            detail += "; partial cleanup failed"
        raise RemoteError(executor._safe("Parallel streaming download failed: " + detail)) from None
    finally:
        stop_workers()
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        if descriptor is not None:
            with contextlib.suppress(Exception):
                os.close(descriptor)
        for client in clients:
            with contextlib.suppress(Exception):
                client._http.close()
