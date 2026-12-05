#!/usr/bin/env python3
"""Control queued AutoDL phases; archive results and require approval to power off.

The queue is a private local JSON file: {"phases":[{"id":"...","command":"..."}],
"finish":false}. Optional background:true phases may overlap one foreground;
depends_on lists prerequisite IDs. --resume adopts persisted active jobs.
The controller accepts additional phases while running. Queue completion, ACKs,
errors and interrupts never authorize shutdown under the default policy.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import signal
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.autodl_remote import RemoteError, RemoteExecutor, REMOTE_ROOT
from src.utils.runtime import redact_sensitive


def archive(executor, remote_path, target):
    with tempfile.TemporaryDirectory(prefix="casmi26-log-") as directory:
        temporary = Path(directory) / "log"
        executor.download(remote_path, temporary)
        Path(target).write_text(redact_sensitive(temporary.read_text(errors="replace")))


def _checkpoint(output, record):
    """Replace session state atomically; dispatch intent must survive a controller crash."""
    target = Path(output) / "session.json"
    descriptor, name = tempfile.mkstemp(prefix=".session-", suffix=".json", dir=output)
    try:
        with os.fdopen(descriptor, "w") as handle:
            json.dump(record, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, target)
    finally:
        if os.path.exists(name):
            os.unlink(name)


class ReadOnlyOperationFailed(RuntimeError):
    """A bounded read failed; its message contains no remote response payload."""


def _controller_error(error):
    """Keep local policy failures useful and external response bodies out of logs."""
    name = type(error).__name__
    message = str(error)
    external = type(error).__module__.startswith(("requests", "websocket", "paramiko", "urllib3", "http"))
    if (isinstance(error, RemoteError) or external
            or re.search(r"(?i)<html|<!doctype|set-cookie:|authorization:|handshake status", message)):
        return name + ": remote transport/dispatch failure (response payload omitted)"
    return name + ": " + redact_sensitive(message).replace("\r", " ").replace("\n", " ")[:512]


def _scrub_stored_errors(value, error_context=False):
    """Old controller error bodies must not reappear in a resumed journal."""
    if isinstance(value, dict):
        for key, child in value.items():
            value[key] = _scrub_stored_errors(child, error_context or key == "error"
                                             or key == "archive_errors" or key.endswith("_error"))
    elif isinstance(value, list):
        value = [_scrub_stored_errors(child, error_context) for child in value]
    elif isinstance(value, str) and error_context:
        if (len(value) > 512 or re.search(r"(?i)<html|<!doctype|set-cookie|authorization|handshake status|remoteerror:|websocket", value)):
            return "Stored remote error payload omitted"
        return redact_sensitive(value).replace("\r", " ").replace("\n", " ")
    return value


@contextmanager
def _finalization_signals():
    """Protect final log archival and checkpoint updates from repeated signals."""
    previous = {}
    try:
        for signum in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            try:
                handler = signal.getsignal(signum)
                signal.signal(signum, signal.SIG_IGN)
                previous[signum] = handler
            except (OSError, ValueError):
                # signal.signal is unavailable outside the main Python thread.
                pass
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _connect_selected(executor, *, prefer_jupyter=False):
    """Keep every configured endpoint available for the eventual shutdown proof."""
    original = getattr(executor, "config", None)
    if not prefer_jupyter or original is None:
        return executor.connect()
    executor.config = replace(original, host="")
    try:
        return executor.connect()
    finally:
        executor.config = original


def read_only_retry(operation, callback, *, record, output=None, reconnect=None,
                    attempts=5, backoff_seconds=1.):
    """Retry read-only callbacks; mutation dispatch must never use this helper.

    A failed reconnect consumes an attempt too, so reconnect failures cannot
    create a nested or unlimited retry loop. Only exception types are journaled.
    """
    if not 1 <= attempts <= 5 or not 0 <= backoff_seconds <= 8:
        raise ValueError("Read retry policy requires 1..5 attempts and 0..8 second base backoff")
    if not re.fullmatch(r"[A-Za-z0-9:_-]{1,128}", operation):
        raise ValueError("Read retry operation must be a safe categorical identifier")
    for attempt in range(1, attempts + 1):
        failure_stage = "read"
        try:
            if attempt > 1 and reconnect is not None:
                failure_stage = "reconnect"
                reconnect()
                failure_stage = "read"
            return callback()
        except Exception as error:
            retry = attempt < attempts
            delay = min(8., backoff_seconds * 2 ** (attempt - 1)) if retry else 0.
            entry = {"operation": operation, "attempt": attempt, "exception_type": type(error).__name__,
                     "failure_stage": failure_stage,
                     "retry_scheduled": retry, "delay_seconds": delay,
                     "at_utc": datetime.now(timezone.utc).isoformat()}
            journal = record.setdefault("read_retry_journal", [])
            journal.append(entry)
            if len(journal) > 1000:
                del journal[0]
                record["older_read_retry_events_omitted"] = record.get("older_read_retry_events_omitted", 0) + 1
            print(json.dumps({"read_retry": entry}), flush=True)
            if output is not None:
                try:
                    _checkpoint(output, record)
                except Exception as checkpoint_error:
                    record["retry_checkpoint_error"] = type(checkpoint_error).__name__
            if not retry:
                raise ReadOnlyOperationFailed(
                    "Read-only operation failed after " + str(attempts) + " attempts: " + operation +
                    " (" + type(error).__name__ + ")") from None
            if delay:
                time.sleep(delay)


def _validate_plan(plan, record):
    phases = plan.get("phases")
    if not isinstance(phases, list):
        raise ValueError("Queue phases must be a list")
    by_id = {}
    known = {item["id"] for item in record["phases"]} | set(record["active_phases"])
    for phase in phases:
        name = phase.get("id") if isinstance(phase, dict) else None
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", name):
            raise ValueError("Unsafe phase identifier")
        if name in by_id:
            raise ValueError("Duplicate queued phase identifier: " + name)
        dependencies = phase.get("depends_on", [])
        if not isinstance(dependencies, list) or not all(isinstance(key, str) for key in dependencies):
            raise ValueError("Phase depends_on must be a list of identifiers")
        if not isinstance(phase.get("background", False), bool):
            raise ValueError("Phase background must be a boolean")
        if (name not in known and phase.get("adopt_existing") is not True
                and (not isinstance(phase.get("command"), str) or not phase["command"].strip())):
            raise ValueError("New phase requires a nonempty command: " + name)
        by_id[name] = phase
    known |= set(by_id)
    visiting, visited = set(), set()
    def visit(name):
        if name in visiting:
            raise ValueError("Cyclic phase dependency: " + name)
        if name in visited or name not in by_id:
            return
        visiting.add(name)
        for dependency in by_id[name].get("depends_on", []):
            if dependency not in known:
                raise ValueError("Unknown phase dependency: " + dependency)
            visit(dependency)
        visiting.remove(name)
        visited.add(name)
    for name in by_id:
        visit(name)
    return phases


def control(executor, queue, output, *, poll_seconds=10., idle_seconds=3600., resume=False,
            read_attempts=5, read_backoff_seconds=1., jupyter_only=False,
            shutdown_policy="require-approval"):
    """Run queued jobs, overlapping backgrounds with at most one foreground.

    A resumed controller adopts every persisted active PID, including an
    ambiguous pre-dispatch checkpoint; it never restarts that job implicitly.
    """
    if not 1 <= read_attempts <= 5 or not 0 <= read_backoff_seconds <= 8:
        raise ValueError("Invalid bounded read retry policy")
    if shutdown_policy not in {"require-approval", "auto"}:
        raise ValueError("Invalid shutdown policy")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "session.json"
    now = lambda: datetime.now(timezone.utc).isoformat()
    if resume:
        if not state_path.is_file():
            raise ValueError("--resume requires an existing session.json in the output directory")
        record = _scrub_stored_errors(json.loads(state_path.read_text()))
        record.setdefault("phases", [])
        record.setdefault("active_phases", {})
        previous = {key: record.pop(key) for key in ("finished_at_utc", "error", "shutdown", "shutdown_error")
                    if key in record}
        record.setdefault("resumptions", []).append({"resumed_at_utc": now(), "previous_outcome": previous})
        record["autodl_shutdown_verified"] = False
    else:
        if state_path.is_file():
            previous = json.loads(state_path.read_text())
            if previous.get("active_phases"):
                raise ValueError("Existing session has active phases; use --resume to avoid duplicate jobs")
        record = {"started_at_utc": now(), "phases": [], "active_phases": {},
                  "autodl_shutdown_verified": False}
    record["read_retry_policy"] = {"max_attempts": read_attempts, "base_delay_seconds": read_backoff_seconds,
                                   "max_delay_seconds": 8., "mutation_retry_enabled": False}
    # The current invocation's policy always wins over a previous session's.
    record["shutdown_policy"] = shutdown_policy
    record["shutdown_pending_approval"] = False
    connected = False
    idle_since = time.monotonic()
    def reconnect():
        prefer_jupyter = jupyter_only or record.get("transport") == "jupyter-https"
        executor.close()
        record["transport"] = _connect_selected(executor, prefer_jupyter=prefer_jupyter)
    def read(operation, callback, *, reconnect_after_failure=True):
        return read_only_retry(operation, callback, record=record, output=output,
            reconnect=reconnect if reconnect_after_failure else None,
            attempts=read_attempts, backoff_seconds=read_backoff_seconds)
    try:
        record["transport"] = read("connect", lambda: _connect_selected(executor, prefer_jupyter=jupyter_only),
                                   reconnect_after_failure=False)
        connected = True
        if not resume:
            executor.run("mkdir -p " + REMOTE_ROOT + "/runtime/session")
        _checkpoint(output, record)
        for name in record["active_phases"]:
            print(json.dumps({"phase": name, "event": "resume"}), flush=True)
        while True:
            plan = json.loads(Path(queue).read_text())
            phases = _validate_plan(plan, record)
            # Poll every active job before scheduling more work. Failures leave
            # all other active jobs in state for finally archival and policy handling.
            for name, job in list(record["active_phases"].items()):
                state = read("poll:" + name, lambda: executor.poll_job(
                    pid_path=job["pid_path"], log_path=job["log_path"], tail_bytes=4096))
                job["last_polled_at_utc"] = now()
                job["pid"] = state.get("pid")
                if state["exit_code"] is None:
                    if not state["alive"]:
                        raise RuntimeError("Phase disappeared or dispatch is ambiguous; refusing to restart: " + name)
                    continue
                read("archive:" + name, lambda: archive(executor, job["log_path"], output / (name + ".log")))
                record["phases"].append({"id": name, "exit_code": state["exit_code"],
                    "completed_at_utc": now(), "background": job.get("background", False)})
                del record["active_phases"][name]
                _checkpoint(output, record)
                print(json.dumps({"phase": name, "event": "finished", "exit_code": state["exit_code"]}), flush=True)
                if state["exit_code"] != 0:
                    raise RuntimeError("Remote phase failed: " + name)
                idle_since = time.monotonic()
            if record["active_phases"]:
                _checkpoint(output, record)
            completed = {item["id"]: item["exit_code"] for item in record["phases"]}
            failed = [name for name, code in completed.items() if code != 0]
            if failed:
                raise RuntimeError("Cannot continue a session containing a failed phase: " + failed[0])
            pending = [phase for phase in phases if phase["id"] not in completed
                       and phase["id"] not in record["active_phases"]]
            foreground_active = any(not job.get("background", False)
                                    for job in record["active_phases"].values())
            started_any = False
            for phase in pending:
                if not all(dependency in completed and completed[dependency] == 0
                           for dependency in phase.get("depends_on", [])):
                    continue
                background = phase.get("background", False)
                if not background and foreground_active:
                    continue
                name = phase["id"]
                job = {"id": name, "background": background, "depends_on": phase.get("depends_on", []),
                       "log_path": REMOTE_ROOT + "/runtime/session/" + name + ".log",
                       "pid_path": REMOTE_ROOT + "/runtime/session/" + name + ".pid",
                       "state": "adopting" if phase.get("adopt_existing") is True else "launching",
                       "started_at_utc": now()}
                # Persist before start_job: a crash after a successful remote
                # dispatch must never cause the resumed controller to duplicate it.
                record["active_phases"][name] = job
                _checkpoint(output, record)
                print(json.dumps({"phase": name, "event": "adopt" if phase.get("adopt_existing") is True else "start"}), flush=True)
                if phase.get("adopt_existing") is not True:
                    executor.start_job(phase["command"], log_path=job["log_path"], pid_path=job["pid_path"])
                job["state"] = "running"
                _checkpoint(output, record)
                started_any = True
                idle_since = time.monotonic()
                if not background:
                    foreground_active = True
            remaining = [phase for phase in phases if phase["id"] not in completed]
            if not remaining and not record["active_phases"] and plan.get("finish") is True:
                break
            if not record["active_phases"] and time.monotonic() - idle_since > idle_seconds:
                raise TimeoutError("No runnable phase arrived before the idle deadline")
            if not started_any:
                time.sleep(poll_seconds)
    except BaseException as error:
        record["error"] = _controller_error(error)
        print(json.dumps({"controller_error": record["error"]}), flush=True)
    finally:
        if shutdown_policy == "require-approval":
            record["shutdown_pending_approval"] = True
            record["shutdown"] = {"shutdown_command_attempted": False,
                "shutdown_acknowledged": False, "autodl_shutdown_verified": False,
                "authorization_required": True}
            record["autodl_shutdown_verified"] = False
        try:
            if connected:
                with _finalization_signals():
                    try:
                        # Archive each remaining log independently. Even an
                        # interruption/checkpoint failure cannot bypass policy handling.
                        for name, job in record["active_phases"].items():
                            try:
                                read("archive:" + name, lambda: archive(
                                    executor, job["log_path"], output / (name + ".log")))
                                job["log_archived_at_utc"] = now()
                            except BaseException as error:
                                record.setdefault("archive_errors", {})[name] = _controller_error(error)
                            job["state"] = "interrupted"
                        try:
                            _checkpoint(output, record)
                        except Exception as error:
                            record["checkpoint_error"] = _controller_error(error)
                    finally:
                        if shutdown_policy == "auto":
                            # Compatibility only: this invocation must have
                            # separate, concrete user authorization to power off.
                            try:
                                result = executor.shutdown_and_verify(authorized=True)
                                record["shutdown"] = result
                                record["autodl_shutdown_verified"] = result["autodl_shutdown_verified"]
                            except Exception as error:
                                record["shutdown_error"] = _controller_error(error)
        finally:
            try:
                executor.close()
            finally:
                record["finished_at_utc"] = now()
                _checkpoint(output, record)
                print(json.dumps({"session_finished": True, "shutdown_verified": record["autodl_shutdown_verified"],
                    "shutdown_pending_approval": record["shutdown_pending_approval"]}), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--jupyter-only", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Adopt persisted active jobs from output/session.json")
    parser.add_argument("--read-attempts", type=int, default=5, help="Bound read-only retries to 1..5 total attempts")
    parser.add_argument("--read-backoff-seconds", type=float, default=1., help="Base retry delay, doubled up to 8 seconds")
    parser.add_argument("--shutdown-policy", choices=("require-approval", "auto"), default="require-approval",
                        help="Default leaves the instance running; auto requires separate fresh user approval")
    args = parser.parse_args()
    if args.env_file:
        if args.env_file.stat().st_mode & 0o077:
            parser.error("Private environment file must have mode 0600")
        os.environ.update(json.loads(args.env_file.read_text()))
    def interrupted(signum, frame):
        raise KeyboardInterrupt("Control-plane termination signal " + str(signum))
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    executor = RemoteExecutor.from_environment()
    if not 1 <= args.read_attempts <= 5 or not 0 <= args.read_backoff_seconds <= 8:
        parser.error("Read retries require 1..5 attempts and a 0..8 second base backoff")
    result = control(executor, args.queue, args.output, resume=args.resume,
                     read_attempts=args.read_attempts, read_backoff_seconds=args.read_backoff_seconds,
                     jupyter_only=args.jupyter_only, shutdown_policy=args.shutdown_policy)
    return 0 if "error" not in result and (args.shutdown_policy == "require-approval"
                                          or result["autodl_shutdown_verified"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
