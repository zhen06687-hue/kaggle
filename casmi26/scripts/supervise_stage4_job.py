#!/usr/bin/env python3
"""Serialize real jobs; process exit is not scientific artifact validation.

No API, shutdown, task retry, credential forwarding or source mutation occurs.
Existing failed exits require a new job/phase ID and new output paths.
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
import signal
import subprocess
import tempfile
import time


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.is_symlink():
        raise ValueError("Status symlinks are forbidden")
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix="." + path.name + ".")
    try:
        with os.fdopen(fd, "w") as handle:
            os.fchmod(handle.fileno(), 0o600)
            json.dump(value, handle, sort_keys=True, allow_nan=False)
            handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_exit(path):
    try:
        text = Path(path).read_text().strip()
    except FileNotFoundError:
        return None
    if not text:
        return None
    value = json.loads(text)
    code = value.get("exit_code", value.get("returncode")) if isinstance(value, dict) else value
    if type(code) is not int:
        raise ValueError("Exit evidence requires an integer code")
    if code == 0 and isinstance(value, dict) and value.get("status") in {"FAILED", "BLOCKED", "CANCELLED", "LAUNCH_FAILED"}:
        raise ValueError("A failed/cancelled dependency cannot supply success code zero")
    return code


def child_environment():
    forbidden = re.compile(r"^(?:KAGGLE|GH_|GITHUB|AUTODL|SSH_|AWS_|AZURE_|OPENAI_|GIT_(?:ASKPASS|CONFIG|HTTP|SSH))|TOKEN|PASSWORD|PASSWD|SECRET|API_KEY|AUTHORIZATION|CREDENTIAL|NETRC", re.I)
    return {key: value for key, value in os.environ.items() if not forbidden.search(key)
            and not re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://[^/\s]*@", value)}


def supervise(spec):
    command, cwd = spec["command"], Path(spec["cwd"])
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", spec["job_id"])
            or not isinstance(command, list) or not command or not all(isinstance(x, str) and x for x in command)
            or not cwd.is_dir() or type(spec["smoke_only"]) is not bool):
        raise ValueError("Invalid explicit job specification")
    paths = {name: Path(spec[name]) for name in ("log", "running", "exit", "gpu_lock")}
    if len(set(paths.values())) != len(paths) or any(path.is_symlink() for path in paths.values()):
        raise ValueError("Job paths must be distinct non-symlinks")
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tick = float(spec.get("poll_seconds", 1.))
    if not .02 <= tick <= 60:
        raise ValueError("Invalid heartbeat interval")
    digest = hashlib.sha256(json.dumps([command, str(cwd.resolve()), spec["smoke_only"],
        spec.get("deps", [])], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    state = {"job_id": spec["job_id"], "smoke_only": spec["smoke_only"], "supervisor_pid": os.getpid(),
             "command_sha256": digest, "scientific_completion_verified": False}
    child, stopped, requested_at = None, 0, None
    def heartbeat(status):
        atomic_json(paths["running"], {**state, "status": status, "running": True,
                    "heartbeat_at_utc": datetime.now(timezone.utc).isoformat()})
    def finish(status, code, actual=None):
        result = {**state, "status": status, "running": False, "exit_code": code,
                  "child_returncode": actual, "finished_at_utc": datetime.now(timezone.utc).isoformat()}
        atomic_json(paths["exit"], result); atomic_json(paths["running"], result)
        return code if code >= 0 else 128 - code
    def stop(signum, frame):
        nonlocal stopped, requested_at
        stopped, requested_at = signum, time.monotonic()
        if child is not None and child.poll() is None:
            try:
                os.killpg(child.pid, signum)
            except ProcessLookupError:
                pass
    job_lock = Path(str(paths["exit"]) + ".lock")
    if job_lock.is_symlink():
        raise ValueError("Job-lock symlinks are forbidden")
    with job_lock.open("a") as own:
        os.fchmod(own.fileno(), 0o600)
        try:
            fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 75
        if paths["exit"].exists():
            prior = json.loads(paths["exit"].read_text())
            if prior.get("job_id") == spec["job_id"] and prior.get("command_sha256") == digest and prior.get("status") == "SUCCEEDED" and read_exit(paths["exit"]) == 0:
                return 0
            return 73
        signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
        while True:
            if stopped:
                return finish("CANCELLED", 128 + stopped)
            ready = True
            for index, dependency in enumerate(spec.get("deps", [])):
                if type(dependency.get("required_code", 0)) is not int or dependency.get("required_code", 0) != 0:
                    raise ValueError("Dependencies require explicit successful code zero")
                try:
                    code = read_exit(dependency["exit_path"])
                except (ValueError, OSError) as error:
                    state.update(blocked_dependency=index, dependency_error_class=type(error).__name__)
                    return finish("BLOCKED", 78)
                if code is not None and code != 0:
                    state.update(blocked_dependency=index, dependency_exit_code=code)
                    return finish("BLOCKED", 78)
                ready = ready and code is not None
            if ready:
                break
            heartbeat("WAITING_DEPENDENCIES"); time.sleep(tick)
        with paths["gpu_lock"].open("a") as gpu:
            os.fchmod(gpu.fileno(), 0o600)
            while True:
                if stopped:
                    return finish("CANCELLED", 128 + stopped)
                try:
                    fcntl.flock(gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    heartbeat("WAITING_GPU"); time.sleep(tick)
            if stopped:
                return finish("CANCELLED", 128 + stopped)
            with paths["log"].open("ab") as log:
                os.fchmod(log.fileno(), 0o600)
                try:
                    child = subprocess.Popen(command, cwd=cwd, env=child_environment(), stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                        pass_fds=(own.fileno(), gpu.fileno()))
                except OSError as error:
                    state["launch_error_class"] = type(error).__name__
                    return finish("LAUNCH_FAILED", 127)
                state.update(child_pid=child.pid, started_at_utc=datetime.now(timezone.utc).isoformat())
                if stopped and child.poll() is None:
                    try:
                        os.killpg(child.pid, stopped)
                    except ProcessLookupError:
                        pass
                while child.poll() is None:
                    heartbeat("RUNNING")
                    if stopped and time.monotonic() - requested_at > 10:
                        try:
                            os.killpg(child.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    time.sleep(tick)
                return finish("CANCELLED" if stopped else "SUCCEEDED" if child.returncode == 0 else "FAILED",
                              128 + stopped if stopped else child.returncode, child.returncode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    raise SystemExit(supervise(json.loads(args.spec.read_text())))
