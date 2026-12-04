#!/usr/bin/env python3
"""Control queued AutoDL phases; archive each result and shut down on exit.

The queue is a private local JSON file: {"phases":[{"id":"...","command":"..."}],
"finish":false}. Optional background:true phases may overlap one foreground;
depends_on lists prerequisite IDs. --resume adopts persisted active jobs.
The controller accepts additional phases while running.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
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
from src.utils.autodl_remote import RemoteExecutor, REMOTE_ROOT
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


def control(executor, queue, output, *, poll_seconds=10., idle_seconds=3600., resume=False):
    """Run queued jobs, overlapping backgrounds with at most one foreground.

    A resumed controller adopts every persisted active PID, including an
    ambiguous pre-dispatch checkpoint; it never restarts that job implicitly.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "session.json"
    now = lambda: datetime.now(timezone.utc).isoformat()
    if resume:
        if not state_path.is_file():
            raise ValueError("--resume requires an existing session.json in the output directory")
        record = json.loads(state_path.read_text())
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
    connected = False
    idle_since = time.monotonic()
    try:
        record["transport"] = executor.connect()
        connected = True
        executor.run("mkdir -p " + REMOTE_ROOT + "/runtime/session")
        _checkpoint(output, record)
        for name in record["active_phases"]:
            print(json.dumps({"phase": name, "event": "resume"}), flush=True)
        while True:
            plan = json.loads(Path(queue).read_text())
            phases = _validate_plan(plan, record)
            # Poll every active job before scheduling more work. Failures leave
            # all other active jobs in state for finally archival and shutdown.
            for name, job in list(record["active_phases"].items()):
                state = executor.poll_job(pid_path=job["pid_path"], log_path=job["log_path"], tail_bytes=4096)
                job["last_polled_at_utc"] = now()
                job["pid"] = state.get("pid")
                if state["exit_code"] is None:
                    if not state["alive"]:
                        raise RuntimeError("Phase disappeared or dispatch is ambiguous; refusing to restart: " + name)
                    continue
                archive(executor, job["log_path"], output / (name + ".log"))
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
        record["error"] = redact_sensitive(type(error).__name__ + ": " + str(error))
        print(json.dumps({"controller_error": record["error"]}), flush=True)
    finally:
        if connected:
            # Every running job is archived before any shutdown attempt, even
            # when an earlier log is missing or one download fails.
            for name, job in record["active_phases"].items():
                try:
                    archive(executor, job["log_path"], output / (name + ".log"))
                    job["log_archived_at_utc"] = now()
                except Exception as error:
                    record.setdefault("archive_errors", {})[name] = redact_sensitive(str(error))
                job["state"] = "interrupted"
            try:
                _checkpoint(output, record)
            except Exception as error:
                record["checkpoint_error"] = redact_sensitive(str(error))
            try:
                result = executor.shutdown_and_verify(authorized=True)
                record["shutdown"] = result
                record["autodl_shutdown_verified"] = result["autodl_shutdown_verified"]
            except Exception as error:
                record["shutdown_error"] = redact_sensitive(str(error))
        try:
            executor.close()
        finally:
            record["finished_at_utc"] = now()
            _checkpoint(output, record)
            print(json.dumps({"session_finished": True, "shutdown_verified": record["autodl_shutdown_verified"]}), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--jupyter-only", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Adopt persisted active jobs from output/session.json")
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
    # Prior connection probes may establish that only Jupyter works. Preserve
    # every configured endpoint for shutdown verification, even in this mode.
    if args.jupyter_only:
        original = executor.config
        executor.config = replace(original, host="")
        executor.connect()
        executor.config = original
    result = control(executor, args.queue, args.output, resume=args.resume)
    return 0 if "error" not in result and result["autodl_shutdown_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
