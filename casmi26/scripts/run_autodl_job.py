#!/usr/bin/env python3
"""Run one authorized remote script, archive sanitized logs, and always shut down.

This is a control-plane entry point. It never trains or shuts down locally.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import signal
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.autodl_remote import RemoteExecutor, REMOTE_ROOT
from src.utils.runtime import redact_sensitive


def execute_guarded(executor, command_file, output, *, poll_seconds=10., deadline_seconds=86400.):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    record = {"started_at_utc": datetime.now(timezone.utc).isoformat(),
              "job_exit_code": None, "autodl_shutdown_verified": False}
    connected = False
    pid_path = REMOTE_ROOT + "/runtime/controlled-job.pid"
    log_path = REMOTE_ROOT + "/runtime/controlled-job.log"
    try:
        record["transport"] = executor.connect()
        connected = True
        executor.run("mkdir -p " + shlex.quote(REMOTE_ROOT + "/runtime"))
        executor.upload(command_file, REMOTE_ROOT + "/runtime/controlled-job.sh")
        executor.start_job("bash " + shlex.quote(REMOTE_ROOT + "/runtime/controlled-job.sh"),
                           log_path=log_path, pid_path=pid_path)
        deadline = time.monotonic() + deadline_seconds
        while time.monotonic() < deadline:
            state = executor.poll_job(pid_path=pid_path, log_path=log_path)
            if state["exit_code"] is not None:
                record["job_exit_code"] = state["exit_code"]
                break
            if not state["alive"]:
                raise RuntimeError("Remote process disappeared without an exit status")
            time.sleep(poll_seconds)
        else:
            raise TimeoutError("Remote job exceeded its configured time budget")
    except BaseException as error:
        record["error"] = redact_sensitive(type(error).__name__ + ": " + str(error))
    finally:
        if connected:
            try:
                with tempfile.TemporaryDirectory(prefix="casmi26-private-log-") as directory:
                    temporary = Path(directory) / "remote.log"
                    executor.download(log_path, temporary)
                    (output / "remote.log").write_text(redact_sensitive(temporary.read_text(errors="replace")))
            except Exception as error:
                record["archive_error"] = redact_sensitive(str(error))
            try:
                shutdown = executor.shutdown_and_verify(authorized=True)
                record["shutdown"] = shutdown
                record["autodl_shutdown_verified"] = shutdown["autodl_shutdown_verified"]
            except Exception as error:
                record["shutdown_error"] = redact_sensitive(str(error))
        executor.close()
        record["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        (output / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--command-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deadline-hours", type=float, default=24.)
    args = parser.parse_args()
    if not args.command_file.is_file() or args.deadline_hours <= 0:
        parser.error("Provide an existing command file and a positive deadline")
    def interrupted(signum, frame):
        raise KeyboardInterrupt("Control-plane termination signal " + str(signum))
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    result = execute_guarded(RemoteExecutor.from_environment(), args.command_file, args.output,
                             deadline_seconds=args.deadline_hours * 3600)
    print(json.dumps(result))
    return 0 if result["job_exit_code"] == 0 and result["autodl_shutdown_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
