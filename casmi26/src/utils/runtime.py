"""Guard only the task's explicitly selected AutoDL GPU host, never a generic Cloud host."""
from __future__ import annotations

import os
import subprocess
import traceback
from pathlib import Path

MAX_GIT_FILE_BYTES = 25 * 1024 * 1024


def git_environment():
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def assert_git_payload_safe(repo_root: Path):
    staged = subprocess.check_output(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"], cwd=repo_root,
        timeout=15, env=git_environment(),
    ).decode().split("\0")
    forbidden = {".parquet", ".mgf", ".ckpt", ".pt", ".safetensors", ".bin", ".feather", ".duckdb"}
    for name in filter(None, staged):
        path = repo_root / name
        if path.is_file() and (path.stat().st_size > MAX_GIT_FILE_BYTES or path.suffix in forbidden):
            raise RuntimeError(f"Refusing data/weight or oversized Git payload: {name}")
        if path.name in {"kaggle.json", "access_token", ".env"} or path.suffix in {".key", ".pem"}:
            raise RuntimeError(f"Refusing credential file in Git: {name}")


def sync_git(repo_root: Path, message: str, *, dry_run=False):
    repo_root = Path(repo_root)
    if dry_run:
        subprocess.run(["git", "push", "--dry-run", "origin", "HEAD"], cwd=repo_root, check=True,
                       timeout=60, env=git_environment())
        return
    subprocess.run(["git", "add", "--", ".gitignore", "casmi26"], cwd=repo_root, check=True,
                   timeout=30, env=git_environment())
    assert_git_payload_safe(repo_root)
    changed = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=repo_root,
                             timeout=15, env=git_environment()).returncode
    if changed == 1:
        subprocess.run(["git", "commit", "-m", message], cwd=repo_root, check=True,
                       timeout=30, env=git_environment())
    elif changed:
        raise RuntimeError("Could not inspect staged changes")
    subprocess.run(["git", "push", "origin", "HEAD"], cwd=repo_root, check=True,
                   timeout=60, env=git_environment())


def is_autodl_gpu_host() -> bool:
    host = os.environ.get("HOSTNAME", "").lower()
    marker = bool(os.environ.get("AUTODL_CONTAINER_UUID") or os.environ.get("AUTODL_INSTANCE_ID")
                  or "autodl" in host or Path("/etc/autodl").exists())
    if not marker or not os.path.isdir("/root/autodl-tmp"):
        return False
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=10)
        return result.returncode == 0 and bool(result.stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        return False


def shutdown_task_gpu():
    if not is_autodl_gpu_host():
        raise RuntimeError("Shutdown refused: this is not an identified AutoDL GPU host")
    try:
        first = subprocess.run(["/usr/bin/shutdown", "-h", "now"], check=False, timeout=15)
        failed = first.returncode != 0
    except OSError:
        failed = True
    if failed:
        subprocess.run(["sudo", "shutdown", "-h", "now"], check=True, timeout=15)


def kaggle_environment(fallback_dir: Path):
    """Preserve existing OAuth/legacy credentials; only bypass an unwritable empty home."""
    env = dict(os.environ)
    if env.get("KAGGLE_CONFIG_DIR"):
        return env
    default_dirs = [Path.home() / ".kaggle", Path.home() / ".config" / "kaggle"]
    existing = any(os.path.isdir(path) for path in default_dirs)
    if not existing and not os.access(Path.home(), os.W_OK):
        Path(fallback_dir).mkdir(parents=True, exist_ok=True)
        env["KAGGLE_CONFIG_DIR"] = str(fallback_dir)
    return env


def run_guarded(operation, *, repo_root, error_log, sync=False, autodl_shutdown=False):
    """Always attempt archival before stopping an identified paid host, even on failure."""
    active_gpu = is_autodl_gpu_host()
    if autodl_shutdown and not active_gpu:
        raise RuntimeError("--autodl-shutdown requires an identified AutoDL GPU host")
    try:
        return operation()
    except BaseException:
        log_path = Path(error_log)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        # Stack frames only: exception strings from services may contain secrets or signed URLs.
        error = traceback.format_exc()
        for key in ("KAGGLE_API_TOKEN", "KAGGLE_KEY", "GH_TOKEN", "GITHUB_TOKEN"):
            value = os.environ.get(key)
            if value:
                error = error.replace(value, "[REDACTED]")
        log_path.write_text(error)
        raise
    finally:
        try:
            if sync or active_gpu:
                sync_git(Path(repo_root), "Record CASMI26 Stage 1 execution artifacts")
        finally:
            if active_gpu:
                shutdown_task_gpu()
