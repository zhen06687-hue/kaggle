"""Guard only the task's explicitly selected AutoDL GPU host, never a generic Cloud host."""
from __future__ import annotations

import os
import re
import subprocess
import traceback
from pathlib import Path

MAX_GIT_FILE_BYTES = 25 * 1024 * 1024
SENSITIVE_ENV_NAMES = (
    "AUTODL_SSH_PASSWORD", "AUTODL_SSH_HOST", "AUTODL_SSH_KEY",
    "AUTODL_JUPYTER_URL", "KAGGLE_API_TOKEN", "KAGGLE_KEY", "GH_TOKEN", "GITHUB_TOKEN",
)


def sensitive_values():
    """Configured secrets and connection addresses, longest first; never log these."""
    from urllib.parse import urlsplit, parse_qs, unquote
    values = {os.environ[key] for key in SENSITIVE_ENV_NAMES if os.environ.get(key)}
    values.update(value for key, value in os.environ.items() if value and
                  key.endswith(("_TOKEN", "_PASSWORD", "_SECRET", "_PRIVATE_KEY")))
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        proxy = os.environ.get(key, "")
        if proxy:
            parsed_proxy = urlsplit(proxy)
            if parsed_proxy.password:
                values.update((proxy, parsed_proxy.password, unquote(parsed_proxy.password)))
    url = os.environ.get("AUTODL_JUPYTER_URL", "")
    if url:
        parsed = urlsplit(url)
        values.update(v for v in (parsed.hostname, parsed.netloc) if v)
        for key, entries in parse_qs(parsed.query).items():
            if key.lower() in {"token", "password", "key", "access_token"}:
                values.update(filter(None, entries))
    return tuple(sorted(values, key=len, reverse=True))


def redact_sensitive(value) -> str:
    """Redact runtime credentials plus common URL/header secret forms."""
    text = str(value)
    for secret in sensitive_values():
        text = text.replace(secret, "[REDACTED]")
    # SSH libraries can report resolved destination IPs instead of the
    # configured DNS name. Never archive those connection details either.
    text = re.sub(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "[REDACTED_IP]", text)
    text = re.sub(r"(?i)([?&](?:token|key|password|access_token)=)[^&\s]+", r"\1[REDACTED]", text)
    text = re.sub(r"(?i)(authorization\s*[:=]\s*)(?:bearer\s+|basic\s+)?[^\s,;]+", r"\1[REDACTED]", text)
    return text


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
        if path.suffix in forbidden:
            raise RuntimeError(f"Refusing data/weight or oversized Git payload: {name}")
        if path.name in {"kaggle.json", "access_token", ".env"} or path.suffix in {".key", ".pem"}:
            raise RuntimeError(f"Refusing credential file in Git: {name}")
        # Inspect the index, not the working tree: those may contain different bytes.
        size = int(subprocess.check_output(["git", "cat-file", "-s", f":{name}"], cwd=repo_root,
                                          timeout=15, env=git_environment()).strip())
        if size > MAX_GIT_FILE_BYTES:
            raise RuntimeError("Refusing oversized staged Git payload")
        payload = subprocess.check_output(["git", "show", f":{name}"], cwd=repo_root,
                                         timeout=15, env=git_environment())
        secrets = [v.encode() for v in sensitive_values()]
        if any(secret in payload for secret in secrets):
            raise RuntimeError("Refusing runtime credential or connection address in staged Git payload")
        if re.search(rb"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----", payload):
            raise RuntimeError("Refusing private key material in staged Git payload")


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
        # Tracebacks can include credentials in service exception strings.
        log_path.write_text(redact_sensitive(traceback.format_exc()))
        raise
    finally:
        try:
            if sync or active_gpu:
                sync_git(Path(repo_root), "Record CASMI26 Stage 1 execution artifacts")
        finally:
            if active_gpu:
                shutdown_task_gpu()
