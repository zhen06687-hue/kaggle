"""Bounded, secret-safe AutoDL control plane (SSH, CONNECT, then Jupyter).

This module never chooses a machine on its own: every endpoint comes from the
explicit AUTODL_* environment variables. It never shuts a host down implicitly.
Large files use streaming SFTP or bounded Jupyter terminal chunks.
"""
from __future__ import annotations

import base64
import contextlib
import io
import json
import logging
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import socket
import ssl
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
import uuid

from .runtime import redact_sensitive

REMOTE_ROOT = "/root/autodl-tmp/casmi26"
CACHE_ROOT = "/root/autodl-tmp/.cache"


class RemoteError(RuntimeError):
    """A sanitized operational failure, safe to archive in Git."""


@dataclass(frozen=True)
class RemoteResult:
    returncode: int
    stdout: str
    stderr: str = ""


@dataclass(frozen=True)
class RemoteConfig:
    host: str = ""
    port: int = 22
    user: str = "root"
    password: str = ""
    key: str = ""
    jupyter_url: str = ""
    timeout: float = 15.0
    jupyter_contents_root: str = "/root"

    @classmethod
    def from_environment(cls):
        try:
            port = int(os.environ.get("AUTODL_SSH_PORT", "22"))
            if not 0 < port < 65536:
                raise ValueError
        except ValueError:
            raise RemoteError("Invalid AUTODL_SSH_PORT") from None
        return cls(host=os.environ.get("AUTODL_SSH_HOST", ""), port=port,
                   user=os.environ.get("AUTODL_SSH_USER", "root"),
                   password=os.environ.get("AUTODL_SSH_PASSWORD", ""),
                   key=os.environ.get("AUTODL_SSH_KEY", ""),
                   jupyter_url=os.environ.get("AUTODL_JUPYTER_URL", ""))

    def __repr__(self):
        return "RemoteConfig(credentials=[REDACTED])"


def jupyter_endpoints(url):
    """Return API/WebSocket bases without duplicating /jupyter/ or lab paths."""
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise RemoteError("AUTODL_JUPYTER_URL must be a credential-free HTTPS endpoint")
    pieces = parsed.path.split("/")
    stop = next((i for i, part in enumerate(pieces) if part in {"lab", "tree", "notebooks"}), None)
    if stop is not None:
        base = "/".join(pieces[:stop]).rstrip("/") + "/"
    elif "/jupyter/" in parsed.path or parsed.path.rstrip("/").endswith("/jupyter"):
        base = parsed.path.split("/jupyter", 1)[0] + "/jupyter/"
    else:
        base = "/"
    origin = urlunsplit(("https", parsed.netloc, "", "", ""))
    tokens = dict(parse_qsl(parsed.query))
    return origin + base, origin.replace("https://", "wss://", 1) + base, tokens.get("token", "")


def _proxy_socket(host, port, timeout):
    """HTTP CONNECT using inherited proxy settings; do not log the proxy URL."""
    from urllib.request import getproxies, proxy_bypass
    if proxy_bypass(host):
        raise RemoteError("Proxy bypass configured for remote endpoint")
    proxy = getproxies().get("https") or getproxies().get("http")
    if not proxy:
        raise RemoteError("No HTTP CONNECT proxy configured")
    parsed = urlsplit(proxy)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise RemoteError("Unsupported proxy scheme")
    connection = socket.create_connection((parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)), timeout)
    try:
        if parsed.scheme == "https":
            connection = ssl.create_default_context().wrap_socket(connection, server_hostname=parsed.hostname)
        headers = [f"CONNECT {host}:{port} HTTP/1.1", f"Host: {host}:{port}"]
        if parsed.username:
            from urllib.parse import unquote
            auth = base64.b64encode(f"{unquote(parsed.username)}:{unquote(parsed.password or '')}".encode()).decode()
            headers.append(f"Proxy-Authorization: Basic {auth}")
        connection.sendall(("\r\n".join(headers) + "\r\n\r\n").encode())
        response = b""
        while not response.endswith(b"\r\n\r\n"):
            chunk = connection.recv(1)
            if not chunk or len(response) >= 65536:
                raise RemoteError("Incomplete proxy CONNECT response")
            response += chunk
        first = response.split(b"\r\n", 1)[0].split()
        if len(first) < 2 or first[1] != b"200":
            code = first[1].decode(errors="replace") if len(first) > 1 else "invalid"
            raise RemoteError(f"Proxy CONNECT rejected (status {code})")
        return connection
    except BaseException:
        connection.close()
        raise


class RemoteExecutor:
    """Use connect/run/upload/download/close; outputs are masked at the boundary."""
    def __init__(self, config=None):
        self.config = config or RemoteConfig.from_environment()
        self.transport = None
        self._ssh = None
        self._http = None
        self._api_base = None
        self._ws_base = None
        self._token = ""
        self._jupyter_origin = ""
        self.failures = []

    @classmethod
    def from_environment(cls):
        return cls(RemoteConfig.from_environment())

    def _safe(self, value):
        # Explicit configs in tests or integrations may not be in os.environ.
        text = redact_sensitive(value)
        values = {self.config.host, self.config.password, self.config.key,
                  self.config.jupyter_url, self._token}
        if self.config.jupyter_url:
            with contextlib.suppress(ValueError):
                values.add(urlsplit(self.config.jupyter_url).hostname)
                values.update(v for k, v in parse_qsl(urlsplit(self.config.jupyter_url).query)
                              if k.lower() in {"token", "password", "auth", "key"})
        for secret in sorted(values - {"", None}, key=len, reverse=True):
            text = text.replace(secret, "[REDACTED]")
        return text

    def connect(self):
        if self.transport:
            return self.transport
        if self.config.host:
            for via_proxy in (False, True):
                label = "ssh-connect" if via_proxy else "ssh-direct"
                try:
                    self._connect_ssh(via_proxy)
                    self.transport = label
                    return label
                except Exception as error:
                    # Paramiko may replace the configured hostname with its
                    # resolved IP in exceptions. Keep diagnostics categorical.
                    self.failures.append(f"{label}: {type(error).__name__}")
                    if self._ssh:
                        self._ssh.close()
                        self._ssh = None
        if self.config.jupyter_url:
            try:
                self._connect_jupyter()
                self.transport = "jupyter-https"
                return self.transport
            except Exception as error:
                self.failures.append(f"jupyter-https: {self._safe(error)}")
                if self._http:
                    self._http.close()
                    self._http = None
        detail = "; ".join(self.failures) or "No AUTODL SSH or Jupyter endpoint configured"
        raise RemoteError("Remote unavailable; refusing local training. " + self._safe(detail)) from None

    def _connect_ssh(self, via_proxy):
        import paramiko
        client = paramiko.SSHClient()
        # Transport threads otherwise emit raw connection errors through logging.
        logger = logging.getLogger("casmi26.autodl.ssh")
        logger.handlers = [logging.NullHandler()]
        logger.propagate = False
        client.set_log_channel("casmi26.autodl.ssh")
        client.load_system_host_keys()
        # Persist first-use keys for later connections; never silently accept a changed key.
        key_file = Path(os.environ.get("AUTODL_KNOWN_HOSTS", "/workspace/.autodl/known_hosts"))
        key_file.parent.mkdir(parents=True, exist_ok=True)
        if not key_file.exists():
            key_file.touch(mode=0o600)
        client.load_host_keys(str(key_file))
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        kwargs = dict(hostname=self.config.host, port=self.config.port, username=self.config.user,
                      password=self.config.password or None, timeout=self.config.timeout,
                      auth_timeout=self.config.timeout, banner_timeout=self.config.timeout,
                      allow_agent=False, look_for_keys=False)
        if self.config.key:
            if "PRIVATE KEY" in self.config.key:
                for key_cls in (paramiko.Ed25519Key, paramiko.RSAKey, paramiko.ECDSAKey):
                    try:
                        kwargs["pkey"] = key_cls.from_private_key(io.StringIO(self.config.key))
                        break
                    except (ValueError, paramiko.SSHException):
                        continue
                else:
                    raise RemoteError("Could not parse AUTODL_SSH_KEY")
            else:
                kwargs["key_filename"] = self.config.key
        tunnel = None
        try:
            if via_proxy:
                tunnel = _proxy_socket(self.config.host, self.config.port, self.config.timeout)
                kwargs["sock"] = tunnel
            client.connect(**kwargs)
            self._ssh = client
        except BaseException:
            client.close()
            if tunnel:
                tunnel.close()
            raise

    def _connect_jupyter(self):
        import requests
        self._api_base, self._ws_base, self._token = jupyter_endpoints(self.config.jupyter_url)
        self._jupyter_origin = urlunsplit(("https", urlsplit(self._api_base).netloc, "", "", ""))
        self._http = requests.Session()
        if self._token:
            self._http.headers["Authorization"] = "token " + self._token
        response = self._http.get(self._api_base + "api/status", timeout=self.config.timeout)
        response.raise_for_status()
        status = response.json()
        if not isinstance(status, dict) or not any(k in status for k in ("started", "last_activity", "kernels", "connections")):
            raise RemoteError("Endpoint did not return a Jupyter status document")

    def run(self, command, *, timeout=60.0, check=True, max_output_bytes=16 * 1024 * 1024):
        self.connect()
        try:
            if self.transport.startswith("ssh"):
                result = self._run_ssh(command, timeout, max_output_bytes)
            else:
                result = self._run_jupyter(command, timeout, max_output_bytes)
            safe = RemoteResult(result.returncode, self._safe(result.stdout), self._safe(result.stderr))
            if check and safe.returncode:
                raise RemoteError(f"Remote command failed ({safe.returncode}): {safe.stderr or safe.stdout}")
            return safe
        except RemoteError:
            raise
        except Exception as error:
            raise RemoteError(self._safe(error)) from None

    def _run_ssh(self, command, timeout, max_output_bytes):
        stdin, stdout, stderr = self._ssh.exec_command(command, timeout=min(timeout, 30))
        stdin.close()
        channel = stdout.channel
        deadline = time.monotonic() + timeout
        out, err = bytearray(), bytearray()
        try:
            while True:
                while channel.recv_ready():
                    out.extend(channel.recv(65536))
                    if len(out) + len(err) > max_output_bytes or time.monotonic() >= deadline:
                        raise RemoteError("Remote command output/time limit exceeded")
                while channel.recv_stderr_ready():
                    err.extend(channel.recv_stderr(65536))
                    if len(out) + len(err) > max_output_bytes or time.monotonic() >= deadline:
                        raise RemoteError("Remote command output/time limit exceeded")
                if len(out) + len(err) > max_output_bytes:
                    raise RemoteError("Remote command exceeded output limit")
                if channel.exit_status_ready() and not channel.recv_ready() and not channel.recv_stderr_ready():
                    break
                if time.monotonic() >= deadline:
                    raise RemoteError("Remote command timed out; inspect its process before retrying")
                time.sleep(0.025)
            return RemoteResult(channel.recv_exit_status(), out.decode(errors="replace"), err.decode(errors="replace"))
        finally:
            channel.close()

    def _request(self, method, suffix, **kwargs):
        try:
            xsrf = next((c.value for c in self._http.cookies if c.name == "_xsrf"), "")
            if xsrf:
                kwargs.setdefault("headers", {})["X-XSRFToken"] = xsrf
            response = self._http.request(method, self._api_base + suffix,
                                          timeout=self.config.timeout, **kwargs)
            response.raise_for_status()
            return response
        except Exception as error:
            raise RemoteError("Jupyter request failed: " + self._safe(error)) from None

    def _run_jupyter(self, command, timeout, max_output_bytes):
        import websocket
        terminal = self._request("POST", "api/terminals", json={}).json()["name"]
        ws = None
        try:
            url = self._ws_base + "terminals/websocket/" + terminal
            if self._token:
                url += "?" + urlencode({"token": self._token})
            cookies = "; ".join(f"{c.name}={c.value}" for c in self._http.cookies)
            ws = websocket.create_connection(url, timeout=self.config.timeout,
                origin=self._jupyter_origin, cookie=cookies or None,
                header=["Authorization: token " + self._token] if self._token else [],
                sslopt={"cert_reqs": ssl.CERT_REQUIRED})
            marker = "CASMI_" + uuid.uuid4().hex
            # Base64 hides command text from terminal echo and avoids shell injection.
            encoded = base64.b64encode(command.encode()).decode()
            wrapped = ("stty -echo; printf '\\n" + marker + "_BEGIN\\n'; "
                       "printf %s " + shlex.quote(encoded) + " | base64 -d | bash; "
                       "_casmi_rc=$?; printf '\\n" + marker + "_END:%s\\n' \"$_casmi_rc\"; exit\n")
            if len(wrapped.encode()) > 3500:
                raise RemoteError("Jupyter command exceeds terminal line limit; upload a script and run its path")
            ws.send(json.dumps(["stdin", wrapped]))
            deadline = time.monotonic() + timeout
            output = ""
            pattern = re.compile(r"(?:\r?\n)" + marker + r"_END:(\d+)\r?\n")
            while time.monotonic() < deadline:
                ws.settimeout(max(0.1, min(2.0, deadline - time.monotonic())))
                try:
                    packet = json.loads(ws.recv())
                except websocket.WebSocketTimeoutException:
                    continue
                if packet and packet[0] == "stdout":
                    output += packet[1]
                    if len(output.encode()) > max_output_bytes:
                        raise RemoteError("Remote command exceeded output limit")
                    # Match a complete start marker line, never its echoed command text.
                    start = re.search(r"(?:^|\r?\n)" + marker + r"_BEGIN\r?\n", output)
                    if start:
                        body = output[start.end():]
                        ending = pattern.search(body)
                        if ending:
                            return RemoteResult(int(ending.group(1)), body[:ending.start()].replace("\r\n", "\n"))
                elif packet and packet[0] == "disconnect":
                    break
            raise RemoteError("Jupyter command did not complete before timeout")
        finally:
            if ws:
                ws.close()
            with contextlib.suppress(Exception):
                self._request("DELETE", "api/terminals/" + terminal)

    def initialize_storage(self):
        command = "mkdir -p " + shlex.quote(REMOTE_ROOT) + " " + shlex.quote(CACHE_ROOT)
        return self.run(command)

    @staticmethod
    def job_environment():
        return {"PIP_CACHE_DIR": CACHE_ROOT + "/pip", "HF_HOME": CACHE_ROOT + "/huggingface",
                "TMPDIR": CACHE_ROOT + "/tmp", "HF_ENDPOINT": "https://hf-mirror.com",
                "PIP_INDEX_URL": "https://pypi.tuna.tsinghua.edu.cn/simple"}

    def _contents_path(self, remote):
        """Map an absolute path under the explicitly configured Jupyter root."""
        from urllib.parse import quote
        path, root = PurePosixPath(remote), PurePosixPath(self.config.jupyter_contents_root)
        if ".." in path.parts or not path.is_absolute():
            raise RemoteError("Jupyter transfer requires an absolute normalized path")
        try:
            relative = path.relative_to(root)
        except ValueError:
            raise RemoteError("Transfer path is outside Jupyter contents root") from None
        return "api/contents/" + quote(str(relative), safe="/")

    def upload(self, local, remote, *, chunk_bytes=256 * 1024):
        self.connect()
        local = Path(local)
        temporary = remote + ".upload-" + uuid.uuid4().hex
        transfer_dir = None
        try:
            if self.transport.startswith("ssh"):
                with self._ssh.open_sftp() as sftp:
                    sftp.put(str(local), temporary)
                    sftp.posix_rename(temporary, remote)
            else:
                # Contents API rejects hidden paths even when terminal access is valid.
                # Stage in a visible owner-only persistent-disk directory, then move.
                self._contents_path(remote)  # Validate the final destination first.
                persistent_parent = PurePosixPath(REMOTE_ROOT).parent
                transfer_dir = str(persistent_parent / ("casmi26-transfer-" + uuid.uuid4().hex))
                temporary = transfer_dir + "/payload"
                endpoint = self._contents_path(temporary)
                self.run("test -d " + shlex.quote(str(persistent_parent)) +
                         " && (umask 077; mkdir -- " + shlex.quote(transfer_dir) + ")")
                with local.open("rb") as handle:
                    number = 1
                    while chunk := handle.read(chunk_bytes):
                        self._request("PUT", endpoint, json={"type": "file", "format": "base64",
                            "content": base64.b64encode(chunk).decode(), "chunk": number})
                        number += 1
                    if number == 1:
                        self._request("PUT", endpoint, json={"type": "file", "format": "base64",
                            "content": "", "chunk": 1})
                    self._request("PUT", endpoint, json={"type": "file", "format": "base64",
                        "content": "", "chunk": -1})
                self.run("mkdir -p -- " + shlex.quote(str(PurePosixPath(remote).parent)) +
                         " && chmod 600 -- " + shlex.quote(temporary) + " && mv -- " +
                         shlex.quote(temporary) + " " + shlex.quote(remote))
        except Exception as error:
            raise RemoteError("Upload failed: " + self._safe(error)) from None
        finally:
            if transfer_dir:
                with contextlib.suppress(Exception):
                    self.run("rm -f -- " + shlex.quote(temporary) + "; rmdir -- " +
                             shlex.quote(transfer_dir), check=False)

    def download(self, remote, local, *, chunk_bytes=256 * 1024):
        self.connect()
        local = Path(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        temporary = local.with_name(local.name + ".download-" + uuid.uuid4().hex)
        try:
            if self.transport.startswith("ssh"):
                with self._ssh.open_sftp() as sftp:
                    sftp.get(remote, str(temporary))
            else:
                size = int(self.run("stat -c %s -- " + shlex.quote(remote)).stdout.strip())
                with temporary.open("wb") as handle:
                    for offset in range(0, size, chunk_bytes):
                        script = "import base64;f=open(" + repr(remote) + ",'rb');f.seek(" + str(offset) + ");print(base64.b64encode(f.read(" + str(chunk_bytes) + ")).decode())"
                        # Base64 data must not pass through redaction (it is binary payload,
                        # not a log). Decode from internal method; never return it to callers.
                        result = self._run_jupyter("python -c " + shlex.quote(script), 60, chunk_bytes * 2)
                        if result.returncode:
                            raise RemoteError("Remote chunk read failed")
                        handle.write(base64.b64decode(result.stdout.strip(), validate=True))
            temporary.replace(local)
        except Exception as error:
            temporary.unlink(missing_ok=True)
            raise RemoteError("Download failed: " + self._safe(error)) from None

    def start_job(self, command, *, log_path, pid_path):
        """Launch a detached job; caller polls PID/log and owns finally shutdown."""
        env = self.job_environment()
        prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
        setup = "mkdir -p " + " ".join(shlex.quote(v) for v in env.values() if v.startswith(CACHE_ROOT))
        setup += "; if [ -f /etc/network_turbo ]; then source /etc/network_turbo >/dev/null 2>&1; fi; "
        exit_path = pid_path + ".exit"
        script = setup + "export " + prefix + "; rm -f -- " + shlex.quote(exit_path)
        script += '; ( ' + command + ' ); _casmi_rc=$?; printf "%s\\n" "$_casmi_rc" > ' + shlex.quote(exit_path)
        script += '; exit "$_casmi_rc"'
        detached = "nohup bash -c " + shlex.quote(script) + " > " + shlex.quote(log_path) + " 2>&1 < /dev/null & echo $! > " + shlex.quote(pid_path)
        return self.run(detached)

    def poll_job(self, *, pid_path, log_path, tail_bytes=8192):
        """Return bounded JSON status; an exit file distinguishes success/failure."""
        if not 0 <= tail_bytes <= 1024 * 1024:
            raise RemoteError("Invalid log tail limit")
        script = ("import json,os;from pathlib import Path;p=Path(" + repr(pid_path) + ");"
                  "pid=int(p.read_text()) if p.exists() else None;"
                  "x=Path(" + repr(pid_path + ".exit") + ");"
                  "code=int(x.read_text()) if x.exists() else None;"
                  "alive=bool(pid and Path('/proc/'+str(pid)).exists() and code is None);"
                  "f=Path(" + repr(log_path) + ");"
                  "h=f.open('rb') if f.exists() else None;"
                  "h.seek(max(0,f.stat().st_size-" + str(tail_bytes) + ")) if h else None;"
                  "print(json.dumps(dict(pid=pid,alive=alive,exit_code=code,"
                  "log_tail=h.read().decode(errors='replace') if h else '')))")
        result = self.run("python -c " + shlex.quote(script))
        return json.loads(result.stdout)

    def _probe_availability(self, timeout=2.0):
        """Probe fresh configured channels; return states without endpoint strings."""
        states = {"ssh": "not_configured", "jupyter": "not_configured"}
        if self.config.host:
            states["ssh"] = "unavailable"
            for use_proxy in (False, True):
                connection = None
                try:
                    connection = (_proxy_socket(self.config.host, self.config.port, timeout)
                                  if use_proxy else socket.create_connection(
                                      (self.config.host, self.config.port), timeout))
                    connection.settimeout(timeout)
                    banner = connection.recv(1024)
                    if banner.startswith(b"SSH-"):
                        states["ssh"] = "reachable"
                        break
                    if banner:
                        states["ssh"] = "unknown"
                except Exception:
                    pass
                finally:
                    if connection:
                        connection.close()
        if self.config.jupyter_url:
            states["jupyter"] = "unavailable"
            try:
                import requests
                api, _, token = jupyter_endpoints(self.config.jupyter_url)
                headers = {"Authorization": "token " + token} if token else {}
                # Fresh session: cached terminal/SSH state cannot prove shutdown.
                with requests.Session() as session:
                    response = session.get(api + "api/status", headers=headers, timeout=timeout, allow_redirects=False)
                    if response.status_code == 200:
                        try:
                            document = response.json()
                            valid = isinstance(document, dict) and any(k in document for k in
                                ("started", "last_activity", "kernels", "connections"))
                            states["jupyter"] = "reachable" if valid else "unknown"
                        except ValueError:
                            states["jupyter"] = "unknown"
                    elif response.status_code not in (502, 503, 504):
                        # Authentication and permission errors do not prove a stopped host.
                        states["jupyter"] = "unknown"
            except Exception as error:
                # Certificate/configuration errors cannot establish host unavailability.
                if type(error).__name__ in {"SSLError", "InvalidURL", "InvalidSchema"}:
                    states["jupyter"] = "unknown"
        return states

    def shutdown_and_verify(self, *, authorized, timeout=90.0, interval=3.0, consecutive=3):
        """Explicitly stop the configured AutoDL host and verify connection loss.

        ``authorized=True`` records caller authorization; this method is never
        called by close(), context exit, or run(). Preflight requires both an
        AutoDL marker and the persistent data directory, including no-GPU mode.
        ``timeout`` bounds polling (preflight/dispatch have separate 15s bounds).
        Verification is evidence of connection unavailability, not billing state.
        """
        if authorized is not True:
            raise RemoteError("Explicit authorization is required for remote shutdown")
        if not 0 < timeout <= 300 or not 0 < interval <= 30 or consecutive < 1:
            raise RemoteError("Invalid shutdown verification bounds")
        if not (self.config.host or self.config.jupyter_url):
            raise RemoteError("No explicit remote endpoint configured for shutdown")
        preflight = (
            "import json,os,socket;from pathlib import Path;"
            "marker=('autodl' in socket.gethostname().lower() or "
            "bool(os.environ.get('AUTODL_CONTAINER_UUID') or os.environ.get('AUTODL_INSTANCE_ID')) "
            "or Path('/etc/autodl').exists());"
            "print(json.dumps(dict(autodl_marker=marker,"
            "persistent_directory=Path('/root/autodl-tmp').is_dir())))"
        )
        try:
            identity = json.loads(self.run("python -c " + shlex.quote(preflight), timeout=15).stdout)
        except Exception as error:
            raise RemoteError("Shutdown preflight failed: " + self._safe(error)) from None
        if not (identity.get("autodl_marker") is True and identity.get("persistent_directory") is True):
            raise RemoteError("Shutdown refused: remote host is not an identified AutoDL persistent instance")
        now = lambda: datetime.now(timezone.utc).isoformat()
        report = dict(shutdown_command_attempted=True, shutdown_acknowledged=False,
                      autodl_shutdown_verified=False, verification_started_at=now(),
                      verification_completed_at=None, probes=[],
                      limitation="Connection unavailability does not independently prove billing state")
        command_failed = False
        try:
            result = self.run("/usr/bin/shutdown -h now", timeout=15, check=False)
            report["shutdown_acknowledged"] = result.returncode == 0
            command_failed = result.returncode != 0
            if command_failed:
                report["shutdown_error"] = self._safe(result.stderr or result.stdout or
                                                         "Shutdown command returned a nonzero exit code")
        except Exception as error:
            # A successful shutdown can sever the terminal before it acknowledges.
            report["shutdown_dispatch_error"] = self._safe(error)
        finally:
            self.close()
        deadline, streak = time.monotonic() + timeout, 0
        while time.monotonic() < deadline:
            remaining = deadline - time.monotonic()
            states = self._probe_availability(timeout=max(0.05, min(2.0, remaining / 4)))
            report["probes"].append(dict(checked_at=now(), **states))
            configured = [state for state in states.values() if state != "not_configured"]
            if configured and all(state == "unavailable" for state in configured):
                streak += 1
            else:
                streak = 0
            if streak >= consecutive:
                report["autodl_shutdown_verified"] = not command_failed
                break
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(min(interval, remaining))
        report["verification_completed_at"] = now()
        if not report["autodl_shutdown_verified"]:
            report["verification_error"] = "Shutdown command failed or consecutive connection-loss checks were insufficient"
        return report

    def close(self):
        if self._ssh:
            self._ssh.close()
        if self._http:
            self._http.close()
        self._ssh = self._http = None
        self.transport = None

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *exc):
        self.close()
