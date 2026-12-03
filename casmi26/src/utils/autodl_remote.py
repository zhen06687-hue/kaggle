"""Bounded AutoDL control plane: SSH, CONNECT, then verified-TLS Jupyter.

Credentials are read from the process environment, never serialized. Commands
must be short control operations; start long jobs with a remote log/PID file and
poll them. There is deliberately no implicit shutdown or local-training fallback.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import posixpath
import re
import shlex
import socket
import ssl
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlsplit

from .runtime import redact_sensitive


class RemoteError(RuntimeError):
    def __init__(self, message):
        super().__init__(redact_sensitive(message))


def _transport_error(exc):
    # Third-party network errors can contain proxy passwords, signed URLs or
    # server response bodies. Only our own controlled messages are loggable.
    return str(exc) if isinstance(exc, RemoteError) else type(exc).__name__


@dataclass(repr=False)
class RemoteConfig:
    host: str = ""
    port: int = 22
    user: str = "root"
    password: str = ""
    key: str = ""
    jupyter_url: str = ""
    timeout: float = 15
    host_key_sha256: str = ""
    jupyter_root: str = ""

    def __repr__(self):
        return "RemoteConfig([REDACTED])"

    @classmethod
    def from_env(cls):
        try:
            return cls(host=os.getenv("AUTODL_SSH_HOST", ""),
                       port=int(os.getenv("AUTODL_SSH_PORT", "22")),
                       user=os.getenv("AUTODL_SSH_USER", "root"),
                       password=os.getenv("AUTODL_SSH_PASSWORD", ""),
                       key=os.getenv("AUTODL_SSH_KEY", ""),
                       jupyter_url=os.getenv("AUTODL_JUPYTER_URL", ""),
                       jupyter_root=os.getenv("AUTODL_JUPYTER_ROOT", ""),
                       host_key_sha256=os.getenv("AUTODL_SSH_HOST_KEY_SHA256", ""))
        except ValueError:
            raise RemoteError("AUTODL_SSH_PORT must be an integer") from None


@dataclass
class CommandResult:
    returncode: int
    stdout: str
    stderr: str = ""

    def check(self):
        if self.returncode:
            raise RemoteError(f"Remote command exited {self.returncode}: {self.stderr[-2000:]}")
        return self


@dataclass(frozen=True)
class BackgroundJob:
    pid: int
    status_path: str
    log_path: str


def jupyter_endpoint(url):
    """Return origin, base_url and token; preserve /jupyter/ proxy prefixes."""
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
        raise RemoteError("AUTODL_JUPYTER_URL must be an HTTPS URL without userinfo")
    path = parts.path
    match = re.search(r"/(?:lab|tree)(?:/|$)", path)
    base = path[:match.start() + 1] if match else path.rstrip("/") + "/"
    if base == "//":
        base = "/"
    token = parse_qs(parts.query).get("token", [""])[0]
    return f"https://{parts.netloc}", base, token


def _connect_tunnel(host, port, proxy_url, timeout):
    """HTTP CONNECT without exposing proxy credentials or destination in errors."""
    proxy = urlsplit(proxy_url)
    if proxy.scheme not in {"http", "https"} or not proxy.hostname:
        raise RemoteError("Unsupported CONNECT proxy URL")
    sock = socket.create_connection((proxy.hostname, proxy.port or (443 if proxy.scheme == "https" else 80)), timeout)
    try:
        if proxy.scheme == "https":
            sock = ssl.create_default_context().wrap_socket(sock, server_hostname=proxy.hostname)
        target = f"{host}:{port}"
        headers = [f"CONNECT {target} HTTP/1.1", f"Host: {target}"]
        if proxy.username is not None:
            auth = base64.b64encode(f"{unquote(proxy.username)}:{unquote(proxy.password or '')}".encode()).decode()
            headers.append("Proxy-Authorization: Basic " + auth)
        sock.sendall(("\r\n".join(headers) + "\r\n\r\n").encode())
        response = bytearray()
        # One byte at a time avoids consuming bytes from the SSH banner.
        while not response.endswith(b"\r\n\r\n"):
            chunk = sock.recv(1)
            if not chunk or len(response) > 65536:
                raise RemoteError("CONNECT proxy returned an invalid response")
            response.extend(chunk)
        first = bytes(response).split(b"\r\n", 1)[0]
        status = first.split()[1] if len(first.split()) >= 2 else b"invalid"
        if status != b"200":
            raise RemoteError("CONNECT proxy refused tunnel (HTTP " + status.decode(errors="replace") + ")")
        return sock
    except BaseException:
        sock.close()
        raise


class AutoDLRemote:
    """Connected remote, with safe stdout/stderr and explicit backend metadata."""
    def __init__(self, config):
        self.config = config
        self.backend = ""
        self.attempts = []
        self.ssh = None
        self.http = None
        self.ws = None
        self.terminal = None

    @classmethod
    def connect(cls, config=None):
        obj = cls(config or RemoteConfig.from_env())
        config = obj.config
        if config.host and (config.password or config.key):
            for mode in ("ssh", "ssh-connect"):
                if mode == "ssh-connect" and not (os.getenv("HTTPS_PROXY") or os.getenv("HTTP_PROXY")):
                    continue
                try:
                    obj._open_ssh(mode)
                    obj.backend = mode
                    return obj
                except Exception as exc:
                    obj.attempts.append({"backend": mode, "error": _transport_error(exc)})
                    obj.close()
        if config.jupyter_url:
            try:
                obj._open_jupyter()
                obj.backend = "jupyter"
                return obj
            except Exception as exc:
                obj.attempts.append({"backend": "jupyter", "error": _transport_error(exc)})
                obj.close()
        raise RemoteError("No AutoDL channel connected: " + json.dumps(obj.attempts or ["credentials absent"]))

    def _open_ssh(self, mode):
        import paramiko
        # Paramiko transport threads log raw host exceptions independently of our
        # sanitization. Keep those details out of control-plane logs.
        logging.getLogger("paramiko").setLevel(logging.CRITICAL)
        config = self.config
        client = paramiko.SSHClient()
        self.ssh = client
        if not config.host_key_sha256:
            client.load_system_host_keys()
        if config.host_key_sha256:
            expected = config.host_key_sha256

            class PinnedKey(paramiko.MissingHostKeyPolicy):
                def missing_host_key(self, client, hostname, key):
                    actual = "SHA256:" + base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip("=")
                    if actual != expected:
                        raise RemoteError("SSH host-key fingerprint mismatch")
            client.set_missing_host_key_policy(PinnedKey())
        # With no trusted key, reject unknown SSH hosts and use verified HTTPS.
        kwargs = dict(hostname=config.host, port=config.port, username=config.user,
                      password=config.password or None, timeout=config.timeout,
                      auth_timeout=config.timeout, banner_timeout=config.timeout,
                      look_for_keys=False, allow_agent=False)
        if config.key:
            if "BEGIN " in config.key:
                key_error = None
                for key_cls in (paramiko.Ed25519Key, paramiko.RSAKey, paramiko.ECDSAKey):
                    try:
                        kwargs["pkey"] = key_cls.from_private_key(io.StringIO(config.key))
                        break
                    except Exception as exc:
                        key_error = exc
                else:
                    raise RemoteError("Could not parse AUTODL_SSH_KEY") from None
            else:
                kwargs["key_filename"] = config.key
        if mode == "ssh-connect":
            kwargs["sock"] = _connect_tunnel(config.host, config.port,
                                             os.getenv("HTTPS_PROXY") or os.getenv("HTTP_PROXY"), config.timeout)
        client.connect(**kwargs)
        if config.host_key_sha256:
            key = client.get_transport().get_remote_server_key()
            actual = "SHA256:" + base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip("=")
            if actual != config.host_key_sha256:
                client.close()
                raise RemoteError("SSH host-key fingerprint mismatch")

    def _api(self, method, path, **kwargs):
        if method not in {"GET", "HEAD"} and self.http.cookies.get("_xsrf"):
            self.http.headers["X-XSRFToken"] = self.http.cookies.get("_xsrf")
        response = self.http.request(method, self.origin + self.base + "api/" + path,
                                     timeout=self.config.timeout, **kwargs)
        if response.status_code >= 400:
            raise RemoteError(f"Jupyter API {method} failed (HTTP {response.status_code})")
        return response

    def _open_jupyter(self):
        import requests
        self.origin, self.base, token = jupyter_endpoint(self.config.jupyter_url)
        self.http = requests.Session()
        if token:
            self.http.headers["Authorization"] = "token " + token
        # AutoDL's authenticated subdomain may set its session cookie on /lab.
        landing = self.http.get(self.config.jupyter_url, timeout=self.config.timeout)
        if landing.status_code >= 400:
            raise RemoteError(f"Jupyter landing page failed (HTTP {landing.status_code})")
        response = self._api("GET", "status")
        try:
            status = response.json()
        except ValueError:
            raise RemoteError("Jupyter status did not return JSON; authentication unavailable") from None
        if not isinstance(status, dict) or "kernels" not in status:
            raise RemoteError("Jupyter status response is not a server status")

    def _open_terminal(self):
        import websocket
        self.terminal = str(self._api("POST", "terminals").json()["name"])
        url = "wss:" + self.origin[6:] + self.base + "terminals/websocket/" + quote(self.terminal, safe="")
        cookie = "; ".join(f"{k}={v}" for k, v in self.http.cookies.items())
        headers = [f"{key}: {value}" for key, value in self.http.headers.items() if key.lower() == "authorization"]
        self.ws = websocket.create_connection(url, timeout=self.config.timeout, cookie=cookie or None,
                                              header=headers, origin=self.origin)

    def _api_file_path(self, remote):
        """Map absolute filesystem paths to the authenticated server's root_dir."""
        root = self.config.jupyter_root
        if not root:
            # Inspect server runtime metadata locally on the selected machine.
            # Only root_dir is emitted; API tokens stay inside that process.
            script = ("import pathlib,json\n"
                      "roots=[]\n"
                      "p=pathlib.Path.home()/'.local/share/jupyter/runtime'\n"
                      "for f in list(p.glob('jpserver-*.json'))+list(p.glob('nbserver-*.json')):\n"
                      " try:\n  d=json.loads(f.read_text())\n"
                      f"  if d.get('base_url','/')=={self.base!r}: roots.append(d.get('root_dir',d.get('notebook_dir','')))\n"
                      " except (ValueError,OSError): pass\n"
                      "roots=list(set(x for x in roots if x))\n"
                      "print(roots[0] if len(roots)==1 else '')")
            root = self.run("python3 -c " + shlex.quote(script), check=True).stdout.strip()
            if not root.startswith("/"):
                raise RemoteError("Cannot establish Jupyter root_dir; configure AUTODL_JUPYTER_ROOT")
            self.config.jupyter_root = root
        root = posixpath.normpath(root)
        absolute = posixpath.normpath(str(remote))
        if not absolute.startswith("/"):
            raise RemoteError("Remote transfer paths must be absolute")
        if posixpath.commonpath([root, absolute]) != root:
            raise RemoteError("Remote transfer path is outside Jupyter root_dir")
        return quote(posixpath.relpath(absolute, root), safe="/")

    def remote_sha256(self, remote):
        code = (f"import hashlib; f=open({str(remote)!r},'rb'); h=hashlib.sha256(); "
                "[h.update(b) for b in iter(lambda:f.read(1048576),b'')]; print(h.hexdigest())")
        value = self.run("python3 -c " + shlex.quote(code), timeout=300, check=True).stdout.strip()
        if not re.fullmatch(r"[a-f0-9]{64}", value):
            raise RemoteError("Remote checksum command returned an invalid SHA-256")
        return value

    @staticmethod
    def _local_sha256(path):
        digest = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def run(self, command, timeout=60, *, check=False, max_output_bytes=16 * 1024 * 1024):
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        try:
            if self.backend.startswith("ssh"):
                result = self._run_ssh(command, timeout, max_output_bytes)
            elif self.backend == "jupyter":
                result = self._run_jupyter(command, timeout, max_output_bytes)
            else:
                raise RemoteError("Remote is not connected")
        except RemoteError:
            raise
        except Exception as exc:
            raise RemoteError(f"Remote command transport failed: {_transport_error(exc)}") from None
        result.stdout = redact_sensitive(result.stdout)
        result.stderr = redact_sensitive(result.stderr)
        return result.check() if check else result

    def _run_ssh(self, command, timeout, limit):
        channel = self.ssh.get_transport().open_session(timeout=min(timeout, self.config.timeout))
        channel.exec_command(command)
        output, error = bytearray(), bytearray()
        deadline = time.monotonic() + timeout
        try:
            while True:
                if time.monotonic() > deadline:
                    raise RemoteError("Remote command exceeded timeout")
                while channel.recv_ready():
                    output.extend(channel.recv(65536))
                    if len(output) + len(error) > limit:
                        raise RemoteError("Remote output exceeded configured limit")
                while channel.recv_stderr_ready():
                    error.extend(channel.recv_stderr(65536))
                    if len(output) + len(error) > limit:
                        raise RemoteError("Remote output exceeded configured limit")
                if channel.exit_status_ready() and not channel.recv_ready() and not channel.recv_stderr_ready():
                    return CommandResult(channel.recv_exit_status(), output.decode(errors="replace"), error.decode(errors="replace"))
                time.sleep(.02)
        finally:
            channel.close()

    def start_background(self, command, *, workdir, log_path, status_path):
        """Start a durable job; persist its exit code even after transport closes."""
        if any(not str(path).startswith("/") for path in (workdir, log_path, status_path)):
            raise RemoteError("Background job paths must be absolute")
        runner = ("import json,os,pathlib,subprocess,time\n"
                  f"s=pathlib.Path({str(status_path)!r})\n"
                  "identity=pathlib.Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]\n"
                  "def save(state,code=None):\n"
                  " t=s.with_name(s.name+'.tmp'); t.write_text(json.dumps({'state':state,'pid':os.getpid(),'process_starttime':identity,'returncode':code,'updated_at':time.time()})); t.replace(s)\n"
                  "save('running')\n"
                  "try:\n"
                  f" p=subprocess.run({command!r},shell=True,cwd={str(workdir)!r})\n"
                  " code=p.returncode\n"
                  "except BaseException:\n code=127\n"
                  "save('complete',code)\n")
        encoded = base64.b64encode(runner.encode()).decode()
        # Keep the launcher small enough for the terminal control channel.
        script = ("import base64,pathlib,subprocess,sys,time\n"
                  f"w=pathlib.Path({str(workdir)!r}); w.mkdir(parents=True,exist_ok=True)\n"
                  f"l=pathlib.Path({str(log_path)!r}); l.parent.mkdir(parents=True,exist_ok=True)\n"
                  f"s=pathlib.Path({str(status_path)!r}); s.parent.mkdir(parents=True,exist_ok=True)\n"
                  "if s.exists(): raise RuntimeError('Background status path already exists; select a unique path')\n"
                  f"p=subprocess.Popen([sys.executable,'-c',base64.b64decode({encoded!r}).decode()],cwd=str(w),stdin=subprocess.DEVNULL,stdout=open(l,'ab'),stderr=subprocess.STDOUT,start_new_session=True)\n"
                  "print(p.pid)\n")
        pid = self.run("python3 -c " + shlex.quote(script), check=True).stdout.strip()
        if not pid.isdigit():
            raise RemoteError("Background launcher returned an invalid process ID")
        return BackgroundJob(int(pid), str(status_path), str(log_path))

    def poll_background(self, job):
        script = ("import json,pathlib,os\n"
                  f"p=pathlib.Path({job.status_path!r})\n"
                  "d=json.loads(p.read_text()) if p.exists() else {'state':'starting','returncode':None}\n"
                  "if d.get('state')=='running':\n"
                  " try:\n"
                  "  os.kill(d['pid'],0)\n"
                  "  fields=pathlib.Path('/proc/'+str(d['pid'])+'/stat').read_text().rsplit(')',1)[1].split()\n"
                  "  if fields[0]=='Z' or fields[19]!=d.get('process_starttime',fields[19]): d['state']='lost'\n"
                  " except (ProcessLookupError,FileNotFoundError):\n  d['state']='lost'\n"
                  "print(json.dumps(d))")
        state = json.loads(self.run("python3 -c " + shlex.quote(script), check=True).stdout)
        if state.get("state") not in {"starting", "running", "complete", "lost"}:
            raise RemoteError("Background status file has an invalid state")
        if state.get("pid") not in {None, job.pid}:
            raise RemoteError("Background status file belongs to a different job")
        return state

    def _run_jupyter(self, command, timeout, limit):
        if self.ws is None:
            self._open_terminal()
        marker = "CASMI_RESULT_" + uuid.uuid4().hex + "_"
        encoded = base64.b64encode(command.encode()).decode()
        script = ("import base64,json,subprocess,os,signal\n"
                  f"c=base64.b64decode({encoded!r}).decode()\n"
                  "p=subprocess.Popen(c,shell=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)\n"
                  f"try:\n o,e=p.communicate(timeout={float(timeout)!r})\n"
                  "except subprocess.TimeoutExpired:\n os.killpg(p.pid,signal.SIGKILL)\n o,e=p.communicate()\n e+=b'\\nRemote command timed out'\n"
                  "d={'returncode':p.returncode,'stdout':o.decode(errors='replace'),'stderr':e.decode(errors='replace')}\n"
                  f"print('\\n'+{marker!r}+base64.b64encode(json.dumps(d).encode()).decode()+{marker!r},flush=True)")
        wrapper = "python3 -c " + shlex.quote(script)
        if len(wrapper.encode()) > 3800:
            raise RemoteError("Control command too long for terminal; upload a script first")
        self.ws.send(json.dumps(["stdin", wrapper + "\n"]))
        received = ""
        deadline = time.monotonic() + timeout + 10
        pattern = re.compile(re.escape(marker) + r"([A-Za-z0-9+/=]+)" + re.escape(marker))
        while time.monotonic() < deadline:
            self.ws.settimeout(max(.1, min(5, deadline - time.monotonic())))
            try:
                packet = json.loads(self.ws.recv())
            except socket.timeout:
                continue
            except Exception as exc:
                if type(exc).__name__ == "WebSocketTimeoutException":
                    continue
                raise
            if isinstance(packet, list) and len(packet) >= 2 and packet[0] == "stdout":
                received += packet[1]
                match = pattern.search(received)
                if match:
                    data = json.loads(base64.b64decode(match.group(1)))
                    if len(data["stdout"].encode()) + len(data["stderr"].encode()) > limit:
                        raise RemoteError("Remote output exceeded configured limit")
                    return CommandResult(**data)
                if len(received) > limit * 2 + 65536:
                    raise RemoteError("Remote terminal exceeded configured limit")
        # Discard a possibly busy terminal; do not reuse it for subsequent calls.
        self._close_terminal()
        raise RemoteError("Remote command exceeded timeout or terminal returned no result")

    def upload(self, local, remote, *, chunk_bytes=1024 * 1024, expected_sha256=None):
        """Atomic upload; Jupyter writes individual chunks, then concatenates."""
        if chunk_bytes <= 0:
            raise ValueError("chunk_bytes must be positive")
        chunks = []
        try:
            local = Path(local)
            digest = self._local_sha256(local)
            if expected_sha256 is not None and digest != expected_sha256:
                raise RemoteError("Local upload SHA-256 does not match manifest")
            temporary = str(remote) + ".upload-" + uuid.uuid4().hex
            if self.backend.startswith("ssh"):
                with self.ssh.open_sftp() as sftp:
                    sftp.put(str(local), temporary)
                    if self.remote_sha256(temporary) != digest:
                        sftp.remove(temporary)
                        raise RemoteError("Remote upload SHA-256 mismatch")
                    sftp.posix_rename(temporary, str(remote))
                return
            # Validate even an empty file before any command writes a path.
            self._api_file_path(temporary)
            with local.open("rb") as stream:
                while data := stream.read(chunk_bytes):
                    path = temporary + f".{len(chunks):06d}"
                    api_path = "contents/" + self._api_file_path(path)
                    self._api("PUT", api_path, json={"type": "file", "format": "base64", "content": base64.b64encode(data).decode()})
                    chunks.append(path)
            code = ("import pathlib; p=" + repr(chunks) + "; "
                    "o=open(" + repr(temporary) + ",'wb'); "
                    "[o.write(pathlib.Path(x).read_bytes()) for x in p]; o.close()")
            # The chunk list can grow; use a glob for many-chunk files.
            if len(code) > 1800:
                code = (f"import pathlib; p=sorted(pathlib.Path({str(Path(temporary).parent)!r}).glob({Path(temporary).name + '.*'!r})); "
                        f"o=open({temporary!r},'wb'); [o.write(x.read_bytes()) for x in p]; o.close()")
            self.run("python3 -c " + shlex.quote(code), check=True)
            if self.remote_sha256(temporary) != digest:
                raise RemoteError("Remote upload SHA-256 mismatch")
            self.run("mv -- " + shlex.quote(temporary) + " " + shlex.quote(str(remote)), check=True)
        except Exception as exc:
            raise RemoteError(f"Remote upload failed: {_transport_error(exc)}") from None
        finally:
            for path in chunks:
                try:
                    self._api("DELETE", "contents/" + self._api_file_path(path))
                except Exception:
                    pass

    def download(self, remote, local, *, chunk_bytes=1024 * 1024, expected_sha256=None):
        if chunk_bytes <= 0:
            raise ValueError("chunk_bytes must be positive")
        temporary = None
        try:
            local = Path(local)
            local.parent.mkdir(parents=True, exist_ok=True)
            temporary = local.with_name(local.name + ".download-" + uuid.uuid4().hex)
            digest = expected_sha256 or self.remote_sha256(remote)
            if self.backend.startswith("ssh"):
                with self.ssh.open_sftp() as sftp:
                    sftp.get(str(remote), str(temporary))
            else:
                # HTTP streaming is bounded and avoids loading remote model weights
                # into either a terminal output or Jupyter's JSON contents API.
                url = self.origin + self.base + "files/" + self._api_file_path(remote)
                with self.http.get(url, stream=True, timeout=self.config.timeout) as response:
                    if response.status_code != 200:
                        raise RemoteError(f"Remote download failed (HTTP {response.status_code})")
                    if "text/html" in response.headers.get("Content-Type", "").lower() and not str(remote).endswith((".html", ".htm")):
                        raise RemoteError("Remote download returned an HTML login page")
                    with temporary.open("wb") as stream:
                        for data in response.iter_content(chunk_size=chunk_bytes):
                            stream.write(data)
            if self._local_sha256(temporary) != digest:
                raise RemoteError("Downloaded file SHA-256 mismatch")
            temporary.replace(local)
        except Exception as exc:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
            raise RemoteError(f"Remote download failed: {_transport_error(exc)}") from None

    def _close_terminal(self):
        if self.ws:
            try:
                self.ws.close()
            except Exception:
                pass
            self.ws = None
        if self.terminal and self.http:
            try:
                self._api("DELETE", "terminals/" + quote(self.terminal, safe=""))
            except Exception:
                pass
            self.terminal = None

    def close(self):
        self._close_terminal()
        if self.ssh:
            self.ssh.close()
            self.ssh = None
        if self.http:
            self.http.close()
            self.http = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
