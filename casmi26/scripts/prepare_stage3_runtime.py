#!/usr/bin/env python3
"""Acquire a hash-pinned portable Python3.13 CPU runtime on persistent AutoDL storage.

--build-spec resolves public upstream metadata against the already validated
controller wheel inventory. Normal execution prepares only private release
paths; no global Python, system package, CUDA runtime, or model is modified.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import parse_qs, quote, unquote, urljoin, urlsplit
from urllib.request import Request, urlopen
import zipfile

FORMAT = "casmi26-python313-portable-runtime-v1"
PERSISTENT = Path("/root/autodl-tmp")
DEFAULT_ROOT = PERSISTENT / "casmi26"
DEFAULT_UV = "0.13.9"
DEFAULT_PYTHON = "3.13.5"
DEFAULT_PYTHON_RELEASE = "20250723"
PUBLIC_HOSTS = frozenset({"pypi.org", "files.pythonhosted.org", "pypi.tuna.tsinghua.edu.cn",
    "mirrors.aliyun.com", "download.pytorch.org", "download-r2.pytorch.org", "api.github.com",
    "github.com", "releases.astral.sh"})


class BootstrapError(RuntimeError):
    pass


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def normalized(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".pending")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def public_url(url):
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or parsed.hostname not in PUBLIC_HOSTS or parsed.username or parsed.password
            or parsed.query):
        raise BootstrapError("Artifact URL is not an approved public HTTPS endpoint")
    return url


def fetch_json(url):
    public_url(url)
    try:
        with urlopen(Request(url, headers={"User-Agent": "casmi26-runtime-bootstrap/1"}), timeout=25) as response:
            if urlsplit(response.geturl()).scheme != "https":
                raise BootstrapError("Public metadata redirected outside HTTPS")
            return json.load(response)
    except Exception as error:
        raise BootstrapError("Public metadata lookup failed (" + type(error).__name__ + ")") from None


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
    def handle_starttag(self, tag, attributes):
        if tag == "a":
            self.links.extend(value for key, value in attributes if key == "href" and value)


def _pypi_artifact(distribution, version, name, expected_sha=None, expected_bytes=None):
    metadata_url = "https://pypi.org/pypi/" + quote(distribution, safe="") + "/" + quote(version, safe="") + "/json"
    metadata = fetch_json(metadata_url)
    matches = [entry for entry in metadata.get("urls", []) if entry.get("filename") == name]
    if len(matches) != 1:
        raise BootstrapError("Exact upstream wheel filename was not found: " + name)
    item = matches[0]
    sha, size = item["digests"]["sha256"], item["size"]
    if (expected_sha is not None and sha != expected_sha) or (expected_bytes is not None and size != expected_bytes):
        raise BootstrapError("Upstream wheel metadata differs from validated controller bytes: " + name)
    url = public_url(item["url"])
    suffix = urlsplit(url).path
    mirrors = ["https://pypi.tuna.tsinghua.edu.cn" + suffix,
               "https://mirrors.aliyun.com/pypi" + suffix, url]
    return {"name": name, "sha256": sha, "bytes": size, "urls": mirrors,
            "metadata_url": metadata_url, "upstream_hash_verified": True}


def build_spec(inventory_path, *, uv_version=DEFAULT_UV, python_version=DEFAULT_PYTHON,
               python_release=DEFAULT_PYTHON_RELEASE):
    inventory = json.loads(Path(inventory_path).read_text())
    versions = {normalized(name): version for name, version in inventory.get("versions", {}).items()}
    if (inventory.get("cpu_only") is not True or inventory.get("target_runtime_executed") is not True
            or inventory.get("wheel_metadata_closure_checked") is not True
            or not versions.get("torch", "").endswith("+cpu") or versions.get("rdkit") != "2026.3.3"):
        raise BootstrapError("Input must be the verified Python3.13 CPU controller runtime inventory")
    items = inventory.get("wheel_files", [])
    if len(items) != len(versions) or not items:
        raise BootstrapError("Controller runtime wheel/version inventory is incomplete")
    torch_index = "https://download.pytorch.org/whl/cpu/torch/"
    try:
        with urlopen(torch_index, timeout=25) as response:
            links = _Links()
            links.feed(response.read().decode())
    except Exception as error:
        raise BootstrapError("Public CPU Torch index lookup failed (" + type(error).__name__ + ")") from None
    artifacts = []
    seen = set()
    for item in items:
        name = item["name"]
        if Path(name).name != name or not name.endswith(".whl") or len(name.split("-")) < 5:
            raise BootstrapError("Unsafe or malformed controller wheel filename")
        distribution, version = name.split("-", 2)[:2]
        distribution = normalized(distribution)
        if distribution in seen or versions.get(distribution) != version:
            raise BootstrapError("Controller wheel filename/version disagrees with its runtime inventory")
        seen.add(distribution)
        if distribution == "torch":
            candidates = [urljoin(torch_index, link) for link in links.links
                          if unquote(urlsplit(link).path.rsplit("/", 1)[-1]) == name]
            if len(candidates) != 1 or parse_qs(urlsplit(candidates[0]).fragment).get("sha256") != [item["sha256"]]:
                raise BootstrapError("Public CPU Torch index hash differs from controller inventory")
            url = public_url(candidates[0].split("#", 1)[0])
            alternate = url.replace("download-r2.pytorch.org", "download.pytorch.org")
            artifact = {"name": name, "sha256": item["sha256"], "bytes": item["bytes"],
                "urls": list(dict.fromkeys([url, alternate])), "metadata_url": torch_index,
                "upstream_hash_verified": True}
        else:
            artifact = _pypi_artifact(distribution, version, name, item["sha256"], item["bytes"])
        artifact.update(distribution=distribution, version=version)
        artifacts.append(artifact)
    uv_name = "uv-" + uv_version + "-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
    uv = _pypi_artifact("uv", uv_version, uv_name)
    uv["version"] = uv_version
    python_name = "cpython-" + python_version + "+" + python_release + "-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz"
    release_api = "https://api.github.com/repos/astral-sh/python-build-standalone/releases/tags/" + python_release
    release = fetch_json(release_api)
    matches = [asset for asset in release.get("assets", []) if asset.get("name") == python_name]
    if len(matches) != 1 or not re.fullmatch(r"sha256:[0-9a-f]{64}", matches[0].get("digest", "")):
        raise BootstrapError("Portable CPython release lacks an exact upstream SHA-256 asset")
    asset = matches[0]
    official = public_url(asset["browser_download_url"])
    mirror = official.replace("https://github.com/astral-sh/", "https://releases.astral.sh/github/")
    python = {"name": python_name, "sha256": asset["digest"].split(":", 1)[1], "bytes": asset["size"],
        "version": python_version, "release": python_release, "urls": [mirror, official],
        "metadata_url": release_api, "upstream_hash_verified": True}
    return {"format": FORMAT, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "controller_inventory_sha256": digest(inventory_path), "python_target": "3.13", "uv": uv,
        "portable_python": python, "wheels": artifacts,
        "requirements": [name + "==" + versions[name] for name in sorted(versions)],
        "wheel_bytes": sum(item["bytes"] for item in artifacts), "cpu_only": True,
        "remote_runtime_executed": False, "actual_test_inference_executed": False}


def validate_spec(spec):
    if spec.get("format") != FORMAT or spec.get("python_target") != "3.13" or spec.get("cpu_only") is not True:
        raise BootstrapError("Unsupported portable CPU runtime specification")
    artifacts = [spec["uv"], spec["portable_python"], *spec["wheels"]]
    names = set()
    for artifact in artifacts:
        name = artifact.get("name", "")
        if (not name or Path(name).name != name or name in names or ".." in Path(name).parts
                or not re.fullmatch(r"[0-9a-f]{64}", artifact.get("sha256", ""))
                or not isinstance(artifact.get("bytes"), int) or artifact["bytes"] < 1
                or artifact.get("upstream_hash_verified") is not True or not artifact.get("urls")):
            raise BootstrapError("Runtime artifact requires an exact safe filename, size and verified SHA-256")
        names.add(name)
        for url in artifact["urls"]:
            public_url(url)
        public_url(artifact.get("metadata_url", ""))
    if not re.fullmatch(r"[0-9a-f]{64}", spec.get("controller_inventory_sha256", "")):
        raise BootstrapError("Runtime spec is not bound to its verified controller inventory")
    versions = {}
    for pin in spec.get("requirements", []):
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([^\s]+)", pin)
        if not match:
            raise BootstrapError("Runtime install requirements must be exact package pins")
        key = normalized(match[1])
        if key in versions or key.startswith(("nvidia-", "cuda-")) or key == "triton":
            raise BootstrapError("Duplicate or CUDA dependency in CPU runtime requirements")
        versions[key] = match[2]
    wheel_versions = {item.get("distribution"): item.get("version") for item in spec["wheels"]}
    if (wheel_versions != versions or len(wheel_versions) != len(spec["wheels"])
            or not versions.get("torch", "").endswith("+cpu") or versions.get("rdkit") != "2026.3.3"
            or not re.fullmatch(r"3\.13\.[0-9]+", spec["portable_python"].get("version", ""))):
        raise BootstrapError("Runtime dependency closure or portable Python version is inconsistent")
    return artifacts


def valid_file(path, artifact):
    path = Path(path)
    return (path.is_file() and not path.is_symlink() and path.stat().st_size == artifact["bytes"]
            and digest(path) == artifact["sha256"])


def acquire(artifact, directory, *, offline_assets=None, offline=False, socket_timeout=25., max_seconds=900.):
    """Use validated cache/upload first; download mirrors with identical pinned bytes."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / artifact["name"]
    if valid_file(target, artifact):
        return target, {"name": artifact["name"], "source": "verified_cache"}
    if target.exists():
        target.unlink()
    if offline_assets is not None:
        uploaded = Path(offline_assets) / artifact["name"]
        if valid_file(uploaded, artifact):
            try:
                os.link(uploaded, target)
            except OSError:
                shutil.copy2(uploaded, target)
            return target, {"name": artifact["name"], "source": "verified_upload"}
    errors = []
    if not offline:
        deadline = time.monotonic() + max_seconds
        for position, url in enumerate(artifact["urls"]):
            temporary = directory / (artifact["name"] + ".pending")
            try:
                public_url(url)
                with urlopen(Request(url, headers={"User-Agent": "casmi26-runtime-bootstrap/1"}), timeout=socket_timeout) as response, temporary.open("wb") as output:
                    if urlsplit(response.geturl()).scheme != "https":
                        raise BootstrapError("Public artifact redirected outside HTTPS")
                    length = 0
                    while block := response.read(4 * 1024 * 1024):
                        length += len(block)
                        if length > artifact["bytes"] or time.monotonic() > deadline:
                            raise BootstrapError("Artifact exceeded its byte/time budget")
                        output.write(block)
                if not valid_file(temporary, artifact):
                    raise BootstrapError("Artifact checksum or byte count mismatch")
                temporary.replace(target)
                return target, {"name": artifact["name"], "source": "public_mirror_" + str(position),
                                "sha256_verified": True}
            except Exception as error:
                # HTTP exception bodies, redirects and proxy credentials never enter logs.
                errors.append(type(error).__name__)
                temporary.unlink(missing_ok=True)
                if time.monotonic() >= deadline:
                    break
    raise BootstrapError("Verified artifact unavailable: " + artifact["name"] + " [" + ",".join(errors or ["offline"]) + "]")


def extract_uv(wheel, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(wheel) as archive:
        entries = [entry for entry in archive.infolist() if PurePosixPath(entry.filename).name == "uv" and not entry.is_dir()]
        if len(entries) != 1 or entries[0].file_size > 200 * 1024 * 1024:
            raise BootstrapError("Verified uv wheel has an unexpected executable layout")
        entry = entries[0]
        if ((entry.external_attr >> 16) & 0o170000) == 0o120000:
            raise BootstrapError("uv executable archive symlinks are not allowed")
        with archive.open(entry) as source, target.open("wb") as output:
            shutil.copyfileobj(source, output, length=4 * 1024 * 1024)
    target.chmod(0o700)
    return target


@contextmanager
def verified_archive_mirror(archive_path, filename):
    """uv receives only the previously verified portable archive over loopback."""
    archive_path = Path(archive_path)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def serve(self, body):
            if unquote(urlsplit(self.path).path.rsplit("/", 1)[-1]) != filename:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(archive_path.stat().st_size))
            self.end_headers()
            if body:
                with archive_path.open("rb") as source:
                    shutil.copyfileobj(source, self.wfile, length=4 * 1024 * 1024)
        def do_GET(self):
            self.serve(True)
        def do_HEAD(self):
            self.serve(False)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=.1), daemon=True)
    thread.start()
    try:
        yield "http://127.0.0.1:" + str(server.server_address[1])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def run_checked(command, *, environment, stage, timeout=600):
    try:
        result = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=timeout)
    except Exception as error:
        raise BootstrapError("Runtime subprocess failed at " + stage + " (" + type(error).__name__ + ")") from None
    if result.returncode:
        raise BootstrapError("Runtime subprocess failed at " + stage + " (exit " + str(result.returncode) + ")")
    return result.stdout


def runtime_environment(root, runtime, cache):
    environment = dict(os.environ)
    # Isolate the CPU interpreter from the active CUDA training environment;
    # these edits affect child processes only, never the caller's environment.
    for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE", "VIRTUAL_ENV", "UV_PYTHON", "UV_OFFLINE",
                "LD_LIBRARY_PATH", "LD_PRELOAD"):
        environment.pop(key, None)
    bindings = {"UV_CACHE_DIR": cache / "uv", "UV_PYTHON_INSTALL_DIR": runtime / "managed",
        "UV_PYTHON_BIN_DIR": runtime / "bin", "UV_TOOL_DIR": runtime / "uv-tools",
        "UV_TOOL_BIN_DIR": runtime / "bin", "PIP_CACHE_DIR": cache / "pip", "TMPDIR": cache / "tmp",
        "NUMBA_CACHE_DIR": cache / "numba", "XDG_CACHE_HOME": cache / "xdg-cache",
        "XDG_DATA_HOME": runtime / "xdg-data", "XDG_CONFIG_HOME": runtime / "xdg-config"}
    for key, value in bindings.items():
        value.mkdir(parents=True, exist_ok=True)
        environment[key] = str(value)
    for key in ("NO_PROXY", "no_proxy"):
        previous = environment.get(key, "")
        environment[key] = ",".join(value for value in (previous, "localhost", "127.0.0.1", "::1") if value)
    environment.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", UV_LINK_MODE="copy",
                       POLARS_MAX_THREADS="4", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    return environment


NATIVE_VALIDATION = r'''
import sys,json,platform,time,importlib.metadata
from pathlib import Path
start=time.monotonic()
spec=json.loads(Path(sys.argv[1]).read_text())
def deny(event,arguments):
    if event in {'socket.__new__','socket.connect','socket.connect_ex','socket.getaddrinfo'}:
        raise RuntimeError('Runtime validation blocks Python socket creation')
sys.addaudithook(deny)
assert sys.version_info[:2]==(3,13) and sys.implementation.name=='cpython'
assert platform.machine()=='x86_64' and platform.system()=='Linux'
versions={}
for pin in spec['requirements']:
    name,version=pin.split('==')
    distribution=importlib.metadata.distribution(name)
    assert distribution.version==version
    assert Path(distribution.locate_file('')).resolve().is_relative_to(Path(sys.prefix).resolve())
    versions[name]=version
import numpy as np,polars as pl,pyarrow as pa,pyarrow.parquet as pq,numba,llvmlite
from PIL import Image
from rdkit import Chem,rdBase
import torch
assert torch.version.cuda is None and torch.__version__==versions['torch']
assert rdBase.rdkitVersion=='2026.03.3' and Chem.MolFromSmiles('CCO') is not None
assert Image.new('RGB',(1,1)).size==(1,1)
assert pl.DataFrame({'x':[1,2]})['x'].sum()==3
sink=pa.BufferOutputStream();table=pa.table({'x':[1,2]});pq.write_table(table,sink)
assert pq.read_table(pa.BufferReader(sink.getvalue())).equals(table)
@numba.njit
def total(values):return values.sum()
assert total(np.array([1.,2.,3.]))==6.
assert torch.equal(torch.tensor([1,2])+1,torch.tensor([2,3]))
print(json.dumps({'status':'PYTHON313_CPU_RUNTIME_READY','python':sys.version,'executable':sys.executable,
 'prefix':sys.prefix,'base_prefix':sys.base_prefix,'libc':list(platform.libc_ver()),'versions':versions,
 'cpu_only':True,'installation_no_index':True,'worker_socket_creation_blocked':True,
 'external_network_isolation_verified':False,'actual_test_inference_executed':False,
 'elapsed_seconds':time.monotonic()-start}))
'''


def install_runtime(spec, assets, root, *, spec_path):
    runtime = root / "release" / "python313"
    cache = PERSISTENT / ".cache" / "casmi26-python313"
    runtime.mkdir(parents=True, exist_ok=True)
    environment = runtime_environment(root, runtime, cache)
    uv = extract_uv(assets[spec["uv"]["name"]], runtime / "tools" / "uv")
    version = run_checked([str(uv), "--version"], environment=environment, stage="uv_version", timeout=20).strip()
    if not version.startswith("uv " + spec["uv"]["version"] + " "):
        raise BootstrapError("Private uv executable version differs from pinned source")
    base = [str(uv), "--no-config", "--cache-dir", str(cache / "uv")]
    available = json.loads(run_checked(base + ["python", "list", spec["portable_python"]["version"],
        "--all-versions", "--only-downloads", "--output-format", "json"],
        environment=environment, stage="portable_asset_selection", timeout=30))
    selected = [item for item in available if item.get("os") == "linux" and item.get("arch") == "x86_64"
                and item.get("libc") == "gnu" and item.get("variant") == "default"]
    if (len(selected) != 1 or unquote(urlsplit(selected[0]["url"]).path.rsplit("/", 1)[-1]) != spec["portable_python"]["name"]):
        raise BootstrapError("Pinned uv selects a different portable Python archive")
    managed = runtime / "managed"
    receipt_path = runtime / "portable_python_receipt.json"
    receipt = json.loads(receipt_path.read_text()) if receipt_path.is_file() else {}
    extra = [] if receipt.get("archive_sha256") == spec["portable_python"]["sha256"] else ["--reinstall"]
    with verified_archive_mirror(assets[spec["portable_python"]["name"]], spec["portable_python"]["name"]) as mirror:
        run_checked(base + ["python", "install", spec["portable_python"]["version"], "--install-dir", str(managed),
            "--no-bin", "--mirror", mirror, *extra], environment=environment, stage="portable_python_install", timeout=600)
    interpreters = [path for path in managed.rglob("python3.13") if path.parent.name == "bin" and path.is_file()]
    if len(interpreters) != 1 or not interpreters[0].resolve().is_relative_to(managed.resolve()):
        raise BootstrapError("Private managed Python installation layout is ambiguous")
    python = interpreters[0]
    actual = json.loads(run_checked([str(python), "-I", "-c",
        "import json,sys,platform;print(json.dumps(dict(version=list(sys.version_info[:3]),libc=platform.libc_ver(),prefix=sys.prefix)))"],
        environment=environment, stage="portable_python_native_probe", timeout=20))
    if (actual["version"] != list(map(int, spec["portable_python"]["version"].split(".")))
            or actual["libc"][0] != "glibc" or tuple(map(int, actual["libc"][1].split(".")[:2])) < (2, 28)):
        raise BootstrapError("Remote interpreter or host glibc cannot execute the pinned Python3.13 wheel target")
    save(receipt_path, {"archive_sha256": spec["portable_python"]["sha256"], "upstream_metadata": spec["portable_python"]["metadata_url"],
        "interpreter_sha256": digest(python.resolve()), "interpreter": str(python), "uv_version": version})
    venv = runtime / "venv"
    if not (venv / "pyvenv.cfg").exists():
        run_checked(base + ["venv", "--python", str(python), "--no-python-downloads", "--no-project", str(venv)],
                    environment=environment, stage="private_venv", timeout=120)
    venv_probe = json.loads(run_checked([str(venv / "bin/python"), "-I", "-c",
        "import json,sys;print(json.dumps(dict(version=list(sys.version_info[:3]),prefix=sys.prefix,base_prefix=sys.base_prefix)))"],
        environment=environment, stage="private_venv_base_probe", timeout=20))
    if (venv_probe["version"] != actual["version"]
            or Path(venv_probe["prefix"]).resolve() != venv.resolve()
            or not Path(venv_probe["base_prefix"]).resolve().is_relative_to(managed.resolve())):
        raise BootstrapError("Existing private venv does not use the verified portable interpreter; select a new runtime directory")
    wheels = runtime / "wheels"
    wheels.mkdir(exist_ok=True)
    by_name = {item["distribution"]: item for item in spec["wheels"]}
    hashed = []
    for pin in spec["requirements"]:
        name = normalized(pin.split("==")[0])
        item = by_name[name]
        target = wheels / item["name"]
        if not valid_file(target, item):
            if target.exists(): target.unlink()
            try: os.link(assets[item["name"]], target)
            except OSError: shutil.copy2(assets[item["name"]], target)
        hashed.append(pin + " --hash=sha256:" + item["sha256"])
    requirements = runtime / "offline_requirements_hashed.txt"
    requirements.write_text("\n".join(hashed) + "\n")
    (runtime / "offline_requirements.txt").write_text("\n".join(spec["requirements"]) + "\n")
    child_environment = {**environment, "UV_PYTHON_DOWNLOADS": "never"}
    run_checked(base + ["pip", "install", "--python", str(venv / "bin/python"), "--offline", "--no-index",
        "--find-links", str(wheels), "--only-binary", ":all:", "--require-hashes", "-r", str(requirements)],
        environment=child_environment, stage="private_offline_cpu_wheels", timeout=900)
    validator = runtime / "validate_native.py"
    validator.write_text(NATIVE_VALIDATION)
    report = json.loads(run_checked([str(venv / "bin/python"), "-I", str(validator), str(Path(spec_path).resolve())],
        environment=child_environment, stage="native_cpu_validation", timeout=180))
    if not Path(report["base_prefix"]).resolve().is_relative_to(managed.resolve()):
        raise BootstrapError("Existing private venv did not use the verified portable interpreter")
    report.update(portable_archive_sha256=spec["portable_python"]["sha256"], uv_artifact_sha256=spec["uv"]["sha256"],
        controller_inventory_sha256=spec["controller_inventory_sha256"], specification_sha256=digest(spec_path),
        wheelhouse=str(wheels), runtime=str(venv), global_environment_modified=False)
    return report


def prepare(spec_path, root=DEFAULT_ROOT, *, offline_assets=None, offline=False, acquire_only=False,
            allow_missing=False, artifact_timeout_seconds=300.):
    root = Path(root).resolve()
    persistent = PERSISTENT.resolve()
    if not root.is_relative_to(persistent) or root == persistent or not PERSISTENT.is_dir():
        raise BootstrapError("Remote runtime must use an existing AutoDL persistent data disk")
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise BootstrapError("This runtime specification targets Linux x86_64")
    libc = platform.libc_ver()
    if libc[0] != "glibc" or tuple(map(int, libc[1].split(".")[:2])) < (2, 28):
        raise BootstrapError("Remote host glibc is below the pinned manylinux2.28 wheel target")
    if not 30 <= artifact_timeout_seconds <= 1800:
        raise BootstrapError("Artifact download budget must be between 30 and 1800 seconds")
    spec = json.loads(Path(spec_path).read_text())
    artifacts = validate_spec(spec)
    runtime = root / "release" / "python313"
    cache = PERSISTENT / ".cache" / "casmi26-python313" / "artifacts"
    runtime.mkdir(parents=True, exist_ok=True)
    acquired, journal, missing = {}, [], []
    for artifact in artifacts:
        try:
            path, entry = acquire(artifact, cache, offline_assets=offline_assets, offline=offline,
                                  max_seconds=artifact_timeout_seconds)
            acquired[artifact["name"]] = path
            journal.append(entry)
            print(json.dumps({"artifact_ready": artifact["name"], "source": entry["source"]}), flush=True)
        except BootstrapError:
            missing.append({"name": artifact["name"], "sha256": artifact["sha256"], "bytes": artifact["bytes"],
                            "upload_to": str(cache / artifact["name"])})
            print(json.dumps({"verified_upload_needed": artifact["name"]}), flush=True)
    report = {"status": "NEEDS_VERIFIED_UPLOAD" if missing else "RUNTIME_ASSETS_READY",
        "specification_sha256": digest(spec_path), "artifacts": journal, "missing": missing,
        "remote_runtime_executed": False, "actual_test_inference_executed": False, "global_environment_modified": False}
    save(runtime / "runtime_report.json", report)
    save(runtime / "upload_requests.json", {"files": missing, "note": "Upload only these verified public archives/wheels; never copy the controller interpreter"})
    if missing:
        return report, (0 if acquire_only and allow_missing else 2)
    if not acquire_only:
        report = install_runtime(spec, acquired, root, spec_path=spec_path)
        report["remote_runtime_executed"] = True
        save(runtime / "runtime_report.json", report)
    return report, 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-spec", action="store_true")
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--uv-version", default=DEFAULT_UV)
    parser.add_argument("--python-version", default=DEFAULT_PYTHON)
    parser.add_argument("--python-release", default=DEFAULT_PYTHON_RELEASE)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--offline-assets", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--acquire-only", action="store_true")
    parser.add_argument("--artifact-timeout-seconds", type=float, default=300., help="Total per-artifact public download budget (30..1800 seconds)")
    parser.add_argument("--allow-missing", action="store_true", help="With --acquire-only, report missing uploads without failing an unrelated training phase")
    args = parser.parse_args(argv)
    if args.build_spec:
        if args.inventory is None: parser.error("--build-spec requires --inventory")
        spec = build_spec(args.inventory, uv_version=args.uv_version, python_version=args.python_version, python_release=args.python_release)
        validate_spec(spec)
        save(args.spec, spec)
        print(json.dumps({"status": "PORTABLE_RUNTIME_SPEC_READY", "specification_sha256": digest(args.spec),
                          "wheels": len(spec["wheels"]), "wheel_bytes": spec["wheel_bytes"],
                          "python_version": spec["portable_python"]["version"], "runtime_executed": False}))
        return 0
    if args.allow_missing and not args.acquire_only:
        parser.error("--allow-missing is limited to --acquire-only")
    try:
        report, code = prepare(args.spec, args.root, offline_assets=args.offline_assets, offline=args.offline,
                               acquire_only=args.acquire_only, allow_missing=args.allow_missing,
                               artifact_timeout_seconds=args.artifact_timeout_seconds)
    except Exception as error:
        print(json.dumps({"status": "RUNTIME_PREPARATION_FAILED", "exception_type": type(error).__name__,
                          "error": str(error) if isinstance(error, BootstrapError) else "Runtime preparation failed; no external response body recorded"}))
        return 1
    print(json.dumps({key: report[key] for key in ("status", "actual_test_inference_executed")
                      if key in report}, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
