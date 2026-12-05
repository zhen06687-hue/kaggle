#!/usr/bin/env python3
"""Plan an isolated CPython3.13 CUDA runtime; --execute performs installation.

Reuse the verified portable Python base and existing non-Torch CPU wheels.
The old CPU environment, Python3.12 training environment and Kaggle bundle are
never install targets. CUDA wheels stay in the private AutoDL GPU runtime/cache;
Kaggle inference must retain its own system CUDA Torch installation.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import re
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from scripts.prepare_stage3_runtime import (BootstrapError, PERSISTENT, DEFAULT_ROOT,
    digest, normalized, runtime_environment, save, validate_spec, valid_file)

FORMAT = "casmi26-python313-private-gpu-runtime-v1"
TORCH = {
    "name": "torch-2.8.0+cu128-cp313-cp313-manylinux_2_28_x86_64.whl",
    "version": "2.8.0+cu128", "bytes": 889052836,
    "sha256": "3a852369a38dec343d45ecd0bc3660f79b88a23e0c878d18707f7c13bf49538f",
    "url": "https://download-r2.pytorch.org/whl/cu128/torch-2.8.0%2Bcu128-cp313-cp313-manylinux_2_28_x86_64.whl",
    "metadata_sha256": "aad6db3dd1aeb1e9a59ab1143a372adba214646e6e8eb91c9e594d25b34c858c",
    "verified_public_index": "https://download.pytorch.org/whl/cu128/torch/",
}
TRITON = {
    "name": "triton-3.4.0-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
    "version": "3.4.0", "bytes": 155569223,
    "sha256": "00be2964616f4c619193cb0d1b29a99bd4b001d7dc333816073f92cf2a8ccdeb",
}
CUDA_DEPENDENCIES = {
    "nvidia-cuda-nvrtc-cu12": "12.8.93", "nvidia-cuda-runtime-cu12": "12.8.90",
    "nvidia-cuda-cupti-cu12": "12.8.90", "nvidia-cudnn-cu12": "9.10.2.21",
    "nvidia-cublas-cu12": "12.8.4.1", "nvidia-cufft-cu12": "11.3.3.83",
    "nvidia-curand-cu12": "10.3.9.90", "nvidia-cusolver-cu12": "11.7.3.90",
    "nvidia-cusparse-cu12": "12.5.8.93", "nvidia-cusparselt-cu12": "0.7.1",
    "nvidia-nccl-cu12": "2.27.3", "nvidia-nvtx-cu12": "12.8.90",
    "nvidia-nvjitlink-cu12": "12.8.93", "nvidia-cufile-cu12": "1.13.1.3",
    "triton": "3.4.0",
}
PUBLIC_INDEXES = ("https://pypi.tuna.tsinghua.edu.cn/simple",
                  "https://mirrors.aliyun.com/pypi/simple", "https://pypi.org/simple")


def _private_failure_logs(environment, stage, stdout, stderr):
    """Persist raw child output privately; never include it in an exception."""
    directory = environment.get("CASMI_STAGE3_GPU_DIAGNOSTIC_DIR")
    if not directory:
        return []
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", stage):
        stage = "subprocess"
    directory = Path(directory)
    if directory.is_symlink():
        raise BootstrapError("Private diagnostic directory cannot be a symlink")
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    directory.chmod(0o700)
    paths = []
    for kind, value in (("stdout", stdout), ("stderr", stderr)):
        descriptor, name = tempfile.mkstemp(prefix=stage + "-", suffix="." + kind + ".log", dir=directory)
        with os.fdopen(descriptor, "w") as handle:
            handle.write(value.decode(errors="replace") if isinstance(value, bytes) else (value or ""))
        Path(name).chmod(0o600)
        paths.append(name)
    return paths


def run_checked(command, *, environment, stage, timeout=600):
    try:
        result = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        paths = _private_failure_logs(environment, stage, error.stdout, error.stderr)
        suffix = "; private diagnostics: " + ", ".join(paths) if paths else ""
        raise BootstrapError("Runtime subprocess timed out at " + stage + suffix) from None
    except Exception as error:
        raise BootstrapError("Runtime subprocess failed at " + stage + " (" + type(error).__name__ + ")") from None
    if result.returncode:
        paths = _private_failure_logs(environment, stage, result.stdout, result.stderr)
        suffix = "; private diagnostics: " + ", ".join(paths) if paths else ""
        raise BootstrapError("Runtime subprocess failed at " + stage + " (exit " + str(result.returncode) + ")" + suffix)
    return result.stdout


@dataclass(frozen=True)
class Layout:
    root: Path

    @property
    def portable(self): return self.root / "release/python313"
    @property
    def old_cpu(self): return self.portable / "venv"
    @property
    def target(self): return self.portable / "gpu-venv"
    @property
    def control(self): return self.portable / "gpu_runtime"
    @property
    def wheels(self): return self.portable / "wheels"
    @property
    def uv(self): return self.portable / "tools/uv"
    @property
    def cache(self): return PERSISTENT / ".cache/casmi26-python313-gpu"


def build_plan(cpu_spec_path, root=DEFAULT_ROOT, *, index_url=PUBLIC_INDEXES[0], torch_wheel=None,
               cuda_provider_python=None, triton_wheel=None):
    """Read a verified CPU specification, but do not write, install or connect."""
    spec_path = Path(cpu_spec_path).resolve()
    spec = json.loads(spec_path.read_text())
    validate_spec(spec)
    if index_url not in PUBLIC_INDEXES:
        raise BootstrapError("GPU dependencies require an approved public package index")
    if cuda_provider_python is not None and torch_wheel is None:
        raise BootstrapError("CUDA provider reuse requires a local SHA-pinned CPython3.13 Torch wheel")
    if triton_wheel is not None and cuda_provider_python is None:
        raise BootstrapError("An offline Triton wheel applies to explicit CUDA provider reuse")
    layout = Layout(Path(root).resolve())
    scientific = [item for item in spec["wheels"] if item["distribution"] != "torch"]
    forbidden = {"torch", "triton"}
    if (not scientific or any(item["distribution"] in forbidden or item["distribution"].startswith("nvidia-")
                              for item in scientific)):
        raise BootstrapError("Only existing non-CUDA scientific wheels may be reused")
    torch_source = (str(Path(torch_wheel).resolve()) if torch_wheel else
                    TORCH["url"] + "#sha256=" + TORCH["sha256"])
    py = layout.target / "bin/python"
    base = [str(layout.uv), "--no-config", "--cache-dir", str(layout.cache / "uv")]
    commands = {
        "create_independent_venv": base + ["venv", "--python", str(layout.old_cpu / "bin/python"),
            "--no-python-downloads", "--no-project", str(layout.target)],
        "install_verified_scientific_wheels": base + ["pip", "install", "--python", str(py),
            "--offline", "--no-index", "--find-links", str(layout.wheels), "--only-binary", ":all:",
            "--no-deps", "--require-hashes", "-r", str(layout.control / "scientific_hashed.txt")],
        "install_pinned_cuda_torch": base + ["pip", "install", "--python", str(py),
            "--default-index", index_url, "--only-binary", ":all:",
            "--constraints", str(layout.control / "scientific_constraints.txt"),
            torch_source],
        "validate_native_cuda": [str(py), "-I", str(layout.control / "validate_gpu.py"),
            str(layout.control / "validation_spec.json")],
    }
    if cuda_provider_python is not None:
        commands["install_pinned_cuda_torch"] = base + ["pip", "install", "--python", str(py),
            "--offline", "--no-index", "--no-deps", str(Path(torch_wheel).resolve())]
        commands["install_cp313_triton"] = base + ["pip", "install", "--python", str(py),
            "--only-binary", ":all:", "--no-deps"] + (["--offline", "--no-index", str(Path(triton_wheel).resolve())]
                if triton_wheel else ["--default-index", index_url, "triton==" + TRITON["version"]])
    commands["check_installed_dependency_closure"] = base + ["pip", "check", "--python", str(py)]
    return {"cuda_provider_python": str(Path(cuda_provider_python).resolve()) if cuda_provider_python else None,
        "cuda_provider_copy_only": "14 py3-none NVIDIA distributions; no Torch or Triton source files",
        "triton_offline_wheel": str(Path(triton_wheel).resolve()) if triton_wheel else None,
        "format": FORMAT, "status": "GPU_RUNTIME_PLANNED_NOT_EXECUTED", "python_target": "3.13",
        "root": str(layout.root), "gpu_venv": str(layout.target), "cpu_venv_reused_as_base": str(layout.old_cpu),
        "training_venv_install_target": False, "old_cpu_venv_install_target": False,
        "kaggle_bundle_install_target": False, "cuda_wheels_for_kaggle_bundle": False,
        "specification_sha256": digest(spec_path), "torch": dict(TORCH),
        "cuda_dependencies": dict(CUDA_DEPENDENCIES), "scientific_wheels": scientific,
        "scientific_wheelhouse": str(layout.wheels), "commands": commands,
        "runtime_executed": False, "actual_test_inference_executed": False,
        "download_or_install_performed": False}


GPU_VALIDATION = r'''
import sys,json,platform,importlib.metadata,time
from pathlib import Path
start=time.monotonic()
spec=json.loads(Path(sys.argv[1]).read_text())
def deny(event,arguments):
    if event in {'socket.__new__','socket.connect','socket.connect_ex','socket.getaddrinfo'}:
        raise RuntimeError('GPU runtime validation blocks Python socket creation')
sys.addaudithook(deny)
assert sys.version_info[:2]==(3,13) and sys.implementation.name=='cpython'
assert platform.machine()=='x86_64' and platform.system()=='Linux'
assert Path(sys.prefix).resolve()==Path(spec['gpu_venv']).resolve()
assert Path(sys.base_prefix).resolve().is_relative_to(Path(spec['managed_base']).resolve())
versions={}
for name,version in spec['versions'].items():
    dist=importlib.metadata.distribution(name)
    assert dist.version==version,(name,dist.version,version)
    assert Path(dist.locate_file('')).resolve().is_relative_to(Path(sys.prefix).resolve())
    versions[name]=version
import numpy as np,polars as pl,pyarrow as pa,numba,llvmlite
from rdkit import Chem,rdBase
import torch
assert rdBase.rdkitVersion=='2026.03.3' and Chem.MolFromSmiles('CCO') is not None
assert torch.__version__=='2.8.0+cu128' and torch.version.cuda=='12.8'
assert torch.cuda.is_available(),'CUDA driver/GPU not available to the isolated Python3.13 runtime'
x=torch.from_numpy(np.arange(16,dtype=np.float32).reshape(4,4)).to('cuda')
y=x@x.T
torch.cuda.synchronize()
assert torch.equal(y.cpu(),torch.arange(16,dtype=torch.float32).reshape(4,4)@torch.arange(16,dtype=torch.float32).reshape(4,4).T)
print(json.dumps({'status':'PYTHON313_GPU_RUNTIME_READY','python':sys.version,'executable':sys.executable,
 'prefix':sys.prefix,'base_prefix':sys.base_prefix,'versions':versions,'torch_cuda':torch.version.cuda,
 'gpu_name':torch.cuda.get_device_name(),'bf16_supported':torch.cuda.is_bf16_supported(),
 'actual_cuda_matmul_verified':True,'worker_socket_creation_blocked':True,
 'external_network_isolation_verified':False,'actual_test_inference_executed':False,
 'elapsed_seconds':time.monotonic()-start}))
'''

CUDA_PROVIDER_INVENTORY = r'''
import importlib.metadata as metadata,json,sys
from pathlib import Path
expected=json.loads(sys.argv[1])
items=[]
for name,version in expected.items():
    distribution=metadata.distribution(name)
    if distribution.version!=version:
        raise RuntimeError('CUDA provider dependency version mismatch: '+name)
    base=Path(distribution.locate_file('')).resolve()
    paths=list(distribution.files or [])
    metadata_names={path.parts[0] for path in paths if path.parts and path.parts[0].endswith('.dist-info')}
    if len(metadata_names)!=1:
        raise RuntimeError('CUDA provider lacks an exact wheel metadata directory: '+name)
    dist_info=metadata_names.pop()
    wheel=distribution.read_text('WHEEL') or ''
    tags=[line.split(':',1)[1].strip() for line in wheel.splitlines() if line.startswith('Tag:')]
    files=[];ignored=0
    for path in paths:
        parts=path.parts
        if '__pycache__' in parts or path.suffix in {'.pyc','.pyo'}:
            ignored+=1
            continue
        files.append(str(path))
    items.append(dict(name=name,version=distribution.version,source_site_packages=str(base),
                      dist_info=dist_info,wheel_tags=tags,files=files,ignored_bytecode_files=ignored))
print(json.dumps(dict(provider_python=sys.executable,provider_python_version=list(sys.version_info[:3]),
 provider_torch_version=metadata.version('torch'),distributions=items)))
'''


def _provider_file(source_base, relative, dist_info):
    from pathlib import PurePosixPath
    path = PurePosixPath(relative)
    if (path.is_absolute() or not path.parts or '..' in path.parts
            or path.parts[0] not in {'nvidia',dist_info}):
        raise BootstrapError('CUDA provider record escaped its NVIDIA namespace or own metadata')
    if '__pycache__' in path.parts or path.suffix in {'.pyc','.pyo'} or '.cpython-' in path.name:
        raise BootstrapError('CUDA provider cannot copy Python-version-specific binaries or bytecode')
    base = Path(source_base).resolve()
    source = (base / Path(*path.parts)).resolve()
    if (not source.is_file() or not source.is_relative_to(base)
            or source.relative_to(base).parts[0] not in {'nvidia',dist_info}):
        raise BootstrapError('CUDA provider source is missing or outside its approved package subtree')
    return source, Path(*path.parts)


def _copy_provider_inventory(inventory, target_site):
    """Copy only independently verified ABI-neutral packages; never edit source."""
    expected = {name:version for name,version in CUDA_DEPENDENCIES.items() if name!='triton'}
    items = inventory.get('distributions', [])
    actual = {item.get('name'):item.get('version') for item in items}
    if (inventory.get('provider_torch_version') != TORCH['version']
            or actual != expected or len(items)!=len(expected)):
        raise BootstrapError('CUDA provider must supply exactly the matching fourteen NVIDIA dependencies')
    target_site = Path(target_site).resolve()
    target_site.mkdir(parents=True, exist_ok=True)
    proof = {'provider_python':inventory.get('provider_python'),
        'provider_python_version':inventory.get('provider_python_version'),
        'provider_torch_version':inventory.get('provider_torch_version'),
        'target_site_packages':str(target_site),'source_modified':False,
        'excluded_python_specific_distributions':['torch','triton'],
        'copy_method':'independent_files','copied_bytes':0,'reused_identical_bytes':0,'distributions':[]}
    for item in items:
        dist_info=item.get('dist_info','')
        normalized_name=item['name'].replace('-','_')
        if (Path(dist_info).name!=dist_info or not dist_info.startswith(normalized_name+'-')
                or not dist_info.endswith('.dist-info') or not item.get('files')):
            raise BootstrapError('CUDA provider has unsafe or incomplete wheel metadata')
        tags=item.get('wheel_tags',[])
        if not tags:
            raise BootstrapError('CUDA provider does not identify an ABI-independent wheel')
        for tag in tags:
            components=tag.split('-')
            if (len(components)!=3 or 'py3' not in components[0].split('.') or components[1]!='none'
                    or not (components[2]=='any' or components[2].endswith('x86_64'))):
                raise BootstrapError('CUDA provider cannot copy a CPython-specific or foreign-platform wheel')
        conflicting=[path for path in target_site.glob(normalized_name+'-*.dist-info') if path.name!=dist_info]
        if conflicting:
            raise BootstrapError('Independent GPU target already contains a different NVIDIA package version')
        records=[]
        for relative in item['files']:
            source,relpath=_provider_file(item['source_site_packages'],relative,dist_info)
            target=target_site/relpath
            if not target.parent.resolve().is_relative_to(target_site) or target.is_symlink():
                raise BootstrapError('CUDA provider destination escaped the independent GPU environment')
            target.parent.mkdir(parents=True,exist_ok=True)
            source_sha=digest(source)
            size=source.stat().st_size
            identical=(target.is_file() and target.stat().st_size==size and digest(target)==source_sha)
            same_inode=identical and os.path.samefile(source,target)
            if target.exists() and not identical:
                raise BootstrapError('Existing GPU NVIDIA file differs from the matching source package')
            if not identical or same_inode:
                descriptor,temporary=tempfile.mkstemp(prefix='.cuda-copy-',dir=target.parent)
                os.close(descriptor)
                temporary=Path(temporary)
                try:
                    shutil.copyfile(source,temporary)
                    if temporary.stat().st_size!=size or digest(temporary)!=source_sha:
                        raise BootstrapError('Copied NVIDIA library failed source SHA/size verification')
                    temporary.chmod(source.stat().st_mode & 0o755)
                    temporary.replace(target)
                finally:
                    temporary.unlink(missing_ok=True)
                proof['copied_bytes']+=size
            else:
                proof['reused_identical_bytes']+=size
            records.append({'path':str(relpath),'bytes':size,'sha256':source_sha})
        # Require real metadata in the copied package, not only a claim in JSON.
        metadata_path=target_site/dist_info/'METADATA'
        wheel_path=target_site/dist_info/'WHEEL'
        if not metadata_path.is_file() or not wheel_path.is_file() or not (target_site/dist_info/'RECORD').is_file():
            raise BootstrapError('CUDA provider did not copy complete distribution metadata')
        from email.parser import Parser
        copied=Parser().parsestr(metadata_path.read_text())
        if normalized(copied.get('Name',''))!=item['name'] or copied.get('Version')!=item['version']:
            raise BootstrapError('Copied NVIDIA metadata differs from the exact required distribution')
        actual_tags=[line.split(':',1)[1].strip() for line in wheel_path.read_text().splitlines() if line.startswith('Tag:')]
        if actual_tags!=tags:
            raise BootstrapError('Copied NVIDIA wheel tags differ from the ABI-neutral source proof')
        proof['distributions'].append({'name':item['name'],'version':item['version'],
            'source_site_packages':item['source_site_packages'],'dist_info':dist_info,'wheel_tags':tags,
            'ignored_bytecode_files':item.get('ignored_bytecode_files',0),'files':records})
    return proof


def copy_cuda_provider(provider_python, layout, *, environment):
    expected={name:version for name,version in CUDA_DEPENDENCIES.items() if name!='triton'}
    inventory=json.loads(run_checked([str(provider_python),'-I','-c',CUDA_PROVIDER_INVENTORY,json.dumps(expected)],
        environment=environment,stage='read_only_cuda_provider_inventory',timeout=90))
    site=json.loads(run_checked([str(layout.target/'bin/python'),'-I','-c',
        "import json,sysconfig;print(json.dumps(sysconfig.get_paths()['purelib']))"],
        environment=environment,stage='independent_gpu_site_packages',timeout=30))
    if not Path(site).resolve().is_relative_to(layout.target.resolve()):
        raise BootstrapError('CUDA copy destination is not inside the independent GPU environment')
    proof=_copy_provider_inventory(inventory,site)
    proof['created_at_utc']=datetime.now(timezone.utc).isoformat()
    save(layout.control/'cuda_provider_proof.json',proof)
    return proof


def gpu_environment(layout):
    environment = runtime_environment(layout.root, layout.control, layout.cache)
    # The base helper removes stale training LD/Python bindings. Only driver
    # locations, rather than system CUDA math libraries, may be retained.
    driver_paths = [value for value in ("/usr/local/nvidia/lib", "/usr/local/nvidia/lib64") if Path(value).is_dir()]
    if driver_paths:
        environment["LD_LIBRARY_PATH"] = ":".join(driver_paths)
    for key in ("UV_INDEX", "UV_DEFAULT_INDEX", "UV_INDEX_URL", "UV_EXTRA_INDEX_URL", "PIP_INDEX_URL",
                "PIP_EXTRA_INDEX_URL", "PIP_FIND_LINKS", "UV_FIND_LINKS", "UV_NO_INDEX"):
        environment.pop(key, None)
    environment.update(UV_LINK_MODE="hardlink", UV_PYTHON_DOWNLOADS="never",
        CASMI_STAGE3_GPU_DIAGNOSTIC_DIR=str(layout.control / "private_logs"))
    return environment


def execute(cpu_spec_path, root=DEFAULT_ROOT, *, index_url=PUBLIC_INDEXES[0], torch_wheel=None,
            minimum_free_gib=8., install_timeout=3600, cuda_provider_python=None, triton_wheel=None):
    import fcntl
    plan = build_plan(cpu_spec_path, root, index_url=index_url, torch_wheel=torch_wheel,
        cuda_provider_python=cuda_provider_python, triton_wheel=triton_wheel)
    layout = Layout(Path(root).resolve())
    persistent = PERSISTENT.resolve()
    if (not persistent.is_dir() or layout.root == persistent or not layout.root.is_relative_to(persistent)
            or not layout.root.is_dir() or platform.system() != "Linux" or platform.machine() != "x86_64"):
        raise BootstrapError("GPU runtime execution requires an existing AutoDL Linux x86_64 persistent root")
    if (any(path.is_symlink() for path in (layout.root / "release", layout.portable, layout.old_cpu, layout.target, layout.control))
            or layout.target.resolve() == layout.old_cpu.resolve()):
        raise BootstrapError("GPU runtime target must be a separate directory, never an old environment alias")
    if not layout.uv.is_file() or not (layout.old_cpu / "bin/python").is_file():
        raise BootstrapError("First prepare the existing verified Python3.13 CPU runtime and its private uv")
    if not math.isfinite(minimum_free_gib) or minimum_free_gib < 0 or not 60 <= install_timeout <= 7200:
        raise BootstrapError("Invalid GPU runtime free-space or installation time budget")
    if shutil.disk_usage(layout.root).free < minimum_free_gib * 1024**3:
        raise BootstrapError("Insufficient persistent free space for the independent CUDA runtime")
    for artifact in plan["scientific_wheels"]:
        if not valid_file(layout.wheels / artifact["name"], artifact):
            raise BootstrapError("Existing scientific wheel failed its original SHA/size check: " + artifact["name"])
    if torch_wheel and not valid_file(torch_wheel, TORCH):
        raise BootstrapError("Uploaded GPU Torch wheel failed its public SHA/size check")
    if triton_wheel and not valid_file(triton_wheel, TRITON):
        raise BootstrapError("Uploaded CPython3.13 Triton wheel failed its public SHA/size check")
    if cuda_provider_python is not None:
        names = {item["distribution"] for item in plan["scientific_wheels"]}
        if not {"filelock", "typing-extensions", "setuptools", "sympy", "networkx", "jinja2", "fsspec"} <= names:
            raise BootstrapError("Verified CPU scientific inventory lacks a required Torch Python dependency")
    layout.control.mkdir(parents=True, exist_ok=True)
    with (layout.control / "prepare.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise BootstrapError("Another independent GPU runtime preparation is already active") from None
        environment = gpu_environment(layout)
        probe_code = ("import json,sys,importlib.metadata;print(json.dumps(dict(version=list(sys.version_info[:3]),"
                      "prefix=sys.prefix,base_prefix=sys.base_prefix,torch=importlib.metadata.version('torch'))))")
        old_before = json.loads(run_checked([str(layout.old_cpu / "bin/python"), "-I", "-c", probe_code],
            environment=environment, stage="old_cpu_base_probe", timeout=30))
        if (old_before["version"][:2] != [3,13] or not old_before["torch"].endswith("+cpu")
                or Path(old_before["prefix"]).resolve() != layout.old_cpu.resolve()
                or not Path(old_before["base_prefix"]).resolve().is_relative_to((layout.portable / "managed").resolve())):
            raise BootstrapError("The reused CPU environment is not the existing managed Python3.13 CPU runtime")
        pins = [item["distribution"] + "==" + item["version"] for item in plan["scientific_wheels"]]
        (layout.control / "scientific_constraints.txt").write_text("\n".join(pins) + "\n")
        (layout.control / "scientific_hashed.txt").write_text("\n".join(
            pin + " --hash=sha256:" + item["sha256"] for pin,item in zip(pins,plan["scientific_wheels"])) + "\n")
        validation = {"gpu_venv": str(layout.target), "managed_base": str(layout.portable / "managed"),
            "versions": {**{item["distribution"]:item["version"] for item in plan["scientific_wheels"]},
                         "torch":TORCH["version"], **CUDA_DEPENDENCIES}}
        save(layout.control / "validation_spec.json", validation)
        (layout.control / "validate_gpu.py").write_text(GPU_VALIDATION)
        save(layout.control / "plan.json", plan)
        if not (layout.target / "pyvenv.cfg").is_file():
            if layout.target.exists() and any(layout.target.iterdir()):
                raise BootstrapError("New GPU target already contains unrelated files")
            run_checked(plan["commands"]["create_independent_venv"], environment=environment,
                        stage="independent_gpu_venv", timeout=120)
        target_probe = json.loads(run_checked([str(layout.target / "bin/python"), "-I", "-c",
            "import json,sys;print(json.dumps(dict(version=list(sys.version_info[:3]),prefix=sys.prefix,base_prefix=sys.base_prefix)))"],
            environment=environment, stage="gpu_venv_base_probe", timeout=30))
        if (target_probe["version"] != old_before["version"] or target_probe["base_prefix"] != old_before["base_prefix"]
                or Path(target_probe["prefix"]).resolve() != layout.target.resolve()):
            raise BootstrapError("Independent GPU environment did not reuse the verified portable Python base")
        run_checked(plan["commands"]["install_verified_scientific_wheels"], environment=environment,
                    stage="reuse_scientific_wheels", timeout=600)
        provider_proof = None
        if cuda_provider_python is not None:
            provider_proof = copy_cuda_provider(cuda_provider_python, layout, environment=environment)
        run_checked(plan["commands"]["install_pinned_cuda_torch"], environment=environment,
                    stage="install_private_cuda_wheels", timeout=install_timeout)
        if cuda_provider_python is not None:
            run_checked(plan["commands"]["install_cp313_triton"], environment=environment,
                        stage="install_private_cp313_triton", timeout=install_timeout)
        run_checked(plan["commands"]["check_installed_dependency_closure"], environment=environment,
                    stage="verify_installed_dependency_closure", timeout=120)
        report = json.loads(run_checked(plan["commands"]["validate_native_cuda"], environment=environment,
                                      stage="native_gpu_validation", timeout=180))
        if report.get("status") != "PYTHON313_GPU_RUNTIME_READY" or report.get("actual_cuda_matmul_verified") is not True:
            raise BootstrapError("GPU validation did not prove a native CUDA computation")
        old_after = json.loads(run_checked([str(layout.old_cpu / "bin/python"), "-I", "-c", probe_code],
            environment=environment, stage="old_cpu_unchanged_probe", timeout=30))
        if old_before != old_after:
            raise BootstrapError("Existing CPU runtime provenance changed during independent GPU preparation")
        report.update(format=FORMAT, prepared_at_utc=datetime.now(timezone.utc).isoformat(),
            cpu_specification_sha256=plan["specification_sha256"], gpu_torch_public_sha256=TORCH["sha256"],
            old_cpu_runtime_unchanged=True, training_venv_install_target=False,
            cuda_wheels_for_kaggle_bundle=False, kaggle_environment_modified=False,
            private_gpu_runtime=str(layout.target), runtime_executed=True)
        if provider_proof is not None:
            report.update(cuda_provider_proof_sha256=digest(layout.control / "cuda_provider_proof.json"),
                          cuda_provider_distributions=len(provider_proof["distributions"]),
                          cuda_provider_copied_bytes=provider_proof["copied_bytes"],
                          cuda_provider_source_modified=False)
        save(layout.control / "runtime_report.json", report)
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-spec", type=Path, required=True, help="The same verified CPU spec used by prepare_stage3_runtime.py")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--index-url", choices=PUBLIC_INDEXES, default=PUBLIC_INDEXES[0])
    parser.add_argument("--torch-wheel", type=Path, help="Optional previously downloaded official GPU wheel; exact public SHA checked")
    parser.add_argument("--cuda-provider-python", type=Path,
        help="Read-only source of exact py3-none NVIDIA distributions; never copies old Torch or Triton")
    parser.add_argument("--triton-wheel", type=Path, help="Optional SHA-pinned CP313 Triton wheel for fully offline provider mode")
    parser.add_argument("--minimum-free-gib", type=float, default=8.)
    parser.add_argument("--install-timeout-seconds", type=int, default=3600)
    parser.add_argument("--execute", action="store_true", help="Create and install only the dedicated private gpu-venv")
    args = parser.parse_args(argv)
    try:
        if args.execute:
            result = execute(args.cpu_spec,args.root,index_url=args.index_url,torch_wheel=args.torch_wheel,
                minimum_free_gib=args.minimum_free_gib,install_timeout=args.install_timeout_seconds,
                cuda_provider_python=args.cuda_provider_python,triton_wheel=args.triton_wheel)
        else:
            result = build_plan(args.cpu_spec,args.root,index_url=args.index_url,torch_wheel=args.torch_wheel,
                cuda_provider_python=args.cuda_provider_python,triton_wheel=args.triton_wheel)
    except Exception as error:
        print(json.dumps({"status":"GPU_RUNTIME_PREPARATION_FAILED","exception_type":type(error).__name__,
            "error":str(error) if isinstance(error,BootstrapError) else "Runtime preparation failed; external response omitted"}))
        return 1
    print(json.dumps(result,indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
