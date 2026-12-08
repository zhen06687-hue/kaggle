"""Execution-only native guard checks for Stage5 spawn workers.

No scientific implementation or checkpoint is changed. The already-installed
parent seccomp filter survives exec/spawn; each actual worker proves native
AF_INET/AF_INET6 EPERM before its scientific initializer and again afterwards.
"""
from __future__ import annotations
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

HELPER_SHA256 = "fb76dcec183af607804a8944001eccb26bab596d3e9c14b1c87e8d9b1840d140"
_WORKER_PROFILE = None
_WORKER_RECEIPT = None


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_helper(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or sha(path) != HELPER_SHA256:
        raise ValueError("The exact existing native guard helper is required")
    name = "_casmi26_stage5_native_helper"
    if name in sys.modules:
        helper = sys.modules[name]
        if Path(helper.__file__).resolve() != path.resolve():
            raise ValueError("Native guard helper origin changed")
        return helper
    spec = importlib.util.spec_from_file_location(name, path)
    helper = importlib.util.module_from_spec(spec)
    sys.modules[name] = helper
    spec.loader.exec_module(helper)
    return helper


def write_json(path, body):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + "." + str(os.getpid()) + ".pending")
    pending.write_text(json.dumps(body, sort_keys=True, indent=2, allow_nan=False) + "\n")
    pending.chmod(0o600)
    pending.replace(path)


def inherited_proof(helper, parent):
    before = helper.proc_seccomp_status()
    if (parent.get("external_guard_verified") is not True or parent.get("helper_source_sha256") != HELPER_SHA256
            or before["NoNewPrivs"] != 1 or before["Seccomp"] != 2
            or before["Seccomp_filters"] < parent["proc_status_after"]["Seccomp_filters"]):
        raise helper.GuardRejected("Actual spawn child did not retain the parent's native filter")
    # These direct libc probes bypass all Python socket monkeypatches.
    probes = helper._native_denial_probes()
    descriptors = helper._assert_only_local_ipc_descriptors()
    return {"worker_pid": os.getpid(), "parent_guard_pid": parent["pid"],
        "guard_installed_by_this_worker": False, "guard_inherited_from_parent": True,
        "proc_status": before, "native_libc_probes": probes,
        "native_ip_denial_verified": all(probes[name]["denied_by_os"] and probes[name]["errno"] == 1
            for name in ("AF_INET", "AF_INET6")),
        "local_unix_socket_descriptors": descriptors, "helper_source_sha256": HELPER_SHA256,
        "module_source_sha256": sha(__file__)}


def native_worker_initialize(descriptor, implementation, worker_session_root, tiered_audit):
    """Picklable initializer in a SHA-bound module, rather than __main__."""
    global _WORKER_PROFILE, _WORKER_RECEIPT
    helper = load_helper(os.environ["CASMI26_STAGE5_NATIVE_HELPER_PATH"])
    parent_path = Path(os.environ["CASMI26_STAGE5_NATIVE_PARENT_PROOF"])
    if sha(parent_path) != os.environ["CASMI26_STAGE5_NATIVE_PARENT_PROOF_SHA256"]:
        raise helper.GuardRejected("Parent native guard identity bytes changed")
    parent = json.loads(parent_path.read_text())
    before = inherited_proof(helper, parent)
    if not before["native_ip_denial_verified"]:
        raise helper.GuardRejected("Actual worker native networking was not denied")
    from src.inference.stage5_runtime import _stage5_worker_initialize
    if _stage5_worker_initialize is native_worker_initialize:
        raise helper.GuardRejected("Native spawn initializer recursively replaced its scientific target")
    _stage5_worker_initialize(descriptor, implementation, worker_session_root, tiered_audit)
    after = inherited_proof(helper, parent)
    receipt_dir = Path(os.environ["CASMI26_STAGE5_NATIVE_WORKER_PROOFS"])
    receipt = receipt_dir / (str(os.getpid()) + ".json")
    write_json(receipt, {"format": "casmi26-stage5-spawn-native-offline-proof-v1",
        "native_guard_verified_before_scientific_initializer": True, "before_initializer": before,
        "after_initializer": after, "scientific_initializer_source_sha256": sha(Path(__file__).with_name("stage5_runtime.py"))})
    _WORKER_RECEIPT = {"path": str(receipt), "sha256": sha(receipt), "pid": os.getpid()}
    from src.pipeline import stage4_parallel
    _WORKER_PROFILE = stage4_parallel._worker_profile
    stage4_parallel._worker_profile = native_worker_profile
    if worker_session_root is not None:
        profile = native_worker_profile()
        body = {"session": Path(worker_session_root).name, "profile": profile,
            "profile_sha256": stage4_parallel._digest(profile)}
        write_json(Path(worker_session_root) / (str(os.getpid()) + ".json"), body)


def native_worker_profile():
    if _WORKER_PROFILE is None or _WORKER_RECEIPT is None:
        raise RuntimeError("Native worker profile was requested before actual initialization")
    helper = load_helper(os.environ["CASMI26_STAGE5_NATIVE_HELPER_PATH"])
    status = helper.proc_seccomp_status()
    receipt = json.loads(Path(_WORKER_RECEIPT["path"]).read_text())
    floor = receipt["after_initializer"]["proc_status"]["Seccomp_filters"]
    if status["NoNewPrivs"] != 1 or status["Seccomp"] != 2 or status["Seccomp_filters"] < floor:
        raise helper.GuardRejected("Actual worker native filter was lost")
    return {**_WORKER_PROFILE(), "native_guard_inherited_and_verified": True,
        "native_guard_worker_receipt": _WORKER_RECEIPT,
        "native_guard_module_sha256": sha(__file__), "native_guard_helper_sha256": HELPER_SHA256,
        "current_worker_proc_seccomp_status": status}


def install_worker_checks(*, helper_path, parent_guard, proof_directory):
    """Called only after the fresh parent has installed its real OS guard."""
    directory = Path(proof_directory)
    directory.mkdir(parents=True, exist_ok=False)
    parent_path = directory / "parent_guard_identity.json"
    write_json(parent_path, {k: parent_guard[k] for k in
        ("pid", "external_guard_verified", "helper_source_sha256", "proc_status_after")})
    worker_dir = directory / "workers"; worker_dir.mkdir()
    os.environ.update(CASMI26_STAGE5_NATIVE_HELPER_PATH=str(Path(helper_path).resolve()),
        CASMI26_STAGE5_NATIVE_PARENT_PROOF=str(parent_path.resolve()),
        CASMI26_STAGE5_NATIVE_PARENT_PROOF_SHA256=sha(parent_path),
        CASMI26_STAGE5_NATIVE_WORKER_PROOFS=str(worker_dir.resolve()))
    from src.inference import stage5_runtime
    stage5_runtime._stage5_worker_initialize = native_worker_initialize
    return {"parent_identity_path": str(parent_path), "parent_identity_sha256": sha(parent_path),
        "worker_receipt_directory": str(worker_dir), "module_source_sha256": sha(__file__)}


def verify_worker_receipts(parallel, *, module_sha256):
    profiles = parallel["chemistry_pool"]["worker_initializations"]
    if not profiles:
        raise ValueError("Actual native-offline inference must complete real spawn-worker tasks")
    verified = []
    for profile in profiles:
        reference = profile.get("native_guard_worker_receipt", {})
        path = Path(reference.get("path", ""))
        if (profile.get("native_guard_inherited_and_verified") is not True
                or profile.get("native_guard_module_sha256") != module_sha256
                or profile.get("native_guard_helper_sha256") != HELPER_SHA256
                or reference.get("pid") != profile["pid"] or not path.is_file() or sha(path) != reference.get("sha256")):
            raise ValueError("Actual spawn worker lacks its SHA-bound native guard receipt")
        value = json.loads(path.read_text())
        if value.get("format") != "casmi26-stage5-spawn-native-offline-proof-v1":
            raise ValueError("Wrong actual worker native-guard proof format")
        for key in ("before_initializer", "after_initializer"):
            proof = value[key]
            if (proof["worker_pid"] != profile["pid"] or proof["module_source_sha256"] != module_sha256
                    or proof["helper_source_sha256"] != HELPER_SHA256 or not proof["native_ip_denial_verified"]):
                raise ValueError("Actual worker native denial was not proved before and after scientific initialization")
        verified.append({"pid": profile["pid"], "receipt_sha256": reference["sha256"], "native_ip_denial_verified": True})
    return {"actual_initialized_workers_verified": len(verified), "workers": verified,
        "spawn_guard_inheritance_verified": True, "python_socket_hook_is_not_the_native_proof": True}
