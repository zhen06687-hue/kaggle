"""Optional Linux process-only network denial, installed before scientific imports.

Use only inside a fresh child. The filter is irreversible for that process and
is inherited by its future threads/children; the parent and host are unchanged.
The default syscall action is ALLOW. Native IP/non-UNIX socket creation is denied.
AF_UNIX stream pairs and SEQPACKET driver endpoints support local CUDA IPC.
Local UNIX peers are trusted; this does not isolate hostile IPC/proxy services.
This is a native-network guard for trusted inference, not a hostile-code sandbox.
"""
from __future__ import annotations

import ctypes
import errno
import hashlib
import os
from pathlib import Path
import stat
import sys

SCIENTIFIC_MODULES = frozenset({"numpy", "torch", "polars", "pyarrow", "rdkit", "scipy", "numba", "llvmlite", "PIL"})
DENIED_SYSCALLS = (
    "accept", "accept4", "socketcall",
    "io_uring_setup", "io_uring_enter", "io_uring_register", "pidfd_getfd",
)
_REQUIRED_SYSCALLS = frozenset(DENIED_SYSCALLS) - {"socketcall"}


class GuardUnavailable(RuntimeError):
    """The library, kernel or verification surface cannot enforce this guard."""


class GuardRejected(RuntimeError):
    """The calling process is not fresh, or native verification failed."""


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def proc_seccomp_status():
    if sys.platform != "linux":
        raise GuardUnavailable("OS network guard requires Linux")
    try:
        result = {}
        for line in Path("/proc/self/status").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in {"NoNewPrivs", "Seccomp", "Seccomp_filters"}:
                result[key] = int(value.strip())
        if set(result) != {"NoNewPrivs", "Seccomp", "Seccomp_filters"}:
            raise GuardUnavailable("Kernel does not expose complete seccomp filter counts")
        return result
    except OSError as error:
        raise GuardUnavailable("Cannot inspect this process's seccomp state") from error


def inherited_socket_descriptors():
    """Find socket FDs, including AF_UNIX, without opening a network socket."""
    try:
        descriptors = list(Path("/proc/self/fd").iterdir())
    except OSError as error:
        raise GuardUnavailable("Cannot audit inherited file descriptors") from error
    sockets = []
    for path in descriptors:
        try:
            if stat.S_ISSOCK(os.fstat(int(path.name)).st_mode):
                sockets.append(int(path.name))
        except OSError as error:
            if error.errno != errno.EBADF:
                raise GuardUnavailable("Cannot audit an inherited file descriptor") from error
    return sorted(sockets)


def assert_fresh_single_thread(*, close_inherited_sockets=False):
    if sys.platform != "linux":
        raise GuardUnavailable("OS network guard requires Linux")
    try:
        threads = len(list(Path("/proc/self/task").iterdir()))
    except OSError as error:
        raise GuardUnavailable("Cannot verify a single-threaded process") from error
    if threads != 1:
        raise GuardRejected("Install the network guard in a fresh single-threaded child")
    loaded = sorted(SCIENTIFIC_MODULES.intersection(name.split(".", 1)[0] for name in sys.modules))
    if loaded:
        raise GuardRejected("Scientific modules were imported before OS network isolation")
    sockets = inherited_socket_descriptors()
    if sockets and not close_inherited_sockets:
        raise GuardRejected("Fresh child inherited socket descriptors: " + ",".join(map(str, sockets)))
    closed = []
    for descriptor in sockets:
        os.close(descriptor)
        closed.append(descriptor)
    if inherited_socket_descriptors():
        raise GuardRejected("Fresh child retained inherited socket descriptors")
    return {"threads_before_filter": threads, "scientific_modules_loaded_before_filter": [],
            "inherited_socket_descriptors": [], "inherited_socket_audit_verified": True,
            "closed_inherited_socket_descriptors": closed}


def _assert_only_local_ipc_descriptors():
    """Remaining sockets must have one of the explicitly allowed local types."""
    native = ctypes.CDLL(None, use_errno=True)
    native.getsockopt.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
    native.getsockopt.restype = ctypes.c_int
    descriptors = inherited_socket_descriptors()
    for descriptor in descriptors:
        domain, size = ctypes.c_int(), ctypes.c_uint(ctypes.sizeof(ctypes.c_int))
        if native.getsockopt(descriptor, 1, 39, ctypes.byref(domain), ctypes.byref(size)) != 0 or domain.value != 1:
            raise GuardRejected("Unexpected non-UNIX socket descriptor inside guarded inference")
        kind, size = ctypes.c_int(), ctypes.c_uint(ctypes.sizeof(ctypes.c_int))
        if native.getsockopt(descriptor, 1, 3, ctypes.byref(kind), ctypes.byref(size)) != 0 or kind.value not in (1, 5):
            raise GuardRejected("Unexpected local socket type inside guarded inference")
    return descriptors


def _native_denial_probes():
    """Call libc directly, bypassing Python socket hooks and monkeypatches."""
    native = ctypes.CDLL(None, use_errno=True)
    native.socket.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    native.socket.restype = ctypes.c_int
    native.connect.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint]
    native.connect.restype = ctypes.c_int
    native.socketpair.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    native.socketpair.restype = ctypes.c_int
    native.bind.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint]
    native.bind.restype = ctypes.c_int
    native.listen.argtypes = [ctypes.c_int, ctypes.c_int]
    native.listen.restype = ctypes.c_int
    native.setsockopt.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint]
    native.setsockopt.restype = ctypes.c_int
    result = {}
    # Linux ABI address families; no address, DNS request, or remote host is used.
    for name, family in (("AF_INET", 2), ("AF_INET6", 10), ("AF_UNIX_STREAM_socket", 1),
                         ("AF_NETLINK", 16), ("AF_PACKET", 17), ("AF_VSOCK", 40)):
        ctypes.set_errno(0)
        descriptor = native.socket(family, 1, 0)
        observed = ctypes.get_errno()
        if descriptor >= 0:
            os.close(descriptor)
            raise GuardRejected("Native socket creation escaped OS network isolation")
        if observed != errno.EPERM:
            raise GuardRejected("Native socket probe did not return the configured EPERM")
        result[name] = {"returncode": descriptor, "errno": observed, "denied_by_os": True}
    ctypes.set_errno(0)
    rc = native.connect(-1, None, 0)
    observed = ctypes.get_errno()
    if rc != -1 or observed != errno.EBADF:
        raise GuardRejected("Native connect did not validate an invalid descriptor")
    result["connect_invalid_fd"] = {"returncode": rc, "errno": observed, "fd_validation_only": True}
    # Reproduce only the baseline-proven driver IPC operations. The abstract
    # endpoint is private to this probe; no existing service/address is contacted.
    server = native.socket(1, 5 | os.O_CLOEXEC, 0)
    client = native.socket(1, 5 | os.O_CLOEXEC, 0)
    try:
        if min(server, client) < 0:
            raise GuardRejected("Native AF_UNIX SEQPACKET driver IPC is unavailable")
        address = ctypes.create_string_buffer(b'\x01\x00\x00casmi26-guard-' +
                                             str(os.getpid()).encode() + b'-' + os.urandom(8).hex().encode())
        credential_option = ctypes.c_int(1)
        if native.setsockopt(client, 1, 16, ctypes.byref(credential_option), ctypes.sizeof(credential_option)) != 0:
            raise GuardRejected("Native local-driver credential option is unavailable")
        if (native.bind(server, address, len(address.raw) - 1) != 0 or native.listen(server, 1) != 0
                or native.connect(client, address, len(address.raw) - 1) != 0):
            raise GuardRejected("Native AF_UNIX SEQPACKET bind/listen/connect probe failed")
    finally:
        for descriptor in (client, server):
            if descriptor >= 0: os.close(descriptor)
    result["AF_UNIX_SEQPACKET_driver_IPC"] = {"allowed_by_os": True, "setsockopt_verified": True,
        "bind_verified": True, "listen_verified": True, "connect_verified": True,
        "existing_external_peer_contacted": False}
    for name, family in (("AF_INET_SEQPACKET_socket", 2), ("AF_INET6_SEQPACKET_socket", 10),
                         ("AF_NETLINK_SEQPACKET_socket", 16), ("AF_PACKET_SEQPACKET_socket", 17),
                         ("AF_VSOCK_SEQPACKET_socket", 40)):
        ctypes.set_errno(0)
        descriptor = native.socket(family, 5 | os.O_CLOEXEC, 0)
        observed = ctypes.get_errno()
        if descriptor >= 0:
            os.close(descriptor)
            raise GuardRejected("Non-UNIX driver-type socket escaped native IP isolation")
        if observed != errno.EPERM:
            raise GuardRejected("Non-UNIX driver-type socket did not return EPERM")
        result[name] = {"returncode": descriptor, "errno": observed, "denied_by_os": True}
    pair = (ctypes.c_int * 2)()
    ctypes.set_errno(0)
    rc = native.socketpair(1, 1, 0, pair)
    observed = ctypes.get_errno()
    if rc != 0:
        raise GuardRejected("Native AF_UNIX socketpair IPC is unavailable")
    try:
        # os.read/write invoke native FD operations and do not use socket hooks.
        message = b"casmi26-local-ipc"
        if os.write(pair[0], message) != len(message) or os.read(pair[1], len(message)) != message:
            raise GuardRejected("Native AF_UNIX socketpair IPC roundtrip failed")
    finally:
        for descriptor in pair: os.close(descriptor)
    result["AF_UNIX_socketpair"] = {"returncode": rc, "errno": 0, "allowed_by_os": True,
                                   "local_roundtrip_verified": True}
    for name, kind in (("AF_UNIX_DGRAM_socketpair", 2), ("AF_UNIX_SEQPACKET_socketpair", 5)):
        ctypes.set_errno(0)
        rc = native.socketpair(1, kind, 0, pair)
        observed = ctypes.get_errno()
        if rc != -1 or observed != errno.EPERM:
            if rc == 0:
                for descriptor in pair: os.close(descriptor)
            raise GuardRejected("Addressable or unapproved local socketpair escaped isolation")
        result[name] = {"returncode": rc, "errno": observed, "denied_by_os": True}
    for name, family in (("AF_INET_socketpair", 2), ("AF_INET6_socketpair", 10),
                         ("AF_PACKET_socketpair", 17), ("AF_VSOCK_socketpair", 40)):
        ctypes.set_errno(0)
        rc = native.socketpair(family, 1, 0, pair)
        observed = ctypes.get_errno()
        if rc != -1 or observed != errno.EPERM:
            if rc == 0:
                for descriptor in pair: os.close(descriptor)
            raise GuardRejected("Non-UNIX socketpair escaped OS network isolation")
        result[name] = {"returncode": rc, "errno": observed, "denied_by_os": True}
    return result


def install_process_network_guard(*, library_path=None):
    """Irreversibly install and independently verify this fresh child's filter."""
    freshness = assert_fresh_single_thread(close_inherited_sockets=True)
    before = proc_seccomp_status()
    library = str(library_path) if library_path is not None else "libseccomp.so.2"
    try:
        seccomp = ctypes.CDLL(library, use_errno=True)
    except OSError as error:
        raise GuardUnavailable("libseccomp is unavailable; supply an installed Linux libseccomp.so.2") from error
    try:
        seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
        seccomp.seccomp_init.restype = ctypes.c_void_p
        seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
        seccomp.seccomp_release.restype = None
        seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
        seccomp.seccomp_syscall_resolve_name.restype = ctypes.c_int
        seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
        seccomp.seccomp_rule_add.restype = ctypes.c_int
        class ArgumentComparison(ctypes.Structure):
            _fields_ = [("arg", ctypes.c_uint), ("op", ctypes.c_int),
                        ("datum_a", ctypes.c_uint64), ("datum_b", ctypes.c_uint64)]
        seccomp.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int,
                                                 ctypes.c_uint, ctypes.POINTER(ArgumentComparison)]
        seccomp.seccomp_rule_add_array.restype = ctypes.c_int
        seccomp.seccomp_attr_set.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint32]
        seccomp.seccomp_attr_set.restype = ctypes.c_int
        seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
        seccomp.seccomp_load.restype = ctypes.c_int
        seccomp.seccomp_arch_native.argtypes = []
        seccomp.seccomp_arch_native.restype = ctypes.c_uint32
        seccomp.seccomp_api_get.argtypes = []
        seccomp.seccomp_api_get.restype = ctypes.c_uint
        class Version(ctypes.Structure):
            _fields_ = [("major", ctypes.c_uint), ("minor", ctypes.c_uint), ("micro", ctypes.c_uint)]
        seccomp.seccomp_version.argtypes = []
        seccomp.seccomp_version.restype = ctypes.POINTER(Version)
    except AttributeError as error:
        raise GuardUnavailable("Installed libseccomp lacks the required filter API") from error
    allow, deny = 0x7FFF0000, 0x00050000 | errno.EPERM
    context = seccomp.seccomp_init(allow)
    if not context:
        raise GuardUnavailable("libseccomp could not allocate a filter")
    denied, absent = {}, []
    try:
        # A different syscall ABI cannot use the default-ALLOW path. The native
        # ABI alone is enabled; libseccomp emits the architecture check.
        if seccomp.seccomp_attr_set(context, 2, 0x80000000) != 0:
            raise GuardUnavailable("Kernel/libseccomp lacks the required bad-ABI action")
        if seccomp.seccomp_attr_set(context, 4, 1) != 0:  # SCMP_FLTATR_CTL_TSYNC
            raise GuardUnavailable("Kernel/libseccomp lacks thread-synchronized filter loading")
        for name in DENIED_SYSCALLS:
            number = seccomp.seccomp_syscall_resolve_name(name.encode())
            if number < 0:
                # send/recv/socketcall can be libseccomp pseudo-syscalls on an
                # ABI whose actual operations use sendto/recvfrom/native socket.
                if name in _REQUIRED_SYSCALLS:
                    raise GuardUnavailable("Native networking syscall cannot be resolved: " + name)
                absent.append(name)
                continue
            rc = seccomp.seccomp_rule_add(context, deny, number, 0)
            if rc != 0:
                raise GuardUnavailable("Cannot add native network syscall rule: " + name)
            denied[name] = number
        pair_number = seccomp.seccomp_syscall_resolve_name(b"socketpair")
        if pair_number < 0:
            raise GuardUnavailable("Native socketpair cannot be resolved")
        comparison = ArgumentComparison(0, 1, 1, 0)  # SCMP_CMP_NE: domain != AF_UNIX.
        if seccomp.seccomp_rule_add_array(context, deny, pair_number, 1, ctypes.byref(comparison)) != 0:
            raise GuardUnavailable("Cannot restrict native socketpair to AF_UNIX")
        # A UNIX datagram pair can still sendto/sendmsg an external named or
        # abstract peer, bypassing connect denial. Permit STREAM only. Linux's
        # low-nibble SOCK_TYPE_MASK preserves NONBLOCK/CLOEXEC flag support.
        for kind in range(16):
            if kind == 1: continue
            comparison = ArgumentComparison(1, 7, 0xF, kind)  # SCMP_CMP_MASKED_EQ.
            if seccomp.seccomp_rule_add_array(context, deny, pair_number, 1, ctypes.byref(comparison)) != 0:
                raise GuardUnavailable("Cannot restrict native socketpair to SOCK_STREAM")
        socket_number = seccomp.seccomp_syscall_resolve_name(b"socket")
        if socket_number < 0: raise GuardUnavailable("Native socket cannot be resolved")
        comparison = ArgumentComparison(0, 1, 1, 0)  # Domain != AF_UNIX.
        if seccomp.seccomp_rule_add_array(context, deny, socket_number, 1, ctypes.byref(comparison)) != 0:
            raise GuardUnavailable("Cannot restrict native socket to AF_UNIX")
        for kind in range(16):
            if kind == 5: continue  # Baseline-proven driver SOCK_SEQPACKET only.
            comparison = ArgumentComparison(1, 7, 0xF, kind)
            if seccomp.seccomp_rule_add_array(context, deny, socket_number, 1, ctypes.byref(comparison)) != 0:
                raise GuardUnavailable("Cannot restrict native socket to SOCK_SEQPACKET")
        # libseccomp normally enables this itself; make the process property
        # explicit and verify it afterward. No privileges or namespace changes.
        native = ctypes.CDLL(None, use_errno=True)
        native.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
        native.prctl.restype = ctypes.c_int
        if native.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
            raise GuardUnavailable("Kernel refused this child's no-new-privileges setting")
        # Check again immediately before loading; libseccomp itself should not
        # create threads, and TSYNC also prevents an unsynchronized filter race.
        if len(list(Path("/proc/self/task").iterdir())) != 1:
            raise GuardRejected("Child gained threads before OS filter installation")
        rc = seccomp.seccomp_load(context)
        if rc != 0:
            raise GuardUnavailable("Kernel refused this child's seccomp filter (errno " + str(-rc) + ")")
    finally:
        seccomp.seccomp_release(context)
    after = proc_seccomp_status()
    if after["NoNewPrivs"] != 1 or after["Seccomp"] != 2 or after["Seccomp_filters"] <= before["Seccomp_filters"]:
        raise GuardRejected("Kernel did not expose a newly installed process filter")
    # This happens before the target module, its Python audit hook, and all
    # scientific imports. Direct libc calls establish OS enforcement.
    probes = _native_denial_probes()
    _assert_only_local_ipc_descriptors()
    return {"guard": "libseccomp-native-ip-deny-unix-driver-ipc-v3", "scope": "this_child_and_future_descendants_only",
            "pid": os.getpid(), "parent_pid": os.getppid(), **freshness,
            "libseccomp_library": library, "libseccomp_api_level": seccomp.seccomp_api_get(),
            "libseccomp_version": ".".join(str(getattr(seccomp.seccomp_version().contents, name))
                                           for name in ("major", "minor", "micro")),
            "python_version": ".".join(map(str, sys.version_info[:3])),
            "default_syscall_action": "ALLOW", "network_syscall_action": "ERRNO(EPERM)",
            "unexpected_abi_action": "KILL_PROCESS", "native_arch_token": hex(seccomp.seccomp_arch_native()),
            "thread_synchronized_filter_load": True,
            "ip_network_isolated": True, "all_sockets_denied": False,
            "local_ipc_allowed": True, "local_ipc_policy": "af_unix_stream_pairs_and_seqpacket_driver_endpoints",
            "af_unix_socketpair_allowed": True, "af_unix_seqpacket_socket_allowed": True,
            "external_unix_connections_allowed": True, "native_ip_socket_creation_denied": True,
            "local_ipc_peer_trust_required": True, "adversarial_unix_ipc_isolated": False,
            "threat_model": "trusted_inference_process_native_networking",
            "domain_filtered_native_syscalls": {
                "socketpair": {"number": pair_number, "allowed_domain": "AF_UNIX", "allowed_socket_types": ["SOCK_STREAM"]},
                "socket": {"number": socket_number, "allowed_domain": "AF_UNIX", "allowed_socket_types": ["SOCK_SEQPACKET"]}},
            "allowed_local_ipc_syscalls": ["connect", "bind", "listen"],
            "denied_native_syscalls": denied, "absent_or_pseudo_native_syscalls": absent,
            "proc_status_before": before, "proc_status_after": after,
            "native_libc_probes_before_target_imports": probes,
            "native_probes_bypass_python_audit_hooks": True,
            "external_guard_verified": True, "host_network_configuration_changed": False,
            "helper_source_sha256": file_sha256(__file__)}


def verify_guard_still_active(proof):
    """Verify the same process retained its irreversible filter after inference."""
    status = proc_seccomp_status()
    if proof.get("pid") != os.getpid() or proof.get("external_guard_verified") is not True:
        raise GuardRejected("Guard proof belongs to a different process")
    if status["NoNewPrivs"] != 1 or status["Seccomp"] != 2 or status["Seccomp_filters"] < proof["proc_status_after"]["Seccomp_filters"]:
        raise GuardRejected("OS network filter is not active after execution")
    probes = _native_denial_probes()
    descriptors = _assert_only_local_ipc_descriptors()
    return {"proc_status_after_execution": status, "native_libc_probes_after_execution": probes,
            "local_unix_socket_descriptors_after_execution": descriptors,
            "non_unix_socket_descriptors_after_execution": [],
            "same_process_filter_reverified": True}
