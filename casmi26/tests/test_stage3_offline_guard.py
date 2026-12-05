"""Native seccomp tests run in disposable children, never the pytest process."""
from __future__ import annotations

import errno
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from types import SimpleNamespace

import pytest

from src.utils import offline_guard

PROJECT = Path(__file__).resolve().parents[1]
HELPER = PROJECT / "src/utils/offline_guard.py"
LAUNCHER = PROJECT / "scripts/run_stage3_offline_guard.py"
LOADER = """import importlib.util,json,sys
spec=importlib.util.spec_from_file_location('native_guard_under_test',sys.argv[1])
guard=importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)
"""


def _child(code, *, timeout=30):
    result = subprocess.run([sys.executable, "-I", "-c", LOADER + code, str(HELPER)],
                            text=True, capture_output=True, timeout=timeout)
    assert result.returncode == 0, (result.stdout, result.stderr)
    return json.loads(result.stdout.strip().splitlines()[-1])


def _launch(proof, *arguments, pass_fds=()):
    return subprocess.run([sys.executable, str(LAUNCHER), "--proof", str(proof), *arguments],
                          capture_output=True, text=True, timeout=45, pass_fds=pass_fds)


def _assert_native_proof(proof):
    assert proof["external_guard_verified"] is True
    assert proof["proc_status_after"]["Seccomp"] == 2
    assert proof["proc_status_after"]["NoNewPrivs"] == 1
    assert proof["proc_status_after"]["Seccomp_filters"] > proof["proc_status_before"]["Seccomp_filters"]
    assert proof["threads_before_filter"] == 1
    assert proof["inherited_socket_descriptors"] == []
    assert proof["scientific_modules_loaded_before_filter"] == []
    assert proof["host_network_configuration_changed"] is False
    assert proof["default_syscall_action"] == "ALLOW"
    assert proof["network_syscall_action"] == "ERRNO(EPERM)"
    assert {"accept", "accept4",
            "io_uring_setup", "io_uring_enter", "io_uring_register", "pidfd_getfd"} <= set(proof["denied_native_syscalls"])
    assert proof['ip_network_isolated'] is True and proof['all_sockets_denied'] is False
    assert proof['local_ipc_policy'] == 'af_unix_stream_pairs_and_seqpacket_driver_endpoints'
    assert proof['local_ipc_allowed'] is True and proof['external_unix_connections_allowed'] is True
    assert proof['native_ip_socket_creation_denied'] is True
    assert proof['local_ipc_peer_trust_required'] is True and proof['adversarial_unix_ipc_isolated'] is False
    assert proof['domain_filtered_native_syscalls']['socketpair']['allowed_domain'] == 'AF_UNIX'
    assert proof['domain_filtered_native_syscalls']['socket']['allowed_socket_types'] == ['SOCK_SEQPACKET']
    for name in ("AF_INET", "AF_INET6", "AF_UNIX_STREAM_socket", "AF_NETLINK", "AF_PACKET", "AF_VSOCK",
                 "AF_INET_socketpair", "AF_INET6_socketpair", "AF_PACKET_socketpair", "AF_VSOCK_socketpair",
                 "AF_UNIX_DGRAM_socketpair", "AF_UNIX_SEQPACKET_socketpair",
                 "AF_INET_SEQPACKET_socket", "AF_INET6_SEQPACKET_socket", "AF_NETLINK_SEQPACKET_socket",
                 "AF_PACKET_SEQPACKET_socket", "AF_VSOCK_SEQPACKET_socket"):
        value = proof["native_libc_probes_before_target_imports"][name]
        assert value == {"returncode": -1, "errno": errno.EPERM, "denied_by_os": True}
    assert proof['native_libc_probes_before_target_imports']['AF_UNIX_socketpair'] == {
        'returncode': 0, 'errno': 0, 'allowed_by_os': True, 'local_roundtrip_verified': True}
    assert proof['native_libc_probes_before_target_imports']['connect_invalid_fd'] == {
        'returncode': -1, 'errno': errno.EBADF, 'fd_validation_only': True}
    local = proof['native_libc_probes_before_target_imports']['AF_UNIX_SEQPACKET_driver_IPC']
    assert all(local[key] is True for key in ('allowed_by_os', 'bind_verified', 'listen_verified',
                                             'connect_verified', 'setsockopt_verified'))
    assert local['existing_external_peer_contacted'] is False


def test_guard_denies_native_libc_and_does_not_change_parent(tmp_path):
    parent_before = offline_guard.proc_seccomp_status()
    proof_path = tmp_path / "guard.json"
    result = _launch(proof_path, "--smoke-test")
    assert result.returncode == 0, (result.stdout, result.stderr)
    proof = json.loads(proof_path.read_text())
    _assert_native_proof(proof)
    assert proof["status"] == "GUARD_SMOKE_PASSED"
    assert proof["pid"] == proof["observed_child_pid"]
    assert proof["pid"] != proof["parent_pid"]
    assert proof["same_process_filter_reverified"] is True
    assert proof["actual_test_inference_executed"] is False
    assert proof["actual_400_assertions_passed"] is False
    assert proof["guard_smoke_process_wall_seconds"] > 0
    assert "whole_fresh_process_wall_seconds" not in proof
    assert offline_guard.proc_seccomp_status() == parent_before
    # Parent AF_UNIX creation still works; no bind/connect or host contact.
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM):
        pass


def test_scientific_imports_happen_after_guard_and_still_work(tmp_path):
    proof_path = tmp_path / "guard_science.json"
    result = _launch(proof_path, "--smoke-test", "--smoke-import-science")
    assert result.returncode == 0, (result.stdout, result.stderr)
    proof = json.loads(proof_path.read_text())
    _assert_native_proof(proof)
    assert proof["scientific_import_smoke_after_guard"] == {"numpy": True, "torch": True}
    assert proof["actual_400_assertions_passed"] is False
    assert "whole_fresh_process_wall_seconds" not in proof


def test_future_threads_inherit_the_native_network_filter():
    result = _child("""
proof=guard.install_process_network_guard()
import threading
values=[]
def check():
    values.append(guard._native_denial_probes())
worker=threading.Thread(target=check)
worker.start();worker.join()
assert len(values)==1
print(json.dumps({'proof':proof,'thread_probes':values[0]}))
""")
    _assert_native_proof(result["proof"])
    assert result['thread_probes']['AF_UNIX_socketpair']['local_roundtrip_verified'] is True
    assert result['thread_probes']['AF_UNIX_SEQPACKET_driver_IPC']['connect_verified'] is True
    assert all(value['errno'] == errno.EPERM for value in result['thread_probes'].values()
               if value.get('denied_by_os'))


def test_direct_libc_denial_does_not_depend_on_python_socket_audit_hooks():
    result = _child("""
proof=guard.install_process_network_guard()
def no_python_socket(event,args):
    if event.startswith('socket.'):
        raise AssertionError('Python socket path was used')
sys.addaudithook(no_python_socket)
proof.update(guard.verify_guard_still_active(proof))
print(json.dumps(proof))
""")
    _assert_native_proof(result)
    assert result["same_process_filter_reverified"] is True


def test_existing_socket_fds_are_closed_before_installation():
    result = _child("""
import socket,os,errno
descriptors=[socket.socket(family,socket.SOCK_STREAM).detach() for family in (socket.AF_UNIX,socket.AF_INET,socket.AF_INET6)]
proof=guard.install_process_network_guard()
for fd in descriptors:
    try:os.fstat(fd)
    except OSError as error:assert error.errno==errno.EBADF
    else:raise AssertionError('inherited descriptor survived')
print(json.dumps({'proof':proof,'closed':descriptors}))
""")
    _assert_native_proof(result['proof'])
    assert result['proof']['closed_inherited_socket_descriptors'] == result['closed']


def test_allowed_unix_pair_messages_reverify_with_live_local_descriptors():
    result = _child("""
proof=guard.install_process_network_guard()
import socket
left,right=socket.socketpair(socket.AF_UNIX,socket.SOCK_STREAM)
left.sendmsg([b'CUDA-local-IPC'])
assert right.recvmsg(64)[0]==b'CUDA-local-IPC'
proof.update(guard.verify_guard_still_active(proof))
assert set(proof['local_unix_socket_descriptors_after_execution'])=={left.fileno(),right.fileno()}
left.close();right.close()
print(json.dumps(proof))
""")
    _assert_native_proof(result)
    assert result['same_process_filter_reverified'] is True
    assert result['non_unix_socket_descriptors_after_execution'] == []


def test_baseline_required_driver_seqpacket_listener_is_allowed_but_accept_is_not():
    result = _child("""
proof=guard.install_process_network_guard()
import socket,os,errno
listener=socket.socket(socket.AF_UNIX,socket.SOCK_SEQPACKET|socket.SOCK_CLOEXEC)
listener.bind('\\0casmi26-test-driver-'+str(os.getpid()))
listener.listen(1)
client=socket.socket(socket.AF_UNIX,socket.SOCK_SEQPACKET)
client.setsockopt(socket.SOL_SOCKET,socket.SO_PASSCRED,1)
client.connect(listener.getsockname())
try:listener.accept()
except OSError as error:assert error.errno==errno.EPERM
else:raise AssertionError('unobserved accept syscall was broadened')
proof.update(guard.verify_guard_still_active(proof))
assert listener.fileno() in proof['local_unix_socket_descriptors_after_execution']
assert client.fileno() in proof['local_unix_socket_descriptors_after_execution']
listener.close();client.close()
print(json.dumps(proof))
""")
    _assert_native_proof(result)


def test_unix_datagram_pair_cannot_reach_external_abstract_peer():
    # No IP endpoint is used. A domain-only pair rule would allow this local
    # unguarded peer to proxy traffic or exchange external FDs through SCM_RIGHTS.
    address = '\0casmi26-guard-test-' + str(os.getpid())
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as peer:
        peer.bind(address)
        peer.settimeout(.1)
        result = _child("""
proof=guard.install_process_network_guard()
import socket,errno
for flags in (0,socket.SOCK_NONBLOCK,socket.SOCK_CLOEXEC,socket.SOCK_NONBLOCK|socket.SOCK_CLOEXEC):
    try:
        left,right=socket.socketpair(socket.AF_UNIX,socket.SOCK_DGRAM|flags)
    except OSError as error:assert error.errno==errno.EPERM
    else:
        left.sendto(b'unsafe-external-peer',""" + repr(address) + """)
        raise AssertionError('DGRAM pair bypassed external-peer isolation')
for flags in (0,socket.SOCK_NONBLOCK,socket.SOCK_CLOEXEC,socket.SOCK_NONBLOCK|socket.SOCK_CLOEXEC):
    left,right=socket.socketpair(socket.AF_UNIX,socket.SOCK_STREAM|flags)
    left.sendmsg([b'local-only']);assert right.recvmsg(64)[0]==b'local-only'
    left.close();right.close()
print(json.dumps(proof))
""")
        with pytest.raises(socket.timeout): peer.recv(64)
    _assert_native_proof(result)


def test_existing_threads_are_rejected_before_installation():
    result = _child("""
import threading
before=guard.proc_seccomp_status()
stop=threading.Event()
worker=threading.Thread(target=lambda:stop.wait(10))
worker.start()
try:
    try:
        guard.install_process_network_guard()
    except guard.GuardRejected as error:
        print(json.dumps({'error':str(error),'before':before,'after':guard.proc_seccomp_status()}))
    else:
        raise AssertionError('multithreaded caller was accepted')
finally:
    stop.set();worker.join()
""")
    assert "single-threaded child" in result["error"]
    assert result["before"] == result["after"]


def test_preloaded_scientific_modules_are_rejected_before_installation():
    result = _child("""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy
before=guard.proc_seccomp_status()
try:
    guard.install_process_network_guard()
except guard.GuardRejected as error:
    print(json.dumps({'error':str(error),'before':before,'after':guard.proc_seccomp_status()}))
else:
    raise AssertionError('preloaded scientific stack was accepted')
""")
    assert "Scientific modules were imported before" in result["error"]
    assert result["before"] == result["after"]


def test_launcher_closes_socket_fds_inherited_by_its_parent(tmp_path):
    proof_path = tmp_path / "guard.json"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as descriptor:
        result = _launch(proof_path, "--smoke-test", pass_fds=(descriptor.fileno(),))
    assert result.returncode == 0, (result.stdout, result.stderr)
    proof = json.loads(proof_path.read_text())
    assert proof["inherited_socket_descriptors"] == []
    _assert_native_proof(proof)


def test_missing_library_has_clear_failure_and_no_inference_claim(tmp_path):
    proof_path = tmp_path / "guard.json"
    result = _launch(proof_path, "--smoke-test", "--libseccomp", str(tmp_path / "missing.so"))
    assert result.returncode != 0
    proof = json.loads(proof_path.read_text())
    assert proof["error_class"] == "GuardUnavailable"
    assert "libseccomp is unavailable" in proof["guard_error"]
    assert proof["external_guard_verified"] is False
    assert proof["actual_400_assertions_passed"] is False
    assert "whole_fresh_process_wall_seconds" not in proof


def test_failed_actual_invocation_cannot_reuse_a_stale_400_success_proof(tmp_path):
    proof_path = tmp_path / "guard.json"
    proof_path.write_text(json.dumps({"status": "OLD_SUCCESS", "actual_400_assertions_passed": True,
                                     "external_guard_verified": True, "whole_fresh_process_wall_seconds": 7.}))
    result = _launch(proof_path, "--bundle-root", str(tmp_path / "missing_bundle"),
        "--dependency-root", str(tmp_path / "missing_dependencies"),
        "--test-path", str(tmp_path / "actual_test.parquet"), "--output-path", str(tmp_path / "submission.csv"))
    assert result.returncode != 0
    proof = json.loads(proof_path.read_text())
    assert proof["status"] == "GUARD_OR_INFERENCE_FAILED"
    assert proof["actual_test_inference_executed"] is False
    assert proof["actual_400_assertions_passed"] is False
    assert "whole_fresh_process_wall_seconds" not in proof
    assert not (tmp_path / "submission.csv").exists()


def test_guard_reverification_rejects_a_foreign_process_proof():
    result = _child("""
proof=guard.install_process_network_guard()
proof['pid']+=1
try:
    guard.verify_guard_still_active(proof)
except guard.GuardRejected as error:
    print(json.dumps({'error':str(error)}))
else:
    raise AssertionError('foreign process proof was accepted')
""")
    assert "different process" in result["error"]


def test_partial_application_report_never_counts_as_actual_400(tmp_path):
    specification = importlib.util.spec_from_file_location("guard_launcher_test", LAUNCHER)
    launcher = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(launcher)
    output = tmp_path / "submission.csv"
    report = output.with_name("stage3_offline_inference_report.json")
    report.write_text(json.dumps({"status": "STAGE3_OFFLINE_INFERENCE_COMPLETED", "test_molecules": 2,
                                  "submission_validation": {"all_passed": True, "molecules": 2}}))
    with pytest.raises(RuntimeError, match="400-molecule inference checks"):
        launcher._validate_real_result(SimpleNamespace(output_path=output), {}, 0,
                                       {"bundle_manifest_sha256": "x"})
    assert not output.exists()


def test_proof_path_cannot_replace_actual_test_input(tmp_path):
    actual_input = tmp_path / "actual.parquet"
    actual_input.write_bytes(b"preserve actual data")
    result = _launch(actual_input, "--bundle-root", str(tmp_path / "bundle"),
        "--dependency-root", str(tmp_path / "dependencies"), "--test-path", str(actual_input),
        "--output-path", str(tmp_path / "submission.csv"))
    assert result.returncode != 0
    assert actual_input.read_bytes() == b"preserve actual data"


def test_cuda_probe_cannot_be_requested_as_a_fake_actual_inference(tmp_path):
    result = _launch(tmp_path/'cuda.json','--smoke-cuda',
        '--bundle-root',str(tmp_path/'bundle'),'--dependency-root',str(tmp_path/'dependencies'),
        '--test-path',str(tmp_path/'test.parquet'),'--output-path',str(tmp_path/'submission.csv'))
    assert result.returncode != 0
    assert '--smoke-cuda requires --smoke-test' in result.stderr
    assert not (tmp_path/'cuda.json').exists()


def test_cuda_guard_probe_never_falls_back_to_cpu_on_a_cpu_only_runner(tmp_path):
    import torch
    if torch.cuda.is_available():
        pytest.skip('This negative test is specifically for the local CPU runner')
    proof_path=tmp_path/'cuda_probe.json'
    result=_launch(proof_path,'--probe','--smoke-cuda')
    assert result.returncode != 0
    proof=json.loads(proof_path.read_text())
    assert proof['actual_400_assertions_passed'] is False
    assert proof.get('cuda_allocation_and_matmul_verified') is not True
    assert 'whole_fresh_process_wall_seconds' not in proof


@pytest.mark.skipif(os.environ.get('CASMI26_RUN_GUARD_CUDA_SMOKE') != '1',
                    reason='Requires an explicitly selected CUDA runner; never prewarm the child')
def test_actual_cuda_allocation_is_initialized_after_guard_in_fresh_child(tmp_path):
    proof_path = tmp_path / 'actual-cuda-smoke.json'
    result = _launch(proof_path, '--probe', '--smoke-import-science', '--smoke-cuda')
    assert result.returncode == 0, (result.stdout, result.stderr)
    proof = json.loads(proof_path.read_text())
    _assert_native_proof(proof)
    assert proof['cuda_allocation_and_matmul_verified'] is True
    assert proof['actual_400_assertions_passed'] is False
    assert proof['same_process_filter_reverified'] is True
    assert 'whole_fresh_process_wall_seconds' not in proof
