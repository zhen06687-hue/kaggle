"""Execute an AutoDL smoke test with Internet socket creation denied by Linux."""
from __future__ import annotations

import ctypes
import errno
import json
import os
import socket
import subprocess
import sys
from pathlib import Path


class ArgCompare(ctypes.Structure):
    _fields_ = [('arg', ctypes.c_uint), ('op', ctypes.c_int),
                ('datum_a', ctypes.c_uint64), ('datum_b', ctypes.c_uint64)]


def block_internet_sockets():
    seccomp = ctypes.CDLL('libseccomp.so.2')
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_syscall_resolve_name.restype = ctypes.c_int
    seccomp.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int,
                                               ctypes.c_uint, ctypes.POINTER(ArgCompare)]
    seccomp.seccomp_rule_add_array.restype = ctypes.c_int
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_load.restype = ctypes.c_int
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    context = seccomp.seccomp_init(0x7fff0000)
    if not context:
        raise RuntimeError('Unable to initialize the offline smoke filter')
    deny = 0x00050000 | errno.EPERM
    try:
        syscall = seccomp.seccomp_syscall_resolve_name(b'socket')
        if syscall < 0:
            raise RuntimeError('Linux socket syscall unavailable')
        for family in (socket.AF_INET, socket.AF_INET6, socket.AF_PACKET):
            comparison = ArgCompare(0, 4, int(family), 0)
            result = seccomp.seccomp_rule_add_array(context, deny, syscall, 1, ctypes.byref(comparison))
            if result:
                raise OSError(-result, 'Unable to deny Internet sockets')
        uring = seccomp.seccomp_syscall_resolve_name(b'io_uring_setup')
        if uring >= 0:
            result = seccomp.seccomp_rule_add_array(context, deny, uring, 0, None)
            if result:
                raise OSError(-result, 'Unable to apply offline filter to io_uring')
        result = seccomp.seccomp_load(context)
        if result:
            raise OSError(-result, 'Unable to activate offline smoke filter')
    finally:
        seccomp.seccomp_release(context)
    for family in (socket.AF_INET, socket.AF_INET6):
        try:
            opened = socket.socket(family, socket.SOCK_STREAM)
        except PermissionError as error:
            if error.errno != errno.EPERM:
                raise
        else:
            opened.close()
            raise RuntimeError('Offline check failed: Internet socket creation succeeded')


def main(argv):
    if not argv:
        raise SystemExit('Provide the local interpreter and pipeline command')
    interpreter = Path(argv[0])
    if not interpreter.is_absolute() or not interpreter.is_file():
        raise ValueError('An absolute local interpreter is required')
    block_internet_sockets()
    print(json.dumps({'event': 'offline_network_filter_ready', 'ipv4': 'EPERM', 'ipv6': 'EPERM',
                      'scope': 'smoke command and descendants'}), flush=True)
    return subprocess.run(argv, close_fds=True).returncode


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))