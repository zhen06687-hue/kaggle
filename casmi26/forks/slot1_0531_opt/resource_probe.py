"""Low-frequency whole-device/container resource observations for Stage6B.

Import is inert.  Only ``start_resource_monitor`` creates a daemon thread or
reads NVML/nvidia-smi. GPU peaks are sampled, not continuous hard maxima, and
include allocations by other processes on the observed devices. Cgroup peaks
include file cache and descendants; process/child ru_maxrss are separate values
and are never added together as a claim of simultaneous total RSS.
"""
from __future__ import annotations

import csv
import ctypes
import importlib
import io
import math
from pathlib import Path
import resource
import subprocess
import threading
import time


FORMAT = "casmi26-stage6b-resource-monitor-v1"
GPU_SCOPE = "whole_device_all_processes"


class GpuSampleUnavailable(RuntimeError):
    def __init__(self, categories):
        self.categories = tuple(categories)
        super().__init__("whole_device_gpu_sample_unavailable")


def _valid_integer(value, *, positive=False):
    return type(value) is int and value >= (1 if positive else 0)


def _normalise_gpu_sample(value):
    if not isinstance(value, dict) or not isinstance(value.get("backend"), str):
        raise ValueError("GPU reader requires an actual named backend")
    devices, seen = [], set()
    for row in value.get("devices", []):
        if not isinstance(row, dict):
            raise ValueError("GPU sample row must be concrete")
        index, used, total = row.get("index"), row.get("used_bytes"), row.get("total_bytes")
        name = row.get("name")
        if (not _valid_integer(index) or index in seen or not _valid_integer(used)
                or not _valid_integer(total, positive=True) or used > total
                or not isinstance(name, str) or not name.strip() or len(name) > 200):
            raise ValueError("GPU sample identity or memory counters are invalid")
        seen.add(index)
        devices.append({"index": index, "name": name.strip(), "used_bytes": used, "total_bytes": total})
    if not devices:
        raise ValueError("No whole-device GPU observations were returned")
    return {"backend": value["backend"], "devices": sorted(devices, key=lambda row: row["index"])}


class _PynvmlReader:
    backend = "pynvml"

    def __init__(self):
        self.module = importlib.import_module("pynvml")
        self.module.nvmlInit()

    def __call__(self):
        rows = []
        for index in range(self.module.nvmlDeviceGetCount()):
            handle = self.module.nvmlDeviceGetHandleByIndex(index)
            name = self.module.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf8", errors="replace")
            info = self.module.nvmlDeviceGetMemoryInfo(handle)
            rows.append({"index": index, "name": name, "used_bytes": int(info.used), "total_bytes": int(info.total)})
        return {"backend": self.backend, "devices": rows}

    def close(self):
        self.module.nvmlShutdown()


class _MemoryInfo(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _CtypesNvmlReader:
    backend = "ctypes_nvml"

    def __init__(self):
        self.library = ctypes.CDLL("libnvidia-ml.so.1")
        self.initialise = getattr(self.library, "nvmlInit_v2", None) or self.library.nvmlInit
        self.count = getattr(self.library, "nvmlDeviceGetCount_v2", None) or self.library.nvmlDeviceGetCount
        self.handle = getattr(self.library, "nvmlDeviceGetHandleByIndex_v2", None) or self.library.nvmlDeviceGetHandleByIndex
        self.count.argtypes = [ctypes.POINTER(ctypes.c_uint)]
        self.handle.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
        self.library.nvmlDeviceGetMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_MemoryInfo)]
        self.library.nvmlDeviceGetName.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
        self._check(self.initialise())

    @staticmethod
    def _check(status):
        if status != 0:
            raise RuntimeError("NVML_call_failed")

    def __call__(self):
        count = ctypes.c_uint()
        self._check(self.count(ctypes.byref(count)))
        rows = []
        for index in range(count.value):
            handle = ctypes.c_void_p()
            self._check(self.handle(index, ctypes.byref(handle)))
            name = ctypes.create_string_buffer(200)
            self._check(self.library.nvmlDeviceGetName(handle, ctypes.cast(name, ctypes.c_void_p), len(name)))
            info = _MemoryInfo()
            self._check(self.library.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(info)))
            rows.append({"index": index, "name": name.value.decode("utf8", errors="replace"),
                "used_bytes": int(info.used), "total_bytes": int(info.total)})
        return {"backend": self.backend, "devices": rows}

    def close(self):
        self._check(self.library.nvmlShutdown())


class _NvidiaSmiReader:
    backend = "nvidia_smi"

    def __init__(self, interval_seconds):
        self.timeout_seconds = min(1.0, interval_seconds / 2)

    def __call__(self):
        result = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total",
            "--format=csv,noheader,nounits"], capture_output=True, text=True,
            timeout=self.timeout_seconds, check=True)
        rows = []
        for fields in csv.reader(io.StringIO(result.stdout)):
            if len(fields) != 4:
                raise ValueError("Unexpected_nvidia_smi_memory_fields")
            index, name, used, total = [part.strip() for part in fields]
            used, total = float(used), float(total)
            if not math.isfinite(used) or not math.isfinite(total):
                raise ValueError("Unavailable_nvidia_smi_memory_counter")
            rows.append({"index": int(index), "name": name,
                "used_bytes": int(used * 1024**2), "total_bytes": int(total * 1024**2)})
        return {"backend": self.backend, "devices": rows}

    def close(self):
        pass


class _AutomaticGpuReader:
    """Try real native readers in order; keep errors as safe class categories."""
    def __init__(self, interval_seconds):
        self.factories = iter(((_PynvmlReader.backend, _PynvmlReader),
            (_CtypesNvmlReader.backend, _CtypesNvmlReader),
            (_NvidiaSmiReader.backend, lambda: _NvidiaSmiReader(interval_seconds))))
        self.reader = None
        self.errors = {}
        self.exhausted = False
        self.interval_seconds = interval_seconds

    def __call__(self):
        attempt_errors = []
        if self.exhausted and self.reader is None:
            self.reader = _NvidiaSmiReader(self.interval_seconds)
        while True:
            if self.reader is None:
                try:
                    name, factory = next(self.factories)
                except StopIteration:
                    self.exhausted = True
                    raise GpuSampleUnavailable(attempt_errors or ["no_gpu_backend_available"]) from None
                try:
                    self.reader = factory()
                except Exception as error:
                    category = name + ":" + type(error).__name__
                    self.errors[category] = self.errors.get(category, 0) + 1
                    attempt_errors.append(category)
                    continue
            try:
                return _normalise_gpu_sample(self.reader())
            except Exception as error:
                category = getattr(self.reader, "backend", "GPU_reader") + ":" + type(error).__name__
                self.errors[category] = self.errors.get(category, 0) + 1
                attempt_errors.append(category)
                try:
                    self.reader.close()
                except Exception:
                    pass
                self.reader = None
                if self.exhausted:
                    raise GpuSampleUnavailable(attempt_errors) from None

    def close(self):
        if self.reader is not None:
            self.reader.close()


def read_memory_observation():
    """Kernel accounting observations, with explicit non-RSS cgroup semantics."""
    result = {"self_ru_maxrss_bytes": None, "children_ru_maxrss_bytes": None,
        "cgroup_peak_bytes": None, "cgroup_source": None, "error_categories": []}
    for role, who in (("self", resource.RUSAGE_SELF), ("children", resource.RUSAGE_CHILDREN)):
        try:
            result[role + "_ru_maxrss_bytes"] = int(resource.getrusage(who).ru_maxrss) * 1024
        except (OSError, ValueError) as error:
            result["error_categories"].append(role + "_ru_maxrss:" + type(error).__name__)
    candidates = []
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            hierarchy, controllers, relative = line.split(":", 2)
            pieces = Path(relative).parts
            if ".." in pieces:
                continue
            if hierarchy == "0" and not controllers:
                candidates.append(Path("/sys/fs/cgroup") / relative.lstrip("/") / "memory.peak")
            elif "memory" in controllers.split(","):
                candidates.append(Path("/sys/fs/cgroup/memory") / relative.lstrip("/") / "memory.max_usage_in_bytes")
    except (OSError, ValueError):
        pass
    candidates.extend((Path("/sys/fs/cgroup/memory.peak"), Path("/sys/fs/cgroup/memory/memory.max_usage_in_bytes")))
    for path in dict.fromkeys(candidates):
        try:
            value = int(path.read_text().strip())
            if value > 0:
                result.update(cgroup_peak_bytes=value, cgroup_source=str(path))
                break
        except (OSError, ValueError):
            continue
    if result["cgroup_peak_bytes"] is None:
        result["error_categories"].append("cgroup_memory_peak_unavailable")
    return result


class ResourceMonitor:
    """Explicit-start, throttled sampler; injected readers are for local tests."""
    def __init__(self, started_monotonic=None, interval_seconds=2.0, *, gpu_reader=None,
                 memory_reader=None, clock=None):
        if (type(interval_seconds) not in (int, float) or not math.isfinite(interval_seconds)
                or interval_seconds < 1.0):
            raise ValueError("Resource sampling interval must be finite and at least one second")
        self.clock = clock or time.monotonic
        now = float(self.clock())
        started = now if started_monotonic is None else float(started_monotonic)
        if not math.isfinite(started) or started > now:
            raise ValueError("A real earlier Notebook monotonic start is required")
        self.run_started = started
        self.interval = float(interval_seconds)
        self.gpu_reader = gpu_reader
        self.memory_reader = memory_reader or read_memory_observation
        self.stop_event = threading.Event()
        self.state_lock = threading.RLock()
        self.sample_lock = threading.Lock()
        self.thread = None
        self.started = self.stopped = False
        self.sampling_started = self.sampling_finished = None
        self.sample_times = []
        self.devices = {}
        self.gpu_successes = self.gpu_failures = self.memory_successes = self.memory_failures = 0
        self.memory = {"self_ru_maxrss_bytes": None, "children_ru_maxrss_bytes": None,
            "cgroup_peak_bytes": None, "cgroup_source": None}
        self.error_counts = {}

    def _error(self, category):
        self.error_counts[category] = self.error_counts.get(category, 0) + 1

    def sample_once(self, *, force=False):
        with self.sample_lock:
            timestamp = float(self.clock())
            with self.state_lock:
                if not self.started or self.stopped:
                    return False
                if self.sample_times and not force and timestamp - self.sample_times[-1] < self.interval:
                    return False
                self.sample_times.append(timestamp)
            try:
                observation = _normalise_gpu_sample(self.gpu_reader())
                with self.state_lock:
                    incoming = {row["index"] for row in observation["devices"]}
                    if self.devices and incoming != set(self.devices):
                        raise ValueError("GPU_device_roster_changed")
                    for row in observation["devices"]:
                        previous = self.devices.get(row["index"])
                        if previous is not None and (previous["name"] != row["name"] or previous["total_bytes"] != row["total_bytes"]):
                            raise ValueError("GPU_device_identity_changed")
                    for row in observation["devices"]:
                        record = self.devices.setdefault(row["index"], {"index": row["index"],
                            "name": row["name"], "total_bytes": row["total_bytes"],
                            "sampled_peak_used_bytes": None, "sample_count": 0, "backends": [],
                            "observation_resolution_bytes": 1})
                        record["sampled_peak_used_bytes"] = max(record["sampled_peak_used_bytes"] or 0, row["used_bytes"])
                        record["sample_count"] += 1
                        if observation["backend"] not in record["backends"]:
                            record["backends"].append(observation["backend"])
                        if observation["backend"] == "nvidia_smi":
                            record["observation_resolution_bytes"] = 1024**2
                    self.gpu_successes += 1
            except Exception as error:
                with self.state_lock:
                    self.gpu_failures += 1
                    self._error("gpu_sample:" + type(error).__name__)
                    for category in getattr(error, "categories", ()):
                        self._error("gpu_backend:" + category)
            try:
                observation = self.memory_reader()
                if not isinstance(observation, dict):
                    raise ValueError("Memory_sample_schema_invalid")
                if all(observation.get(name) is None for name in ("self_ru_maxrss_bytes", "children_ru_maxrss_bytes", "cgroup_peak_bytes")):
                    raise ValueError("No_memory_measurements_available")
                with self.state_lock:
                    for name in ("self_ru_maxrss_bytes", "children_ru_maxrss_bytes", "cgroup_peak_bytes"):
                        value = observation.get(name)
                        if value is not None:
                            if not _valid_integer(value):
                                raise ValueError("Memory_sample_counter_invalid")
                            self.memory[name] = max(self.memory[name] or 0, value)
                    if observation.get("cgroup_source"):
                        self.memory["cgroup_source"] = str(observation["cgroup_source"])
                    for category in observation.get("error_categories", []):
                        self._error("memory_reader:" + str(category))
                    self.memory_successes += 1
            except Exception as error:
                with self.state_lock:
                    self.memory_failures += 1
                    self._error("memory_sample:" + type(error).__name__)
            return True

    def _run(self):
        while not self.stop_event.wait(self.interval):
            self.sample_once()

    def start(self):
        with self.state_lock:
            if self.started:
                raise RuntimeError("Resource monitor can only be started once")
            self.started = True
            self.sampling_started = float(self.clock())
            if self.gpu_reader is None:
                self.gpu_reader = _AutomaticGpuReader(self.interval)
        self.sample_once(force=True)
        self.thread = threading.Thread(target=self._run, name="stage6b_resource_sampler", daemon=True)
        self.thread.start()
        return self

    def snapshot(self):
        """Return recorded evidence only; never sample as a snapshot side effect."""
        with self.state_lock:
            now = self.sampling_finished if self.sampling_finished is not None else float(self.clock())
            gaps = [b - a for a, b in zip(self.sample_times, self.sample_times[1:])]
            memory = dict(self.memory)
            memory.update({"self_ru_maxrss_scope": "main_process_kernel_high_water_rss",
                "children_ru_maxrss_scope": "maximum_ru_maxrss_of_waited_for_children_not_sum_or_simultaneous_total",
                "main_and_child_rss_added_as_total": False,
                "cgroup_peak_scope": "kernel_cgroup_memory_accounting_including_descendants_and_file_cache",
                "cgroup_peak_is_rss": False,
                "cgroup_peak_available": memory["cgroup_peak_bytes"] is not None})
            status = "RESOURCE_MONITOR_STOPPED" if self.stopped else "RESOURCE_MONITOR_RUNNING" if self.started else "RESOURCE_MONITOR_NOT_STARTED"
            return {"format": FORMAT, "status": status,
                "run_started_monotonic": self.run_started, "sampling_started_monotonic": self.sampling_started,
                "sampling_finished_monotonic": self.sampling_finished,
                "elapsed_run_seconds": now - self.run_started,
                "sampling_elapsed_seconds": now - self.sampling_started if self.sampling_started is not None else None,
                "coverage_start_gap_seconds": self.sampling_started - self.run_started if self.sampling_started is not None else None,
                "interval_seconds": self.interval, "sample_count": len(self.sample_times),
                "successful_gpu_samples": self.gpu_successes, "failed_gpu_samples": self.gpu_failures,
                "successful_memory_samples": self.memory_successes, "failed_memory_samples": self.memory_failures,
                "maximum_observed_sample_gap_seconds": max(gaps) if gaps else None,
                "first_sample_monotonic": self.sample_times[0] if self.sample_times else None,
                "last_sample_monotonic": self.sample_times[-1] if self.sample_times else None,
                "last_sample_to_finish_gap_seconds": (now - self.sample_times[-1]) if self.sample_times else None,
                "gpu_memory_scope": GPU_SCOPE, "sampled_not_continuous_peak": True,
                "continuous_hard_device_peak_verified": False,
                "gpus": [dict(self.devices[index], backends=list(self.devices[index]["backends"])) for index in sorted(self.devices)],
                "memory": memory, "error_categories": dict(self.error_counts),
                "gpu_backend_attempt_error_counts": dict(getattr(self.gpu_reader, "errors", {})),
                "monitor_thread_stopped": self.thread is not None and not self.thread.is_alive()}

    def stop(self):
        """Stop the worker, then sample the final boundary if it really stopped."""
        if not self.started:
            raise RuntimeError("Resource monitor has not started")
        if self.stopped:
            return self.snapshot()
        self.stop_event.set()
        self.thread.join(timeout=max(2.0, min(5.0, self.interval + 1.0)))
        if self.thread.is_alive():
            with self.state_lock:
                self._error("monitor_thread_did_not_stop")
            return self.snapshot()
        self.sample_once(force=True)
        with self.state_lock:
            self.stopped = True
            self.sampling_finished = float(self.clock())
        try:
            close = getattr(self.gpu_reader, "close", None)
            if close is not None:
                close()
        except Exception as error:
            with self.state_lock:
                self._error("gpu_reader_close:" + type(error).__name__)
        return self.snapshot()


def start_resource_monitor(started_monotonic=None, interval_seconds=2.0, **test_readers):
    """Explicitly start low-frequency sampling; no Torch wheels are installed."""
    return ResourceMonitor(started_monotonic, interval_seconds, **test_readers).start()
