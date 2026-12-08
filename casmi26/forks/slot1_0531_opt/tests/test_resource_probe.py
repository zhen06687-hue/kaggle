"""Injected readers test resource accounting; no real GPU success is claimed."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("_stage6b_resource_probe_test", ROOT / "resource_probe.py")
m = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = m
SPEC.loader.exec_module(m)


class Clock:
    def __init__(self, value=100.0):
        self.value = value

    def __call__(self):
        return self.value


def gpu(used0=100, used1=200, *, backend="fixture_whole_device"):
    return {"backend": backend, "devices": [
        {"index": 0, "name": "Fixture T4", "used_bytes": used0, "total_bytes": 1000},
        {"index": 1, "name": "Fixture T4", "used_bytes": used1, "total_bytes": 1000},
    ]}


def memory(main=40, child=70, cgroup=150):
    return {"self_ru_maxrss_bytes": main, "children_ru_maxrss_bytes": child,
        "cgroup_peak_bytes": cgroup, "cgroup_source": "/fixture/memory.peak" if cgroup is not None else None,
        "error_categories": []}


def test_import_and_constructor_do_not_start_sampler_or_query_readers(monkeypatch):
    calls = []
    monitor = m.ResourceMonitor(gpu_reader=lambda: calls.append("GPU"),
        memory_reader=lambda: calls.append("memory"), clock=Clock())
    assert calls == [] and monitor.thread is None
    report = monitor.snapshot()
    assert report["status"] == "RESOURCE_MONITOR_NOT_STARTED"
    assert report["gpus"] == [] and report["sample_count"] == 0
    assert report["memory"]["cgroup_peak_bytes"] is None
    assert calls == []


def test_sampling_records_whole_device_peaks_and_exact_scopes_without_summing_rss():
    clock, current = Clock(), {"gpu": gpu(), "memory": memory()}
    monitor = m.start_resource_monitor(99.5, 2, clock=clock,
        gpu_reader=lambda: current["gpu"], memory_reader=lambda: current["memory"])
    try:
        clock.value += 2
        current.update(gpu=gpu(800, 300), memory=memory(50, 65, 170))
        assert monitor.sample_once()
        clock.value += 2
        current.update(gpu=gpu(200, 900), memory=memory(45, 100, 190))
        assert monitor.sample_once()
        report = monitor.snapshot()
        assert [r["sampled_peak_used_bytes"] for r in report["gpus"]] == [800, 900]
        assert [r["sample_count"] for r in report["gpus"]] == [3, 3]
        assert report["memory"]["self_ru_maxrss_bytes"] == 50
        assert report["memory"]["children_ru_maxrss_bytes"] == 100
        assert report["memory"]["cgroup_peak_bytes"] == 190
        assert not report["memory"]["main_and_child_rss_added_as_total"]
        assert not report["memory"]["cgroup_peak_is_rss"]
        assert "descendants_and_file_cache" in report["memory"]["cgroup_peak_scope"]
        assert report["gpu_memory_scope"] == "whole_device_all_processes"
        assert report["sampled_not_continuous_peak"] and not report["continuous_hard_device_peak_verified"]
        assert report["coverage_start_gap_seconds"] == .5
        assert report["maximum_observed_sample_gap_seconds"] == 2
        assert report["first_sample_monotonic"] == 100
        assert report["last_sample_monotonic"] == 104
    finally:
        stopped = monitor.stop()
    assert stopped["monitor_thread_stopped"]
    assert stopped["status"] == "RESOURCE_MONITOR_STOPPED"


def test_sampling_is_throttled_and_snapshot_has_no_read_side_effects():
    clock, calls = Clock(), []
    monitor = m.start_resource_monitor(interval_seconds=2, clock=clock,
        gpu_reader=lambda: (calls.append(clock()) or gpu()), memory_reader=memory)
    try:
        assert calls == [100]
        for value in (100.1, 100.5, 101, 101.9):
            clock.value = value
            assert not monitor.sample_once()
            monitor.snapshot()
        assert calls == [100]
        clock.value = 102
        assert monitor.sample_once()
        assert calls == [100, 102]
    finally:
        monitor.stop()


@pytest.mark.parametrize("value", [.05, .5, 0, -1, float("nan"), float("inf"), True])
def test_polling_below_one_second_or_invalid_intervals_is_refused(value):
    with pytest.raises(ValueError, match="at least one second"):
        m.ResourceMonitor(interval_seconds=value)


def test_gpu_failure_remains_missing_evidence_not_fake_zero():
    clock = Clock()
    def unavailable():
        raise m.GpuSampleUnavailable(["fixture:Unavailable"])
    monitor = m.start_resource_monitor(clock=clock, gpu_reader=unavailable,
        memory_reader=lambda: memory(cgroup=None))
    try:
        report = monitor.snapshot()
        assert report["gpus"] == [] and report["successful_gpu_samples"] == 0
        assert report["failed_gpu_samples"] == 1
        assert report["memory"]["cgroup_peak_bytes"] is None
        assert not report["memory"]["cgroup_peak_available"]
        assert report["error_categories"]["gpu_backend:fixture:Unavailable"] == 1
    finally:
        monitor.stop()


def test_gpu_roster_or_memory_counter_changes_do_not_become_trusted_peaks():
    clock, current = Clock(), {"gpu": gpu()}
    monitor = m.start_resource_monitor(clock=clock, gpu_reader=lambda: current["gpu"], memory_reader=memory)
    try:
        clock.value += 2
        current["gpu"] = {"backend": "fixture", "devices": [gpu()["devices"][0]]}
        monitor.sample_once()
        report = monitor.snapshot()
        assert report["failed_gpu_samples"] == 1
        assert [r["sample_count"] for r in report["gpus"]] == [1, 1]
        clock.value += 2
        current["gpu"] = gpu(1001, 200)
        monitor.sample_once()
        report = monitor.snapshot()
        assert report["failed_gpu_samples"] == 2
        assert [r["sampled_peak_used_bytes"] for r in report["gpus"]] == [100, 200]
    finally:
        current["gpu"] = gpu()
        monitor.stop()


def test_stop_collects_final_boundary_and_is_idempotent():
    clock, current = Clock(), {"gpu": gpu()}
    monitor = m.start_resource_monitor(95, clock=clock, gpu_reader=lambda: current["gpu"], memory_reader=memory)
    clock.value = 106
    current["gpu"] = gpu(900, 700)
    report = monitor.stop()
    assert report["sampling_finished_monotonic"] == 106
    assert report["elapsed_run_seconds"] == 11
    assert report["last_sample_to_finish_gap_seconds"] == 0
    assert report["gpus"][0]["sampled_peak_used_bytes"] == 900
    assert monitor.stop() == report
    assert not monitor.sample_once()
    with pytest.raises(RuntimeError, match="started once"):
        monitor.start()


def test_nvidia_smi_is_read_only_bounded_and_converts_mib(monkeypatch):
    seen = []
    def run(args, **kwargs):
        seen.append((args, kwargs))
        return SimpleNamespace(stdout="0, Tesla T4, 1500, 15360\n1, Tesla T4, 4000, 15360\n")
    monkeypatch.setattr(m.subprocess, "run", run)
    sample = m._normalise_gpu_sample(m._NvidiaSmiReader(2)())
    assert sample["devices"][0]["used_bytes"] == 1500 * 1024**2
    assert seen[0][0][0] == "nvidia-smi"
    assert seen[0][1]["timeout"] < 2
    assert seen[0][1]["capture_output"] and seen[0][1]["check"]
    assert not any("reset" in arg or "kill" in arg for arg in seen[0][0])


def test_nvidia_smi_na_counters_are_not_coerced_to_zero(monkeypatch):
    monkeypatch.setattr(m.subprocess, "run", lambda *_a, **_k: SimpleNamespace(stdout="0, Tesla T4, N/A, 15360\n"))
    with pytest.raises(ValueError):
        m._NvidiaSmiReader(2)()


def test_automatic_backend_fallback_preserves_failures_and_retries_transient_smi(monkeypatch):
    class Failed:
        def __init__(self):
            raise OSError("fixture only")
    attempts = []
    class Smi:
        backend = "nvidia_smi"
        def __init__(self, interval):
            assert interval == 2
        def __call__(self):
            attempts.append(1)
            if len(attempts) == 1:
                raise TimeoutError("fixture only")
            return gpu(10, 20, backend=self.backend)
        def close(self):
            pass
    monkeypatch.setattr(m, "_PynvmlReader", type("NoPynvml", (), {"backend":"pynvml", "__new__":lambda *_: Failed()}))
    monkeypatch.setattr(m, "_CtypesNvmlReader", type("NoCtypes", (), {"backend":"ctypes_nvml", "__new__":lambda *_: Failed()}))
    monkeypatch.setattr(m, "_NvidiaSmiReader", Smi)
    reader = m._AutomaticGpuReader(2)
    with pytest.raises(m.GpuSampleUnavailable) as caught:
        reader()
    assert len(caught.value.categories) == 3
    result = reader()
    assert result["backend"] == "nvidia_smi" and len(attempts) == 2


def test_memory_reader_distinguishes_cgroup_cache_accounting_and_process_rss(monkeypatch):
    original = m.Path.read_text
    def read_text(path, *args, **kwargs):
        if str(path) == "/proc/self/cgroup":
            return "0::/fixture\n"
        if str(path) == "/sys/fs/cgroup/fixture/memory.peak":
            return "123456\n"
        raise OSError("fixture unavailable")
    monkeypatch.setattr(m.Path, "read_text", read_text)
    monkeypatch.setattr(m.resource, "getrusage", lambda who: SimpleNamespace(ru_maxrss=10 if who == m.resource.RUSAGE_SELF else 20))
    actual = m.read_memory_observation()
    assert actual["self_ru_maxrss_bytes"] == 10 * 1024
    assert actual["children_ru_maxrss_bytes"] == 20 * 1024
    assert actual["cgroup_peak_bytes"] == 123456
    assert actual["cgroup_source"] == "/sys/fs/cgroup/fixture/memory.peak"
