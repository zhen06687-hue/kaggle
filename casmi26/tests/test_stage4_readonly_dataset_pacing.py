"""Pacing uses a fake monotonic clock; no real waiting, SDK, or API calls."""
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from src.utils.stage4_readonly_dataset_pacing import ReadonlyListTreePacer, paced_readonly_listtree


class Clock:
    def __init__(self): self.now = 0.; self.waits = []
    def time(self): return self.now
    def sleep(self, duration): self.waits.append(duration); self.now += duration


def pacer_fixture():
    clock = Clock(); audit = []
    return clock, audit, ReadonlyListTreePacer(clock=clock.time, sleeper=clock.sleep, audit=audit.append)


def test_first_70_seconds_followed_by_1p5_seconds_between_real_call_starts():
    clock, audit, pacer = pacer_fixture(); called = []; result = object(); arg = object()
    def original(*args, **kwargs): called.append((clock.now, args, kwargs)); return result
    assert pacer.invoke(original, arg, exact=arg) is result
    assert pacer.invoke(original, arg, exact=arg) is result
    clock.now += .75
    assert pacer.invoke(original, arg, exact=arg) is result
    assert [row[0] for row in called] == [70., 71.5, 73.]
    assert all(row[1] == (arg,) and row[2] == {'exact':arg} for row in called)
    assert clock.waits == [30., 30., 10., 1.5, .75]
    assert pacer.report()['real_rpc_completions'] == 3
    assert pacer.report()['automatic_rpc_retries'] == pacer.report()['cached_or_omitted_reads'] == 0
    assert all(not {'request','url','headers','detail'} & set(row) for row in audit)


def test_rpc_failure_is_not_retried_and_original_exception_is_rethrown():
    clock, audit, pacer = pacer_fixture(); calls = []; original_error = RuntimeError('FAKE sensitive text never audited')
    def original(): calls.append(clock.now); raise original_error
    with pytest.raises(RuntimeError) as caught: pacer.invoke(original)
    assert caught.value is original_error and calls == [70.]
    with pytest.raises(RuntimeError): pacer.invoke(original)
    assert calls == [70.,71.5] and pacer.report()['real_rpc_failures'] == 2
    assert not any('sensitive' in str(row) for row in audit)


def test_variable_audit_io_duration_never_shortens_actual_rpc_start_gap():
    clock = Clock(); calls = []; audit_calls = []
    def audit(row):
        audit_calls.append(row)
        if len(audit_calls) == 1: clock.now += 1.
    pacer = ReadonlyListTreePacer(clock=clock.time,sleeper=clock.sleep,audit=audit)
    def actual(): calls.append(clock.now)
    pacer.invoke(actual); pacer.invoke(actual); pacer.invoke(actual)
    assert calls == [70.,71.5,73.] and all(b-a>=1.5 for a,b in zip(calls,calls[1:]))


def test_pacing_survives_multiple_client_contexts_and_restores_class_slots():
    clock, audit, pacer = pacer_fixture(); services = []; args_seen = []; response = object()
    class Service:
        def list_tree_dataset_files(self, request): args_seen.append((clock.now, request)); return response
        def get_dataset(self, request): return ('unmodified', request)
    class Backend:
        @contextmanager
        def _native_client(self):
            service = Service(); services.append(service)
            yield SimpleNamespace(datasets=SimpleNamespace(dataset_api_client=service))
    backend = Backend(); before = dict(vars(backend)); request = object()
    with paced_readonly_listtree(backend, pacer):
        for _ in range(2):
            with backend._native_client() as client:
                service = client.datasets.dataset_api_client
                assert service.get_dataset(request) == ('unmodified', request)
                assert service.list_tree_dataset_files(request) is response
            assert 'list_tree_dataset_files' not in vars(service)
    assert vars(backend) == before and [at for at, req in args_seen] == [70.,71.5]


@pytest.mark.parametrize('failure', ['body','rpc','enter','exit'])
def test_all_exception_paths_restore_original_instance_method_slots(failure):
    clock, audit, pacer = pacer_fixture(); error = RuntimeError('FAKE_ERROR'); service = SimpleNamespace()
    def tree(*args,**kwargs):
        if failure == 'rpc': raise error
        return 123
    service.list_tree_dataset_files = tree
    @contextmanager
    def factory():
        if failure == 'enter': raise error
        try: yield SimpleNamespace(datasets=SimpleNamespace(dataset_api_client=service))
        finally:
            if failure == 'exit': raise error
    backend = SimpleNamespace(_native_client=factory); before = dict(vars(backend))
    with pytest.raises(RuntimeError) as caught:
        with paced_readonly_listtree(backend,pacer):
            with backend._native_client() as client:
                client.datasets.dataset_api_client.list_tree_dataset_files()
                if failure == 'body': raise error
    assert caught.value is error and vars(backend) == before
    assert service.list_tree_dataset_files is tree


@pytest.mark.parametrize('interval,cooling', [(1.49,70), (True,70), (float('nan'),70),
    (1.5,69.9), (1.5,True), (1.5,float('inf'))])
def test_no_configuration_can_silently_shorten_authorized_pacing(interval,cooling):
    with pytest.raises(RuntimeError): ReadonlyListTreePacer(minimum_interval_seconds=interval,initial_cooling_seconds=cooling)
