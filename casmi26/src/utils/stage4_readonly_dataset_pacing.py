"""Transparent pacing of real read-only Dataset ListTree RPCs.

Parameters, returned objects, and exceptions are unchanged. No request is
retried, omitted, cached, or redirected. Other RPCs are never paced here.
"""
from contextlib import contextmanager
import math
import threading
import time


def require(ok, category):
    if not ok:
        raise RuntimeError(category)


class ReadonlyListTreePacer:
    def __init__(self, *, minimum_interval_seconds=1.5, initial_cooling_seconds=70.,
                 clock=time.monotonic, sleeper=time.sleep, audit=None):
        require(type(minimum_interval_seconds) in (int, float) and math.isfinite(minimum_interval_seconds)
            and minimum_interval_seconds >= 1.5, 'at_least_1p5_seconds_between_real_listtree_starts_required')
        require(type(initial_cooling_seconds) in (int, float) and math.isfinite(initial_cooling_seconds)
            and initial_cooling_seconds >= 70., 'at_least_70_seconds_initial_cooling_required')
        self.interval = float(minimum_interval_seconds)
        self.cooling = float(initial_cooling_seconds)
        self.clock = clock
        self.sleeper = sleeper
        self.audit = audit or (lambda record: None)
        self.created = clock()
        self.last_started = None
        self.started = self.completed = self.failed = 0
        self.total_wait_seconds = 0.
        self.lock = threading.RLock()

    def invoke(self, original, *args, **kwargs):
        # One shared pacer spans all short-lived native-client contexts.
        with self.lock:
            before = self.clock()
            deadline = before + self.cooling if self.last_started is None else self.last_started + self.interval
            while self.clock() < deadline:
                self.sleeper(min(30., deadline - self.clock()))
            started = self.clock()
            waited = max(0., started - before)
            self.last_started = started
            self.started += 1
            self.total_wait_seconds += waited
            sequence = self.started
            start_record = {'event': 'REAL_READONLY_LISTTREE_START', 'sequence': sequence,
                'monotonic_elapsed_seconds': started - self.created, 'wait_seconds': waited,
                'request_retried': False, 'arguments_transformed': False}
            try:
                # No audit I/O occurs between this actual start and the real
                # method. Audit fsync latency must not shorten the next gap.
                self.last_started = self.clock()
                start_record['monotonic_elapsed_seconds'] = self.last_started - self.created
                result = original(*args, **kwargs)
            except BaseException as error:
                self.failed += 1
                self.audit(start_record)
                self.audit({'event': 'REAL_READONLY_LISTTREE_FAILED', 'sequence': sequence,
                    'error_class': type(error).__name__, 'request_retried': False})
                raise
            self.completed += 1
            self.audit(start_record)
            self.audit({'event': 'REAL_READONLY_LISTTREE_RETURNED', 'sequence': sequence,
                'monotonic_elapsed_seconds': self.clock() - self.created, 'return_value_transformed': False})
            return result

    def report(self):
        return {'policy': 'real_listtree_readonly_pacing_v1', 'minimum_start_interval_seconds': self.interval,
            'initial_cooling_seconds': self.cooling, 'real_rpc_starts': self.started,
            'real_rpc_completions': self.completed, 'real_rpc_failures': self.failed,
            'total_wait_seconds': self.total_wait_seconds, 'automatic_rpc_retries': 0,
            'cached_or_omitted_reads': 0, 'other_endpoints_modified': False}


@contextmanager
def paced_readonly_listtree(backend, pacer):
    """Wrap this backend instance, restoring exact method slots on every exit."""
    require(isinstance(pacer, ReadonlyListTreePacer), 'explicit_readonly_listtree_pacer_required')
    require(not getattr(backend, '_stage4_readonly_listtree_pacer_active', False), 'nested_pacing_wrapper_forbidden')
    original_factory = backend._native_client
    had_factory_slot = '_native_client' in vars(backend)
    factory_slot = vars(backend).get('_native_client')
    had_active_slot = '_stage4_readonly_listtree_pacer_active' in vars(backend)
    active_slot = vars(backend).get('_stage4_readonly_listtree_pacer_active')

    @contextmanager
    def native_client():
        with original_factory() as client:
            # Official kagglesdk KaggleClient.Datasets constructs and retains
            # this DatasetApiClient instance; assert stable identity explicitly.
            service = client.datasets.dataset_api_client
            require(client.datasets.dataset_api_client is service, 'stable_native_dataset_api_instance_required')
            original = service.list_tree_dataset_files
            had_slot = 'list_tree_dataset_files' in vars(service)
            slot = vars(service).get('list_tree_dataset_files')
            def list_tree(*args, **kwargs):
                return pacer.invoke(original, *args, **kwargs)
            service.list_tree_dataset_files = list_tree
            try:
                yield client
            finally:
                if had_slot:
                    service.list_tree_dataset_files = slot
                else:
                    del service.list_tree_dataset_files

    backend._native_client = native_client
    backend._stage4_readonly_listtree_pacer_active = True
    try:
        yield pacer
    finally:
        if had_factory_slot:
            backend._native_client = factory_slot
        else:
            del backend._native_client
        if had_active_slot:
            backend._stage4_readonly_listtree_pacer_active = active_slot
        else:
            del backend._stage4_readonly_listtree_pacer_active
