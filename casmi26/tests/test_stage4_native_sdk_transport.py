"""Native SDK method transport regression; all HTTP/auth paths stay offline."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import timedelta
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import requests


# Import only generated/native SDK modules. Importing kaggle.api authenticates.
SDK = pytest.importorskip("kagglesdk", reason="Run with the pinned native Kaggle SDK site on PYTHONPATH")
from kagglesdk.kaggle_client import KaggleClient
from kagglesdk.kaggle_env import KaggleEnv
from kagglesdk.kaggle_http_client import KaggleHttpClient
from kagglesdk.kernels.types.kernels_api_service import (
    ApiGetAcceleratorQuotaStatisticsRequest, ApiGetAcceleratorQuotaStatisticsResponse)


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/publish_stage4_kaggle.py"
_spec = importlib.util.spec_from_file_location("stage4_native_sdk_transport_publisher", SCRIPT)
P = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = P
_spec.loader.exec_module(P)


def response(status=200, body=None, *, location=None):
    result = requests.Response()
    result.status_code = status
    result.headers["Content-Type"] = "application/json"
    if location:
        result.headers["Location"] = location
    result._content = json.dumps({} if body is None else body).encode()
    result.url = "https://api.kaggle.com/v1/offline-test"
    return result


@pytest.fixture(autouse=True)
def reject_unseeded_network_and_auth(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("This native SDK regression must not initialize auth or send real HTTP")
    monkeypatch.setattr(requests.sessions.Session, "send", forbidden)
    monkeypatch.setattr(KaggleHttpClient, "_try_fill_auth", forbidden)


@pytest.fixture
def native(tmp_path):
    assert SDK.__version__ == "0.1.39"
    client = KaggleClient(env=KaggleEnv.PROD, verbose=True)
    http = client.http_client()
    assert isinstance(http, KaggleHttpClient) and callable(client.http_client)
    session = requests.Session()
    session.trust_env = False
    session.auth = None
    session.headers.clear()
    session.headers["Content-Type"] = "application/json"
    calls, closes = [], []
    state = {"response": response(), "exception": None}

    def send(prepared, **options):
        calls.append((prepared, dict(options)))
        if state["exception"] is not None:
            raise state["exception"]
        return state["response"]

    original_close = session.close

    def close():
        closes.append(True)
        original_close()

    session.send, session.close = send, close
    # Actual KaggleClient.__enter__ and KaggleHttpClient._init_session execute,
    # but the preseeded session returns before any environment/auth lookup.
    http._session = session
    api = SimpleNamespace(build_kaggle_client=lambda: client)
    backend = P.OfficialBackend(tmp_path / "control", api=api)
    return SimpleNamespace(client=client, http=http, session=session, backend=backend,
        calls=calls, closes=closes, state=state, original_send=send)


def test_actual_native_method_accessor_wraps_the_real_http_client_and_restores_send(native):
    n = native
    with n.backend._native_client() as client:
        assert client is n.client and client.http_client() is n.http
        assert n.session.send is not n.original_send
        actual = n.session.send(SimpleNamespace(url="https://api.kaggle.com/v1/offline-test"))
        assert actual is n.state["response"]
        assert n.http._verbose is False
    assert n.session.send is n.original_send and n.closes == [True]
    assert len(n.calls) == 1
    assert n.calls[0][1] == {"allow_redirects": False, "timeout": (15, 120)}


@pytest.mark.parametrize("site", ["www.kaggle.com", "kaggle.com", "api.kaggle.com"])
def test_allowed_native_hosts_force_no_redirects_and_preserve_explicit_timeout(native, site):
    n = native
    with n.backend._native_client():
        n.session.send(SimpleNamespace(url=f"https://{site}/v1/offline-test"),
            allow_redirects=True, timeout=(2, 7), stream=True)
    assert len(n.calls) == 1
    assert n.calls[0][1] == {"allow_redirects": False, "timeout": (2, 7), "stream": True}
    assert n.session.send is n.original_send


@pytest.mark.parametrize("url", [
    "http://api.kaggle.com/v1/offline-test",
    "https://unrelated.invalid/v1/offline-test",
    "https://api.kaggle.com.unrelated.invalid/v1/offline-test",
    "https://api.kaggle.com@unrelated.invalid/v1/offline-test",
    "https://synthetic-user@api.kaggle.com/v1/offline-test",
    "https://synthetic-user:synthetic-value@api.kaggle.com/v1/offline-test",
    "//api.kaggle.com/v1/offline-test",
])
def test_invalid_native_destination_is_rejected_before_any_send(native, url):
    n = native
    with n.backend._native_client():
        with pytest.raises(P.PublishError, match="native_request_host_not_permitted"):
            n.session.send(SimpleNamespace(url=url))
    assert n.calls == [] and n.session.send is n.original_send
    assert n.closes == [True]


def test_native_307_is_one_send_no_retry_and_restores_transport(native):
    n = native
    n.state["response"] = response(307, location="https://unrelated.invalid/no-follow")
    with pytest.raises(P.PublishError, match="native_redirect_refused_no_retry"):
        with n.backend._native_client():
            n.session.send(SimpleNamespace(url="https://api.kaggle.com/v1/offline-test"))
    assert len(n.calls) == 1 and n.calls[0][1]["allow_redirects"] is False
    assert n.session.send is n.original_send and n.closes == [True]


def test_native_send_exception_restores_the_original_session_send(native):
    n = native
    n.state["exception"] = requests.ConnectionError("injected offline transport failure")
    with pytest.raises(requests.ConnectionError, match="injected offline"):
        with n.backend._native_client():
            n.session.send(SimpleNamespace(url="https://api.kaggle.com/v1/offline-test"))
    assert len(n.calls) == 1 and n.session.send is n.original_send
    assert n.closes == [True]


def test_native_body_exception_restores_send_without_any_request(native):
    n = native
    with pytest.raises(RuntimeError, match="injected body failure"):
        with n.backend._native_client():
            raise RuntimeError("injected body failure")
    assert n.calls == [] and n.session.send is n.original_send and n.closes == [True]


def test_actual_generated_quota_dto_uses_real_native_transport_without_auth_or_network(native):
    n = native
    n.state["response"] = response(body={"gpuQuota": {"timeUsed": "7200s", "timeReserved": "0s",
        "totalTimeAllowed": "108000s", "minimumTimeAllowed": "108000s", "hasEverRun": True}})
    request = ApiGetAcceleratorQuotaStatisticsRequest()
    with n.backend._native_client() as client:
        result = client.kernels.kernels_api_client.get_accelerator_quota_statistics(request)
    assert isinstance(result, ApiGetAcceleratorQuotaStatisticsResponse)
    assert result.gpu_quota.time_used == timedelta(hours=2)
    assert result.gpu_quota.total_time_allowed == timedelta(hours=30)
    assert len(n.calls) == 1
    prepared, options = n.calls[0]
    assert isinstance(prepared, requests.PreparedRequest)
    assert prepared.url == "https://api.kaggle.com/v1/kernels.KernelsApiService/GetAcceleratorQuotaStatistics"
    assert prepared.method == "POST" and json.loads(prepared.body) == {}
    assert "Authorization" not in prepared.headers
    assert options["allow_redirects"] is False and options["timeout"] == (15, 120)
    assert n.session.send is n.original_send and n.closes == [True]


@pytest.mark.parametrize("interface", ["object", "none", "missing"])
def test_injected_old_object_and_absent_http_interfaces_remain_supported(tmp_path, interface):
    calls = []

    def send(prepared, **options):
        calls.append(options)
        return response()

    session = SimpleNamespace(send=send)
    http = SimpleNamespace(_verbose=True, _session=session, _init_session=lambda: None)
    client = SimpleNamespace()
    if interface != "missing":
        client.http_client = http if interface == "object" else None

    @contextmanager
    def build_client():
        yield client

    backend = P.OfficialBackend(tmp_path, api=SimpleNamespace(build_kaggle_client=build_client))
    with backend._native_client() as observed:
        assert observed is client
        if interface == "object":
            observed.http_client._session.send(SimpleNamespace(url="https://api.kaggle.com/v1/offline-test"))
    assert session.send is send
    assert calls == ([{"allow_redirects": False, "timeout": (15, 120)}] if interface == "object" else [])
