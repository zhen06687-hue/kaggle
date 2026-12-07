"""Offline endpoint14 transport tests, using only synthetic upload sessions."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from src.utils import kaggle_gcs_endpoint14_policy as policy


PROJECT = Path(__file__).resolve().parents[1]
PUBLISHER = PROJECT / "scripts/publish_stage4_kaggle.py"
POLICY_SHA = "2f97f86ab3a091be826052f50af263a555da548ffdb0828e347dbb11bc855e9a"
PUBLISHER_SHA = "cd2df7dc41ae185377dc6c8fc707d307f01fcfeb8ccbbc9febf8545f1bfea9d5"
BUCKET = "kaggle-data-sets"
GOOGLE = f"https://www.googleapis.com/upload/storage/v1/b/{BUCKET}/o"
QUERY = "upload_id=FAKE%2BSESSION%3D&uploadType=resumable"
URL = GOOGLE + "?" + QUERY
CANONICAL = URL.replace("www.googleapis.com", "storage.googleapis.com")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def publisher():
    assert digest(PUBLISHER) == PUBLISHER_SHA
    spec = importlib.util.spec_from_file_location("offline_endpoint14_original_publisher", PUBLISHER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_exact_policy_bytes_and_original_publisher_are_bound():
    assert digest(policy.__file__) == POLICY_SHA
    assert digest(PUBLISHER) == PUBLISHER_SHA
    binding = policy.source_binding()
    assert binding["policy_source_sha256"] == POLICY_SHA
    assert binding["public_publisher_sha256"] == PUBLISHER_SHA
    assert binding["canonical_alias_transport_enabled"] is True
    assert binding["original_session_url_record_retained"] is True
    assert binding["canonical_alias_transport"]["same_path_and_query"] is True
    assert binding["redirect_policy_changed"] is False
    assert binding["forwarded_auth_policy_changed"] is False
    assert binding["server_md5_or_size_checks_changed"] is False


@pytest.mark.parametrize("url", [URL, URL.replace("www.googleapis.com", "www.googleapis.com:443")])
def test_canonical_transport_preserves_exact_path_query_and_session(url):
    assert policy.validate_session_url(url) is url
    assert policy.canonical_endpoint(url) == CANONICAL
    assert policy.canonical_endpoint(url).partition("?")[2] == QUERY


@pytest.mark.parametrize("url", [
    "https://storage.googleapis.com/FAKE_LEGACY_PATH?other=FAKE_SESSION",
    "https://storage.googleapis.com:443/FAKE_LEGACY_PATH?other=FAKE_SESSION",
])
def test_existing_storage_uri_is_returned_unchanged(url):
    assert policy.validate_session_url(url) is url
    assert policy.canonical_endpoint(url) is url


@pytest.mark.parametrize("url", [
    URL.replace("https:", "http:"),
    URL.replace("www.googleapis.com", "other.example"),
    URL.replace("www.googleapis.com", "www.googleapis.com.other.example"),
    URL.replace("www.googleapis.com", "other.www.googleapis.com"),
    URL.replace("/upload/storage/v1/", "/compute/v1/"),
    URL.replace("/upload/storage/v1/", "/storage/v1/"),
    URL.replace("/kaggle-data-sets/", "/other-global-bucket/"),
    URL.replace("/kaggle-data-sets/", "/kaggle-data-sets.extra/"),
    URL.replace("/kaggle-data-sets/", "/%6baggle-data-sets/"),
    URL.replace("https://", "https://FAKE_USER:FAKE_PASSWORD@"),
    URL + "#FAKE_FRAGMENT",
    URL.replace("www.googleapis.com", "www.googleapis.com:444"),
    URL.replace("www.googleapis.com", "www.googleapis.com:invalid"),
    GOOGLE + "/?" + QUERY,
    GOOGLE,
    GOOGLE + "?uploadType=resumable",
    GOOGLE + "?upload_id=FAKE_SESSION",
    GOOGLE + "?uploadType=resumable&upload_id=",
    GOOGLE + "?uploadType=media&upload_id=FAKE_SESSION",
    URL + "&upload_id=FAKE_SECOND_SESSION",
    URL + "&uploadType=resumable",
    URL + "&extra=FAKE_VALUE",
    GOOGLE + "?uploadType=resumable&upload_id=FAKE%20SESSION",
    GOOGLE + "?uploadType=resumable&upload_id=FAKE%0ASESSION",
    GOOGLE + "?uploadType=resumable&upload_id=FAKE%7FSESSION",
])
def test_unapproved_session_cannot_become_a_transport_endpoint(url):
    with pytest.raises(ValueError):
        policy.canonical_endpoint(url)


def test_real_original_publisher_install_is_idempotent_and_retains_native_uri(publisher):
    before = PUBLISHER.read_bytes()
    binding = policy.install(publisher)
    installed = (publisher.gcs_session_url, publisher.OfficialBackend._probe,
                 publisher.OfficialBackend.upload_leaf)
    assert publisher.gcs_session_url(URL) is URL
    assert binding == policy.source_binding()
    assert policy.install(publisher) == binding
    assert installed == (publisher.gcs_session_url, publisher.OfficialBackend._probe,
                         publisher.OfficialBackend.upload_leaf)
    assert PUBLISHER.read_bytes() == before


def make_offline_backend(publisher, tmp_path, monkeypatch, native_url, fail_at=None):
    """Execute the real Publisher upload method against an in-memory fake SDK."""
    events = []
    source = tmp_path / "FAKE_ASSET.bin"
    source.write_bytes(b"FAKE_PUBLIC_TEST_ASSET")
    source.chmod(0o600)
    asset = {"path": source.name, "size_bytes": source.stat().st_size,
             "sha256": digest(source)}

    class InjectedError(RuntimeError):
        pass

    def maybe_fail(point):
        if fail_at == point:
            raise InjectedError("synthetic test failure")

    class Request:
        def to_dict(self):
            return dict(self.__dict__)

    response = SimpleNamespace(token="FAKE_BLOB_TOKEN", create_url=native_url)
    file_upload = SimpleNamespace(can_resume=False, timestamp=int(publisher.time.time()))

    def upload_initiated(value):
        file_upload.start_blob_upload_response = value

    def upload_completed():
        events.append(("sdk_completed",))

    file_upload.upload_initiated = upload_initiated
    file_upload.upload_completed = upload_completed

    @contextmanager
    def context_factory(**options):
        maybe_fail("context_enter")
        yield SimpleNamespace(new_resumable_file_upload=lambda *args: file_upload)
        maybe_fail("context_exit")

    def start_blob_upload(request):
        maybe_fail("start")
        return response

    @contextmanager
    def native_client():
        yield SimpleNamespace(blobs=SimpleNamespace(
            blob_api_client=SimpleNamespace(start_blob_upload=start_blob_upload)))

    class FakeSession:
        def __init__(self):
            self.headers = {"Authorization": "FAKE_AUTH_HEADER"}
            self.auth = "FAKE_AUTH"

        def request(self, method, url, **options):
            assert "Authorization" not in self.headers
            assert isinstance(self.auth, publisher._NoForwardedAuth)
            events.append(("put", method, url, options))
            return "FAKE_COMPLETE"

    fake_requests = SimpleNamespace(Session=FakeSession)
    monkeypatch.setitem(sys.modules, "requests", fake_requests)

    def upload_complete(path, url, **options):
        maybe_fail("upload")
        events.append(("sdk_upload", path, url, options))
        return fake_requests.Session().request("PUT", url)

    api = SimpleNamespace(upload_complete=upload_complete,
                          build_kaggle_client=native_client)

    def probe(url, size, md5):
        maybe_fail("probe")
        events.append(("probe", url, size, md5))
        return {"state": "COMPLETE", "completion_protocol_verified": True,
                "expected_content_length": size, "server_size_metadata_verified": True,
                "server_reported_size_bytes": size, "server_md5_verified": True}

    # Existing subclass objects must pick up the in-place parent-class patch.
    class ExistingBackendSubclass(publisher.OfficialBackend):
        pass

    backend = ExistingBackendSubclass(tmp_path / "work", api=api,
        context_factory=context_factory, upload_result=SimpleNamespace(COMPLETE="FAKE_COMPLETE"),
        gcs_probe=probe)
    backend._upload_types = lambda: (SimpleNamespace(DATASET="FAKE_DATASET"), Request, SimpleNamespace)
    receipts = {"started": [], "confirmed": []}

    def callback(kind):
        def accept(value):
            maybe_fail(kind)
            receipts[kind].append(value)
        return accept

    def run():
        return backend.upload_leaf(source, asset, resume=False, pending=None,
            on_started=callback("started"), on_confirmed=callback("confirmed"))

    return SimpleNamespace(run=run, api=api, original_upload=upload_complete,
        fake_requests=fake_requests, original_session_factory=FakeSession,
        events=events, receipts=receipts, response=response, file_upload=file_upload,
        failure=InjectedError, native_url=native_url)


@pytest.mark.parametrize("native_url", [URL, CANONICAL])
def test_real_upload_transports_canonically_but_preserves_response_and_receipts(
        publisher, tmp_path, monkeypatch, native_url):
    case = make_offline_backend(publisher, tmp_path, monkeypatch, native_url)
    original_secure = publisher.secure_sdk_upload_sessions
    original_temp = publisher.tempfile.tempdir
    policy.install(publisher)
    case.run()
    assert case.api.upload_complete is case.original_upload
    assert publisher.secure_sdk_upload_sessions is original_secure
    assert case.fake_requests.Session is case.original_session_factory
    assert publisher.tempfile.tempdir == original_temp
    assert case.response.create_url is native_url
    assert case.file_upload.start_blob_upload_response.create_url is native_url
    for kind in ("started", "confirmed"):
        assert len(case.receipts[kind]) == 1
        assert case.receipts[kind][0]["create_url"] is native_url
        assert case.receipts[kind][0]["token"] == "FAKE_BLOB_TOKEN"
    assert next(e for e in case.events if e[0] == "sdk_upload")[2] == CANONICAL
    probe = next(e for e in case.events if e[0] == "probe")
    assert probe[1] == CANONICAL and probe[3]
    put = next(e for e in case.events if e[0] == "put")
    assert put[1:3] == ("PUT", CANONICAL)
    assert put[3]["allow_redirects"] is False
    assert put[3]["timeout"] == (15, 180)


@pytest.mark.parametrize("failure", ["context_enter", "start", "started", "upload",
                                     "probe", "confirmed", "context_exit"])
def test_transport_and_sdk_session_mappings_restore_after_exceptions(
        publisher, tmp_path, monkeypatch, failure):
    case = make_offline_backend(publisher, tmp_path, monkeypatch, URL, failure)
    original_secure = publisher.secure_sdk_upload_sessions
    original_temp = publisher.tempfile.tempdir
    policy.install(publisher)
    with pytest.raises(case.failure):
        case.run()
    assert case.api.upload_complete is case.original_upload
    assert publisher.secure_sdk_upload_sessions is original_secure
    assert case.fake_requests.Session is case.original_session_factory
    assert publisher.tempfile.tempdir == original_temp
    assert case.response.create_url is URL


def test_install_refuses_a_conflicting_existing_policy(publisher):
    publisher._observed_google_resumable_policy_binding = {"format": "FAKE_DIFFERENT_POLICY"}
    with pytest.raises(ValueError):
        policy.install(publisher)


def test_install_refuses_modified_publisher(publisher, tmp_path):
    path = tmp_path / "modified_publisher.py"
    path.write_bytes(PUBLISHER.read_bytes() + b"\n")
    fake = SimpleNamespace(__file__=str(path), gcs_session_url=publisher.gcs_session_url)
    with pytest.raises(ValueError):
        policy.install(fake)
