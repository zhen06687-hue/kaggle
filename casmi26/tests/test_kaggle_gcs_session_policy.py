"""Pure URL-policy coverage; every upload ID is synthetic and no API is used."""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.utils import kaggle_gcs_session_policy as policy


PROJECT = Path(__file__).resolve().parents[1]
PUBLISHER = PROJECT / "scripts/publish_stage4_kaggle.py"
POLICY_SHA = "c3c638f9be035a69fea49b43fe2a25d0ad0954d4f50d2f75e3bb478135176ad8"
PUBLISHER_SHA = "cd2df7dc41ae185377dc6c8fc707d307f01fcfeb8ccbbc9febf8545f1bfea9d5"
PUBLIC_BUCKET = "kaggle-data-sets"
GOOGLE_ROUTE = f"https://www.googleapis.com/upload/storage/v1/b/{PUBLIC_BUCKET}/o"
GOOD_QUERY = "uploadType=resumable&upload_id=FAKE_SESSION_ID_001"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def publisher():
    # Import the actual unmodified publisher; its import is stdlib-only and
    # deliberately does not authenticate or create an SDK client.
    assert digest(PUBLISHER) == PUBLISHER_SHA
    spec = importlib.util.spec_from_file_location("casmi26_gcs_policy_fake_publisher", PUBLISHER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_delivered_policy_is_the_exact_independent_control_extension():
    assert digest(policy.__file__) == POLICY_SHA
    assert digest(PUBLISHER) == PUBLISHER_SHA
    binding = policy.source_binding()
    assert binding["policy_source_sha256"] == POLICY_SHA
    assert binding["public_publisher_sha256"] == PUBLISHER_SHA
    assert hashlib.sha256(PUBLIC_BUCKET.encode()).hexdigest() == binding["observed_bucket_sha256"]
    assert binding["additional_exact_host"] == "www.googleapis.com"
    assert binding["exact_query_key_names"] == ["uploadType", "upload_id"]
    assert binding["https_required"] and binding["credentials_forbidden"] and binding["fragments_forbidden"]
    assert binding["redirect_policy_changed"] is False
    assert binding["forwarded_auth_policy_changed"] is False
    assert binding["server_md5_or_size_checks_changed"] is False


@pytest.mark.parametrize("url", [
    GOOGLE_ROUTE + "?" + GOOD_QUERY,
    GOOGLE_ROUTE + "?upload_id=FAKE_SESSION_ID_002&uploadType=resumable",
    GOOGLE_ROUTE + "?uploadType=resumable&upload_id=FAKE%2BSESSION%3D",
    GOOGLE_ROUTE.replace("www.googleapis.com", "www.googleapis.com:443") + "?" + GOOD_QUERY,
])
def test_exact_official_google_storage_route_returns_the_same_url(url):
    assert policy.validate_session_url(url) is url


@pytest.mark.parametrize("url", [
    "http://www.googleapis.com/upload/storage/v1/b/kaggle-data-sets/o?" + GOOD_QUERY,
    "https://other.example/upload/storage/v1/b/kaggle-data-sets/o?" + GOOD_QUERY,
    "https://www.googleapis.com.other.example/upload/storage/v1/b/kaggle-data-sets/o?" + GOOD_QUERY,
    "https://other.www.googleapis.com/upload/storage/v1/b/kaggle-data-sets/o?" + GOOD_QUERY,
    "https://www.googleapis.com/compute/v1/projects/FAKE_PROJECT?" + GOOD_QUERY,
    "https://www.googleapis.com/storage/v1/b/kaggle-data-sets/o?" + GOOD_QUERY,
    GOOGLE_ROUTE + "/?" + GOOD_QUERY,
    GOOGLE_ROUTE.replace("/kaggle-data-sets/", "/other-global-bucket/") + "?" + GOOD_QUERY,
    GOOGLE_ROUTE.replace("/kaggle-data-sets/", "/kaggle-data-sets.extra/") + "?" + GOOD_QUERY,
    GOOGLE_ROUTE.replace("/kaggle-data-sets/", "/%6baggle-data-sets/") + "?" + GOOD_QUERY,
    GOOGLE_ROUTE.replace("https://", "https://FAKE_USER@") + "?" + GOOD_QUERY,
    GOOGLE_ROUTE.replace("https://", "https://FAKE_USER:FAKE_PASSWORD@") + "?" + GOOD_QUERY,
    GOOGLE_ROUTE + "?" + GOOD_QUERY + "#FAKE_FRAGMENT",
    GOOGLE_ROUTE.replace("www.googleapis.com", "www.googleapis.com:444") + "?" + GOOD_QUERY,
    GOOGLE_ROUTE.replace("www.googleapis.com", "www.googleapis.com:invalid") + "?" + GOOD_QUERY,
    GOOGLE_ROUTE.replace("www.googleapis.com", "www.googleapis.com:65536") + "?" + GOOD_QUERY,
    GOOGLE_ROUTE,
    GOOGLE_ROUTE + "?uploadType=resumable",
    GOOGLE_ROUTE + "?upload_id=FAKE_SESSION_ID_003",
    GOOGLE_ROUTE + "?uploadType=resumable&upload_id=",
    GOOGLE_ROUTE + "?uploadType=media&upload_id=FAKE_SESSION_ID_004",
    GOOGLE_ROUTE + "?" + GOOD_QUERY + "&upload_id=FAKE_SESSION_ID_005",
    GOOGLE_ROUTE + "?" + GOOD_QUERY + "&uploadType=resumable",
    GOOGLE_ROUTE + "?" + GOOD_QUERY + "&extra=FAKE_EXTRA",
    GOOGLE_ROUTE + "?uploadType=resumable&upload_id=FAKE%20SESSION",
    GOOGLE_ROUTE + "?uploadType=resumable&upload_id=FAKE%0ASESSION",
    GOOGLE_ROUTE + "?uploadType=resumable&upload_id=FAKE%7FSESSION",
    GOOGLE_ROUTE + "?uploadType=resumable&upload_id=" + "F" * 8193,
])
def test_non_exact_or_unsafe_google_sessions_are_rejected(url):
    with pytest.raises(ValueError):
        policy.validate_session_url(url)


@pytest.mark.parametrize("value", [None, 42, b"https://www.googleapis.com", "", "F" * 16385])
def test_invalid_types_and_unbounded_inputs_are_rejected(value):
    with pytest.raises(ValueError):
        policy.validate_session_url(value)


def test_install_real_original_publisher_is_bound_idempotent_and_does_not_rewrite(publisher):
    before = PUBLISHER.read_bytes()
    original = publisher.gcs_session_url
    url = GOOGLE_ROUTE + "?" + GOOD_QUERY
    with pytest.raises(publisher.PublishError):
        original(url)
    binding = policy.install(publisher)
    checked = publisher.gcs_session_url
    assert checked is not original
    assert checked(url) is url
    assert binding == policy.source_binding()
    assert binding["policy_source_sha256"] == POLICY_SHA
    assert policy.install(publisher) == binding
    assert publisher.gcs_session_url is checked
    assert PUBLISHER.read_bytes() == before
    assert digest(PUBLISHER) == PUBLISHER_SHA


def test_install_delegates_existing_storage_host_to_the_original_policy(publisher, monkeypatch):
    original_require = publisher.require
    calls = []
    def tracked_require(condition, category):
        calls.append(category)
        return original_require(condition, category)
    monkeypatch.setattr(publisher, "require", tracked_require)
    policy.install(publisher)
    url = "https://storage.googleapis.com/FAKE_PATH?upload_id=FAKE_LEGACY_SESSION&part=2"
    assert publisher.gcs_session_url(url) is url
    assert calls
    previous = len(calls)
    google = GOOGLE_ROUTE + "?" + GOOD_QUERY
    assert publisher.gcs_session_url(google) is google
    assert len(calls) == previous
    # The original policy intentionally does not impose the new route/query
    # restriction on storage.googleapis.com; port443 stays its accepted default.
    old = "https://storage.googleapis.com:443/FAKE_LEGACY_PATH?other=FAKE_VALUE"
    assert publisher.gcs_session_url(old) is old


@pytest.mark.parametrize("url", [
    "http://storage.googleapis.com/FAKE_PATH?upload_id=FAKE_SESSION",
    "https://FAKE_USER:FAKE_PASSWORD@storage.googleapis.com/FAKE_PATH?upload_id=FAKE_SESSION",
    "https://storage.googleapis.com/FAKE_PATH?upload_id=FAKE_SESSION#FAKE_FRAGMENT",
    "https://storage.googleapis.com:444/FAKE_PATH?upload_id=FAKE_SESSION",
    "https://www.googleapis.com/other-api?uploadType=resumable&upload_id=FAKE_SESSION",
    GOOGLE_ROUTE + "?uploadType=resumable&upload_id=FAKE_ONE&upload_id=FAKE_TWO",
])
def test_installed_policy_uses_publisher_fixed_error_category(publisher, url):
    policy.install(publisher)
    with pytest.raises(publisher.PublishError) as error:
        publisher.gcs_session_url(url)
    assert str(error.value) == "invalid_signed_upload_session"
    assert "FAKE_" not in str(error.value)


def test_install_rejects_modified_publisher_file(publisher, tmp_path):
    changed = tmp_path / "publish_stage4_kaggle.py"
    changed.write_bytes(PUBLISHER.read_bytes() + b"\n")
    fake = SimpleNamespace(__file__=str(changed), gcs_session_url=publisher.gcs_session_url)
    with pytest.raises(ValueError):
        policy.install(fake)


def test_install_rejects_symlinked_publisher_file(publisher, tmp_path):
    link = tmp_path / "publish_stage4_kaggle.py"
    link.symlink_to(PUBLISHER)
    fake = SimpleNamespace(__file__=str(link), gcs_session_url=publisher.gcs_session_url)
    with pytest.raises(ValueError):
        policy.install(fake)


def test_install_rejects_replaced_original_function(publisher):
    publisher.gcs_session_url = lambda value: value
    with pytest.raises(ValueError):
        policy.install(publisher)


def test_install_rejects_a_different_existing_policy_binding(publisher):
    policy.install(publisher)
    publisher._observed_google_resumable_policy_binding = {"policy_source_sha256": "f" * 64}
    with pytest.raises(ValueError):
        policy.install(publisher)
