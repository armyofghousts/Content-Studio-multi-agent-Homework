"""Web research security tests with mocked network access."""

from __future__ import annotations

from services.extraction_service import download_public_page, request_target, ssl_context
from services.search_service import is_public_ip, is_safe_public_url, resolve_public_addresses


def test_http_urls_are_rejected():
    assert is_safe_public_url("http://example.com/article", resolve_dns=False) is False


def test_https_urls_are_accepted(monkeypatch):
    monkeypatch.setattr(
        "services.search_service.resolve_public_addresses",
        lambda hostname: ["8.8.8.8"],
    )
    assert is_safe_public_url("https://example.com/article", resolve_dns=True) is True


def test_private_and_mapped_addresses_are_rejected():
    assert is_public_ip("10.0.0.8") is False
    assert is_public_ip("127.0.0.1") is False
    assert is_public_ip("192.168.1.20") is False
    assert is_public_ip("::ffff:127.0.0.1") is False
    assert is_public_ip("::ffff:10.1.2.3") is False
    assert is_safe_public_url("https://127.0.0.1/admin", resolve_dns=True) is False


def test_dns_resolution_rejects_private_results(monkeypatch):
    monkeypatch.setattr(
        "services.search_service.socket.getaddrinfo",
        lambda *args, **kwargs: [(None, None, None, None, ("10.0.0.9", 0))],
    )
    assert resolve_public_addresses("example.com") == []
    assert is_safe_public_url("https://example.com", resolve_dns=True) is False


def test_dns_rebinding_connects_only_to_validated_ip(monkeypatch):
    calls = {"resolve": 0, "connected": None}

    def fake_resolve(hostname):
        calls["resolve"] += 1
        if calls["resolve"] == 1:
            return ["8.8.8.8"]
        return ["127.0.0.1"]

    def fake_connect(address, timeout):
        calls["connected"] = address
        raise OSError("stop after observing the pinned address")

    monkeypatch.setattr("services.extraction_service.resolve_public_addresses", fake_resolve)
    monkeypatch.setattr("services.extraction_service.socket.create_connection", fake_connect)
    monkeypatch.setattr("services.extraction_service.validate_research_url", lambda url: True)

    assert download_public_page("https://example.com/article") is None
    assert calls["connected"] == ("8.8.8.8", 443)
    assert calls["connected"][0] != "127.0.0.1"


def test_unsafe_redirect_is_rejected(monkeypatch):
    def fake_request(url):
        if url == "https://example.com/start":
            return {
                "status_code": 302,
                "headers": {"location": "https://127.0.0.1/secret"},
                "body": b"",
            }
        raise AssertionError("Redirect target should not be requested")

    monkeypatch.setattr("services.extraction_service.https_request", fake_request)
    monkeypatch.setattr(
        "services.extraction_service.validate_research_url",
        lambda url: url.startswith("https://example.com"),
    )
    assert download_public_page("https://example.com/start") is None


def test_attachment_redirect_is_rejected(monkeypatch):
    def fake_request(url):
        return {
            "status_code": 302,
            "headers": {"location": "https://example.com/file.pdf"},
            "body": b"",
        }

    monkeypatch.setattr("services.extraction_service.https_request", fake_request)
    monkeypatch.setattr(
        "services.extraction_service.validate_research_url",
        lambda url: not url.endswith(".pdf"),
    )
    assert download_public_page("https://example.com/start") is None


def test_invalid_content_type_is_rejected(monkeypatch):
    monkeypatch.setattr("services.extraction_service.validate_research_url", lambda url: True)
    monkeypatch.setattr(
        "services.extraction_service.https_request",
        lambda url: {
            "status_code": 200,
            "headers": {"content-type": "application/pdf"},
            "body": b"%PDF-fake",
        },
    )
    assert download_public_page("https://example.com/article") is None


def test_missing_content_type_is_rejected(monkeypatch):
    monkeypatch.setattr("services.extraction_service.validate_research_url", lambda url: True)
    monkeypatch.setattr(
        "services.extraction_service.https_request",
        lambda url: {"status_code": 200, "headers": {}, "body": b"hello"},
    )
    assert download_public_page("https://example.com/article") is None


def test_attachment_disposition_is_rejected(monkeypatch):
    monkeypatch.setattr("services.extraction_service.validate_research_url", lambda url: True)
    monkeypatch.setattr(
        "services.extraction_service.https_request",
        lambda url: {
            "status_code": 200,
            "headers": {
                "content-type": "text/plain",
                "content-disposition": "attachment; filename=notes.txt",
            },
            "body": b"plain text that should still be rejected",
        },
    )
    assert download_public_page("https://example.com/article") is None


def test_binary_signature_is_rejected(monkeypatch):
    monkeypatch.setattr("services.extraction_service.validate_research_url", lambda url: True)
    monkeypatch.setattr(
        "services.extraction_service.https_request",
        lambda url: {
            "status_code": 200,
            "headers": {"content-type": "text/html"},
            "body": b"%PDF-1.7 fake document",
        },
    )
    assert download_public_page("https://example.com/article") is None


def test_response_size_limit(monkeypatch):
    monkeypatch.setattr("services.extraction_service.validate_research_url", lambda url: True)

    def too_large(url):
        raise ValueError("Response exceeded the 5 MB size limit.")

    monkeypatch.setattr("services.extraction_service.https_request", too_large)
    assert download_public_page("https://example.com/article") is None


def test_ssl_verification_is_required():
    context = ssl_context()
    assert context.check_hostname is True
    assert context.verify_mode != 0


def test_request_target_preserves_host_path_and_query():
    hostname, path, port, host_header = request_target(
        "https://example.com/wiki/High_Elves?oldid=12&redirect=no"
    )
    assert hostname == "example.com"
    assert path == "/wiki/High_Elves?oldid=12&redirect=no"
    assert port == 443
    assert host_header == "example.com"


def test_json_responses_are_rejected_on_html_download_path(monkeypatch):
    monkeypatch.setattr("services.extraction_service.validate_research_url", lambda url: True)
    monkeypatch.setattr(
        "services.extraction_service.https_request",
        lambda url, accept="text/html": {
            "status_code": 200,
            "headers": {"content-type": "application/json"},
            "body": b'{"query":{}}',
        },
    )
    assert download_public_page("https://example.com/article") is None
