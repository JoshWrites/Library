"""Fetcher tests -- no live network needed for SSRF and rejection tests."""
from __future__ import annotations

import sys
from pathlib import Path

# Make the package importable when running the test file directly.
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from library.fetcher import is_safe_public_url, FetchError


def test_http_loopback_rejected():
    ok, reason = is_safe_public_url("http://127.0.0.1/anything")
    assert not ok
    assert "non-public" in reason or "loopback" in reason.lower()


def test_https_private_range_rejected():
    ok, reason = is_safe_public_url("http://192.168.1.1/admin")
    assert not ok


def test_non_http_scheme_rejected():
    ok, reason = is_safe_public_url("file:///etc/passwd")
    assert not ok
    assert "scheme" in reason


def test_ftp_scheme_rejected():
    ok, reason = is_safe_public_url("ftp://example.com/file")
    assert not ok


def test_no_hostname_rejected():
    ok, reason = is_safe_public_url("http:///no-host")
    assert not ok


def test_public_url_accepted():
    # example.com resolves to a public IP -- safe to check without fetching
    ok, reason = is_safe_public_url("https://example.com/page")
    assert ok, f"expected ok, got: {reason}"


# --- a bad source must raise FetchError, never an unhandled parser/socket error ---

import socket
from library import fetcher


class _Resp:
    def __init__(self, body, ctype="text/html; charset=utf-8"):
        self._b = body
        self.headers = type("H", (), {
            "get": lambda s, k, d=None: ctype if k == "Content-Type" else d,
            "get_content_charset": lambda s: "utf-8"})()
    def read(self, n=-1): return self._b
    def __enter__(self): return self
    def __exit__(self, *a): return False


def _patch(monkeypatch, resp=None, exc=None):
    class Op:
        def open(self, req, timeout=None):
            if exc: raise exc
            return resp
    monkeypatch.setattr(fetcher, "_OPENER", Op())
    monkeypatch.setattr(fetcher, "is_safe_public_url", lambda u: (True, ""))


@pytest.mark.parametrize("body", [b"", b"   \n  ", b"<html></html>", b"<html><body></body></html>"])
def test_empty_documents_raise_fetch_error(monkeypatch, body):
    _patch(monkeypatch, _Resp(body))
    with pytest.raises(FetchError):
        fetcher.fetch_and_extract("https://example.com/x")


def test_socket_timeout_raises_fetch_error(monkeypatch):
    _patch(monkeypatch, exc=socket.timeout("timed out"))
    with pytest.raises(FetchError):
        fetcher.fetch_and_extract("https://example.com/x")


def test_connection_reset_raises_fetch_error(monkeypatch):
    _patch(monkeypatch, exc=ConnectionResetError("reset"))
    with pytest.raises(FetchError):
        fetcher.fetch_and_extract("https://example.com/x")


def test_normal_page_still_extracts(monkeypatch):
    _patch(monkeypatch, _Resp(b"<html><head><title>T</title></head><body><article><p>"
                              + b"Real content here. " * 30 + b"</p></article></body></html>"))
    title, text = fetcher.fetch_and_extract("https://example.com/x")
    assert "Real content" in text
