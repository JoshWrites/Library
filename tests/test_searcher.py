"""Searcher tests -- no live SearxNG needed for unit tests."""
from __future__ import annotations
from library.searcher import query_variations, rank_results
from library import searcher

def test_query_variations_strips_stopwords():
    variations = query_variations("what is the best way to configure proxmox storage")
    # First variation should be keyword-only
    first = variations[0]
    for stopword in ("what", "is", "the", "to"):
        assert stopword not in first.split(), f"stopword '{stopword}' in keyword query: {first}"
    assert "proxmox" in first
    assert "storage" in first

def test_query_variations_includes_original():
    q = "how does immich handle duplicates"
    variations = query_variations(q)
    assert q in variations

def test_query_variations_deduplicates():
    # Very short query -- keyword strip may equal original
    variations = query_variations("proxmox storage")
    assert len(variations) == len(set(variations))

def test_rank_deduplicates_urls():
    results = [
        {"url": "https://proxmox.com/page", "title": "Proxmox Storage", "_query_position": 0},
        {"url": "https://proxmox.com/page", "title": "Proxmox Storage", "_query_position": 1},
    ]
    ranked = rank_results(results, "proxmox storage types", max_n=5)
    assert len(ranked) == 1

def test_rank_boosts_known_domains():
    results = [
        {"url": "https://random-blog.com/proxmox", "title": "Proxmox tips", "_query_position": 0},
        {"url": "https://proxmox.com/docs/storage", "title": "Proxmox Storage", "_query_position": 2},
    ]
    ranked = rank_results(results, "proxmox storage", max_n=5)
    # proxmox.com should rank above random-blog even with higher query position
    assert ranked[0]["url"].startswith("https://proxmox.com")

def test_rank_respects_max_n():
    results = [
        {"url": f"https://site{i}.com/page", "title": f"Anything {i}", "_query_position": i}
        for i in range(10)
    ]
    ranked = rank_results(results, "anything", max_n=3)
    assert len(ranked) == 3


# --- resilience: outages must be reported, irrelevant results dropped ---

import json
import pytest


def test_rank_drops_irrelevant_results():
    results = [
        {"url": "https://support.canon.com/printer", "title": "Set a Printer as Default",
         "content": "Windows printer settings", "_query_position": 0},
    ]
    assert rank_results(results, "composer of the Blade Runner soundtrack", max_n=5) == []


def test_rank_keeps_relevance_found_in_snippet():
    results = [
        {"url": "https://example.org/x", "title": "Vangelis",
         "content": "Greek composer; scored the Blade Runner soundtrack", "_query_position": 0},
    ]
    assert len(rank_results(results, "composer of the Blade Runner soundtrack", max_n=5)) == 1


# --- backends: brave api -> ddg html -> searxng, paced + cached ---

@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    searcher._QUERY_CACHE.clear()
    searcher._LAST_CALL.clear()
    monkeypatch.setattr(searcher, "_MIN_INTERVAL", {"tavily": 0, "brave": 0, "ddg": 0, "searxng": 0})
    monkeypatch.setattr(searcher, "BRAVE_API_KEY", "")
    monkeypatch.setattr(searcher, "TAVILY_API_KEY", "")
    monkeypatch.setattr(searcher, "BACKENDS", ("tavily", "brave", "ddg", "searxng"))
    monkeypatch.setattr(searcher, "SEARCH_VARIATIONS", 1)


def _router(table):
    """Fake _http_get: table maps a URL substring to (status, body)."""
    calls = []
    def fake(url, headers=None, data=None):
        calls.append(url)
        fake.last_data = data
        for key, (status, body) in table.items():
            if key in url:
                return status, (body if isinstance(body, bytes) else json.dumps(body).encode())
        raise OSError("no route for " + url)
    fake.calls = calls
    return fake


DDG_HTML = b"""<html><body>
<div class="result"><h2><a class="result__a"
 href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fen.wikipedia.org%2Fwiki%2FVangelis&rut=x">Vangelis - Wikipedia</a></h2>
<a class="result__snippet">Greek composer who scored Blade Runner</a></div></body></html>"""
DDG_CAPTCHA = b"<html>Unfortunately, bots use DuckDuckGo too. Select all squares containing a duck</html>"


def test_brave_used_first_when_key_set(monkeypatch):
    monkeypatch.setattr(searcher, "BRAVE_API_KEY", "k")
    fake = _router({"api.search.brave.com": (200, {"web": {"results": [
        {"url": "https://a.com", "title": "A", "description": "snip"}]}})})
    monkeypatch.setattr(searcher, "_http_get", fake)
    results, diag = searcher.search_with_diagnostics("blade runner composer")
    assert results[0]["url"] == "https://a.com" and results[0]["content"] == "snip"
    assert len(fake.calls) == 1            # no fallback, one query
    assert diag["backend"] == "brave"


def test_brave_skipped_without_key(monkeypatch):
    fake = _router({"html.duckduckgo.com": (200, DDG_HTML)})
    monkeypatch.setattr(searcher, "_http_get", fake)
    results, diag = searcher.search_with_diagnostics("vangelis blade runner")
    assert all("brave" not in c for c in fake.calls)
    assert results[0]["url"] == "https://en.wikipedia.org/wiki/Vangelis"
    assert diag["backend"] == "ddg"


def test_falls_back_when_brave_fails(monkeypatch):
    monkeypatch.setattr(searcher, "BRAVE_API_KEY", "k")
    fake = _router({"api.search.brave.com": (429, b"{}"),
                    "html.duckduckgo.com": (200, DDG_HTML)})
    monkeypatch.setattr(searcher, "_http_get", fake)
    results, diag = searcher.search_with_diagnostics("vangelis blade runner")
    assert diag["backend"] == "ddg" and results
    assert ["brave", "HTTP 429"] in diag["unresponsive_engines"]


def test_ddg_captcha_is_reported_not_parsed(monkeypatch):
    fake = _router({"html.duckduckgo.com": (202, DDG_CAPTCHA),
                    "127.0.0.1": (200, {"results": [], "unresponsive_engines": [["brave", "x"]]})})
    monkeypatch.setattr(searcher, "_http_get", fake)
    results, diag = searcher.search_with_diagnostics("vangelis blade runner")
    assert results == []
    assert ["ddg", "CAPTCHA"] in diag["unresponsive_engines"]


def test_transport_errors_reported(monkeypatch):
    def boom(url, headers=None, data=None):
        raise OSError("connection refused")
    monkeypatch.setattr(searcher, "_http_get", boom)
    results, diag = searcher.search_with_diagnostics("vangelis blade runner")
    assert results == [] and any("connection refused" in e for e in diag["errors"])


def test_one_query_per_backend_by_default(monkeypatch):
    fake = _router({"html.duckduckgo.com": (200, DDG_HTML)})
    monkeypatch.setattr(searcher, "_http_get", fake)
    searcher.search_with_diagnostics("what is the composer of the blade runner soundtrack")
    assert len(fake.calls) == 1


def test_repeat_query_served_from_memory_cache(monkeypatch):
    fake = _router({"html.duckduckgo.com": (200, DDG_HTML)})
    monkeypatch.setattr(searcher, "_http_get", fake)
    searcher.search_with_diagnostics("vangelis blade runner")
    searcher.search_with_diagnostics("vangelis blade runner")
    assert len(fake.calls) == 1


def test_pacing_enforces_min_interval(monkeypatch):
    slept = []
    monkeypatch.setattr(searcher, "_MIN_INTERVAL", {"brave": 0, "ddg": 5.0, "searxng": 0})
    monkeypatch.setattr(searcher.time, "sleep", lambda s: slept.append(s))
    fake = _router({"html.duckduckgo.com": (200, DDG_HTML)})
    monkeypatch.setattr(searcher, "_http_get", fake)
    searcher.search_with_diagnostics("first distinct query here")
    searcher.search_with_diagnostics("second distinct query here")
    assert slept and 0 < slept[0] <= 5.0


def test_search_wrapper_still_returns_list(monkeypatch):
    monkeypatch.setattr(searcher, "_http_get", _router({"html.duckduckgo.com": (200, DDG_HTML)}))
    assert searcher.search("vangelis blade runner")[0]["title"].startswith("Vangelis")


# --- tavily backend + secrets file ---

def test_tavily_used_first_when_key_set(monkeypatch):
    monkeypatch.setattr(searcher, "TAVILY_API_KEY", "tk")
    monkeypatch.setattr(searcher, "BRAVE_API_KEY", "bk")
    fake = _router({"api.tavily.com": (200, {"results": [
        {"url": "https://t.com", "title": "T", "content": "snip", "score": 0.9}]})})
    monkeypatch.setattr(searcher, "_http_get", fake)
    results, diag = searcher.search_with_diagnostics("blade runner composer")
    assert diag["backend"] == "tavily" and results[0]["url"] == "https://t.com"
    body = json.loads(fake.last_data)
    assert body["query"] and body.get("max_results") == 10
    assert "tk" not in fake.calls[0]            # key never in the URL


def test_tavily_failure_falls_through(monkeypatch):
    monkeypatch.setattr(searcher, "TAVILY_API_KEY", "tk")
    fake = _router({"api.tavily.com": (401, b"{}"), "html.duckduckgo.com": (200, DDG_HTML)})
    monkeypatch.setattr(searcher, "_http_get", fake)
    results, diag = searcher.search_with_diagnostics("vangelis blade runner")
    assert ["tavily", "HTTP 401"] in diag["unresponsive_engines"] and diag["backend"] == "ddg"


def test_load_secrets_sets_missing_env_only(tmp_path, monkeypatch):
    f = tmp_path / "secrets.env"
    f.write_text("# comment\nTAVILY_API_KEY=from-file\nBRAVE_API_KEY = 'quoted'\nOTHER=1\n\nbadline\n")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setenv("BRAVE_API_KEY", "from-env")
    searcher._load_secrets(f)
    import os
    assert os.environ["TAVILY_API_KEY"] == "from-file"
    assert os.environ["BRAVE_API_KEY"] == "from-env"      # real env wins
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)


def test_load_secrets_missing_file_is_fine(tmp_path):
    searcher._load_secrets(tmp_path / "nope.env")




# --- spend: count ONLY real, billed, outbound Tavily requests ---

TAV_OK = lambda usage=None, n=1: {"results": [{"url": f"https://t.com/{i}", "title": "T", "content": "x"}
                                              for i in range(n)], **({"usage": usage} if usage is not None else {})}


def _spend(monkeypatch, table, tavily=True, brave=False):
    monkeypatch.setattr(searcher, "TAVILY_API_KEY", "tk" if tavily else "")
    monkeypatch.setattr(searcher, "BRAVE_API_KEY", "bk" if brave else "")
    fake = _router(table)
    monkeypatch.setattr(searcher, "_http_get", fake)
    return fake


def test_spend_uses_credits_reported_by_tavily(monkeypatch):
    _spend(monkeypatch, {"api.tavily.com": (200, TAV_OK({"credits": 2}))})
    assert searcher.search_with_diagnostics("blade runner composer")[1]["credits"] == 2


def test_spend_defaults_to_one_when_tavily_omits_usage(monkeypatch):
    _spend(monkeypatch, {"api.tavily.com": (200, TAV_OK())})
    assert searcher.search_with_diagnostics("blade runner composer")[1]["credits"] == 1


def test_spend_counts_a_billed_search_with_zero_results(monkeypatch):
    _spend(monkeypatch, {"api.tavily.com": (200, TAV_OK({"credits": 1}, n=0)),
                         "html.duckduckgo.com": (200, DDG_HTML)})
    results, diag = searcher.search_with_diagnostics("vangelis blade runner")
    assert diag["credits"] == 1                      # the Tavily call went out and was billed
    assert diag["backend"] == "ddg"                  # ...and we fell through for results


@pytest.mark.parametrize("status", [401, 403, 429, 432, 500])
def test_spend_zero_for_failed_tavily_requests(monkeypatch, status):
    _spend(monkeypatch, {"api.tavily.com": (status, b"{}"), "html.duckduckgo.com": (200, DDG_HTML)})
    assert searcher.search_with_diagnostics("vangelis blade runner")[1]["credits"] == 0


def test_spend_zero_for_transport_error(monkeypatch):
    monkeypatch.setattr(searcher, "TAVILY_API_KEY", "tk")
    def boom(url, headers=None, data=None): raise OSError("connection refused")
    monkeypatch.setattr(searcher, "_http_get", boom)
    assert searcher.search_with_diagnostics("vangelis blade runner")[1]["credits"] == 0


def test_spend_zero_on_cache_hit(monkeypatch):
    fake = _spend(monkeypatch, {"api.tavily.com": (200, TAV_OK({"credits": 1}))})
    assert searcher.search_with_diagnostics("blade runner composer")[1]["credits"] == 1
    assert searcher.search_with_diagnostics("blade runner composer")[1]["credits"] == 0
    assert len(fake.calls) == 1


def test_spend_zero_for_non_tavily_backends(monkeypatch):
    _spend(monkeypatch, {"api.search.brave.com": (200, {"web": {"results": [
        {"url": "https://b.com", "title": "B", "description": "d"}]}})},
        tavily=False, brave=True)
    r, d = searcher.search_with_diagnostics("blade runner composer")
    assert d["backend"] == "brave" and d["credits"] == 0      # Brave is not Tavily spend
    searcher._QUERY_CACHE.clear()
    _spend(monkeypatch, {"html.duckduckgo.com": (200, DDG_HTML)}, tavily=False)
    assert searcher.search_with_diagnostics("vangelis blade runner")[1]["credits"] == 0


def test_tavily_request_asks_for_usage(monkeypatch):
    fake = _spend(monkeypatch, {"api.tavily.com": (200, TAV_OK({"credits": 1}))})
    searcher.search_with_diagnostics("blade runner composer")
    assert json.loads(fake.last_data)["include_usage"] is True
