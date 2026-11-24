"""SearxNG search and result ranking for Library.

query_variations()  -- deterministic keyword + prose variants for a question
search()            -- run queries against SearxNG, return raw result pool
rank_results()      -- deduplicate, score, and pick top-N from the pool

Configuration (env vars, all optional):
  LIBRARY_SEARXNG_URL  -- base URL of the local SearxNG instance.
                          Default: http://127.0.0.1:8888 (matches the
                          2gpu workstation stack's user-scope SearxNG
                          unit). Must be a SearxNG instance with the
                          JSON output format enabled.
  TAVILY_API_KEY       -- Tavily API key (tried first when set).
  Keys may also live in ~/.config/library/secrets.env (KEY=VALUE lines,
  chmod 600; override path with LIBRARY_SECRETS_FILE). Real env vars win.
  BRAVE_API_KEY        -- Brave Search API key. When set, Brave is tried
                          first. Brave's API terms forbid storing results
                          beyond transient use, so results are only held in
                          the short in-memory cache below, never on disk.
  LIBRARY_SEARCH_BACKENDS    -- comma list, order of preference.
                          Default: tavily,brave,ddg,searxng
  LIBRARY_SEARCH_VARIATIONS  -- query variants sent per backend (default 1).
                          Fewer requests keeps us under engine bot heuristics.

Backends: the first one that returns results wins; failures are recorded in
the diagnostics so callers can say *why* a search came back empty.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from lxml import html as lxml_html


SEARXNG_URL = os.environ.get("LIBRARY_SEARXNG_URL") or "http://127.0.0.1:8888"
SEARCH_TIMEOUT_SEC = 15
USER_AGENT = "library-mcp/0.1 (local research helper)"
SECRETS_FILE = pathlib.Path(os.environ.get("LIBRARY_SECRETS_FILE")
                            or "~/.config/library/secrets.env").expanduser()


def _load_secrets(path: pathlib.Path = SECRETS_FILE) -> None:
    """Load KEY=VALUE lines into os.environ without overriding real env vars.

    opencode launches Library without our keys, so they live in a 0600 file.
    Missing/unreadable file is fine; values are never logged.
    """
    try:
        text = path.read_text()
    except OSError:
        return
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))


_load_secrets()
BRAVE_API_KEY = os.environ.get("BRAVE_API_KEY", "")
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")
BACKENDS = tuple(b.strip() for b in
                 (os.environ.get("LIBRARY_SEARCH_BACKENDS") or "tavily,brave,ddg,searxng").split(",")
                 if b.strip())
SEARCH_VARIATIONS = max(1, int(os.environ.get("LIBRARY_SEARCH_VARIATIONS") or 1))

# Minimum seconds between requests to each backend (process-wide).
_MIN_INTERVAL = {"tavily": 1.0, "brave": 1.1, "ddg": 5.0, "searxng": 1.0}
_LAST_CALL: dict[str, float] = {}

# Short in-memory cache so a retried/duplicated question costs no new request.
# Idle TTL: each reuse resets the timer; unused for CACHE_TTL_SEC = purged.
# Deliberately not persisted (Brave API terms: transient use only).
CACHE_TTL_SEC = 600
_QUERY_CACHE: dict[tuple[str, str], tuple[float, list[dict[str, Any]]]] = {}

DOC_DOMAIN_BOOST = (
    "proxmox.com", "immich.app", "debian.org", "ubuntu.com",
    "kernel.org", "github.com", "docker.com", "traefik.io",
    "grafana.com", "prometheus.io",
)

_STOPWORDS = frozenset((
    "what", "which", "where", "when", "why", "how", "does", "do",
    "is", "are", "was", "were", "the", "this", "that", "with",
    "for", "from", "into", "about", "can", "should", "would",
    "and", "but", "not", "you", "your", "there", "their",
    "support", "supports",
))


def query_variations(question: str) -> list[str]:
    q = question.strip()
    words = re.findall(r"[\w-]+", q)
    keywords = [w for w in words if w.lower() not in _STOPWORDS and len(w) >= 3]
    variations: list[str] = []
    if len(keywords) >= 2:
        variations.append(" ".join(keywords[:8]))
    variations.append(q)
    seen: set[str] = set()
    return [v for v in variations if not (v in seen or seen.add(v))]


def _http_get(url: str, headers: dict[str, str] | None = None,
              data: bytes | None = None) -> tuple[int, bytes]:
    """GET (POST when data is given) -> (status, body). HTTP error statuses are returned."""
    req = urllib.request.Request(url, data=data,
                                 headers={"User-Agent": USER_AGENT, **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=SEARCH_TIMEOUT_SEC) as r:
            return getattr(r, "status", 200), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read() or b""


def _pace(backend: str) -> None:
    wait = _MIN_INTERVAL.get(backend, 0) - (time.monotonic() - _LAST_CALL.get(backend, -1e9))
    if wait > 0:
        time.sleep(wait)
    _LAST_CALL[backend] = time.monotonic()


class _Batch(list):
    """Results from one real outbound request, plus the credits it was billed."""
    credits: int = 0


class _BackendFailure(Exception):
    """Backend could not search; str() is the reason shown to callers."""


def _tavily(q: str) -> list[dict[str, Any]]:
    if not TAVILY_API_KEY:
        raise _BackendFailure("no API key")
    status, body = _http_get(
        "https://api.tavily.com/search",
        {"Content-Type": "application/json", "Authorization": f"Bearer {TAVILY_API_KEY}"},
        json.dumps({"query": q, "max_results": 10, "search_depth": "basic",
                    "include_usage": True}).encode())
    if status != 200:
        raise _BackendFailure(f"HTTP {status}")      # failed requests are not billed
    data = json.loads(body)
    batch = _Batch({"url": i.get("url", ""), "title": i.get("title", ""),
                    "content": i.get("content", "")} for i in data.get("results", []))
    # Billed credits as reported by Tavily; a 200 is a billed search, so default 1.
    reported = (data.get("usage") or {}).get("credits")
    batch.credits = int(reported) if isinstance(reported, (int, float)) else 1
    return batch


def _brave(q: str) -> list[dict[str, Any]]:
    if not BRAVE_API_KEY:
        raise _BackendFailure("no API key")
    url = "https://api.search.brave.com/res/v1/web/search?" + urllib.parse.urlencode(
        {"q": q, "count": 10})
    status, body = _http_get(url, {"Accept": "application/json",
                                   "X-Subscription-Token": BRAVE_API_KEY})
    if status != 200:
        raise _BackendFailure(f"HTTP {status}")
    items = json.loads(body).get("web", {}).get("results", [])
    return [{"url": i.get("url", ""), "title": i.get("title", ""),
             "content": i.get("description", "")} for i in items]


def _ddg(q: str) -> list[dict[str, Any]]:
    # html.duckduckgo.com is the endpoint whose robots.txt allows crawling.
    status, body = _http_get("https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": q}))
    text = body.decode("utf-8", "replace")
    if status == 202 or "bots use DuckDuckGo" in text:
        raise _BackendFailure("CAPTCHA")
    if status != 200:
        raise _BackendFailure(f"HTTP {status}")
    dom = lxml_html.fromstring(text)
    out = []
    for a in dom.xpath('//a[contains(@class,"result__a")]'):
        href = a.get("href", "")
        if "uddg=" in href:
            href = urllib.parse.parse_qs(urllib.parse.urlparse(href).query).get("uddg", [""])[0]
        if not href.startswith("http"):
            continue
        snip = a.xpath('ancestor::div[contains(@class,"result")][1]//a[contains(@class,"result__snippet")]')
        out.append({"url": href, "title": a.text_content().strip(),
                    "content": snip[0].text_content().strip() if snip else ""})
    return out


def _searxng(q: str) -> list[dict[str, Any]]:
    url = f"{SEARXNG_URL}/search?{urllib.parse.urlencode({'q': q, 'format': 'json'})}"
    status, body = _http_get(url)
    if status != 200:
        raise _BackendFailure(f"HTTP {status}")
    data = json.loads(body)
    results = data.get("results", [])
    if not results:
        engines = data.get("unresponsive_engines", [])
        if engines:
            raise _BackendFailure("no results; engines: " + ", ".join(
                f"{e[0]} ({e[1]})" for e in engines))
    return results


_BACKEND_FUNCS = {"tavily": _tavily, "brave": _brave, "ddg": _ddg, "searxng": _searxng}


def search_with_diagnostics(question: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Search via the configured backends; return (results, diagnostics).

    diagnostics:
      credits              -- Tavily credits billed by requests actually sent this call
      backend              -- which backend produced the results ("" if none)
      unresponsive_engines -- [[backend, reason], ...] for backends that failed
      errors               -- transport/parse exceptions (e.g. connection refused)
    Lets callers tell "search is blocked/down" from "no hits for this query".
    """
    unresponsive: list[list[str]] = []
    errors: list[str] = []
    credits = 0          # paid requests actually sent (cache hits and failures are free)
    queries = query_variations(question)[:SEARCH_VARIATIONS]
    for backend in BACKENDS:
        fn = _BACKEND_FUNCS.get(backend)
        if fn is None:
            continue
        if (backend == "brave" and not BRAVE_API_KEY) or (backend == "tavily" and not TAVILY_API_KEY):
            continue
        pool: list[dict[str, Any]] = []
        for q in queries:
            hit = _QUERY_CACHE.get((backend, q))
            if hit and time.monotonic() - hit[0] < CACHE_TTL_SEC:
                batch = hit[1]
                _QUERY_CACHE[(backend, q)] = (time.monotonic(), batch)   # idle timer resets
            else:
                _pace(backend)
                try:
                    batch = fn(q)
                except _BackendFailure as e:
                    unresponsive.append([backend, str(e)])
                    break
                except Exception as e:
                    errors.append(f"{backend}: {type(e).__name__}: {e}")
                    break
                credits += getattr(batch, "credits", 0)   # real Tavily request only
                _QUERY_CACHE[(backend, q)] = (time.monotonic(), batch)
            pool.extend(dict(r, _query_position=i) for i, r in enumerate(batch[:10]))
        if pool:
            return pool, {"backend": backend, "credits": credits,
                          "unresponsive_engines": unresponsive, "errors": errors}
    return [], {"backend": "", "credits": credits,
                "unresponsive_engines": unresponsive, "errors": errors}


def search(question: str) -> list[dict[str, Any]]:
    """Run all query variations and return the pooled result list."""
    return search_with_diagnostics(question)[0]


def rank_results(results: list[dict[str, Any]], question: str, max_n: int) -> list[dict[str, Any]]:
    q_tokens = {w.lower() for w in re.findall(r"\w+", question) if len(w) >= 4}
    seen_urls: set[str] = set()
    scored: list[tuple[float, dict[str, Any]]] = []

    for r in results:
        url = r.get("url", "")
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)

        host = urllib.parse.urlparse(url).netloc.lower()
        title = (r.get("title") or "").lower()
        score = float(r.get("_query_position", 99))

        if any(dom in host for dom in DOC_DOMAIN_BOOST):
            score -= 5.0

        t_tokens = {w for w in re.findall(r"\w+", title) if len(w) >= 4}
        overlap = len(q_tokens & t_tokens)
        score -= 2.0 * overlap
        boosted = any(dom in host for dom in DOC_DOMAIN_BOOST)
        if overlap == 0 and not boosted:
            # Title shares nothing with the question. Keep it only if the
            # snippet does; otherwise it is search-engine noise (a degraded
            # engine can return unrelated pages) and summarizing it would
            # produce a confident answer about the wrong topic.
            c_tokens = {w for w in re.findall(r"\w+", (r.get("content") or "").lower())
                        if len(w) >= 4}
            if q_tokens and not (q_tokens & c_tokens):
                continue
            score += 20.0

        scored.append((score, r))

    scored.sort(key=lambda x: x[0])
    return [r for _, r in scored[:max_n]]
