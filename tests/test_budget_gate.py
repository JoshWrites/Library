"""research() must refuse, with instructions for the model, when budget is gone."""
from __future__ import annotations

import time
from library import server
from library.budget import Budget


def _exhausted(tmp_path, kind):
    b = Budget(tmp_path / "b.json", monthly_credits=1 if kind == "spend" else 99,
               max_calls=1 if kind == "rate" else 99, window_sec=600)
    b.charge(1) if kind == "spend" else b.record_call()
    return b


def _no_search(*a, **k):
    raise AssertionError("search must not run when budget is exhausted")


def test_exhausted_budget_blocks_before_any_search(monkeypatch, tmp_path):
    for kind in ("spend", "rate"):
        monkeypatch.setattr(server, "_budget", _exhausted(tmp_path / kind, kind))
        monkeypatch.setattr(server, "search_with_diagnostics", _no_search)
        r = server.research("anything at all here")
        assert r["layer"] == "error" and r["code"] == "budget_exhausted"
        assert r["can_escalate"] is False
        assert r["budget"]["kind"] == kind
        text = r["next_step"].lower()
        # model is told to ask the user, offering both options, and NOT to proceed alone
        assert "tell the user" in text and "search" in text and "later" in text
        assert "do not" in text


def test_within_budget_charges_credits_and_counts_call(monkeypatch, tmp_path):
    b = Budget(tmp_path / "b.json", monthly_credits=10, max_calls=5, window_sec=600)
    monkeypatch.setattr(server, "_budget", b)
    monkeypatch.setattr(server, "search_with_diagnostics",
                        lambda q: ([], {"backend": "", "credits": 1,
                                        "unresponsive_engines": [], "errors": []}))
    r = server.research("anything at all here")       # empty results -> error layer
    assert r["layer"] == "error" and r.get("code") != "budget_exhausted"
    s = b._load()
    assert s["credits"] == 1 and len(s["calls"]) == 1


def test_short_wait_is_paced_and_flagged(monkeypatch, tmp_path):
    class C:                                   # fake clock whose sleep() advances time
        t = time.time()
        def __call__(self): return self.t
        def sleep(self, s): self.t += s; slept.append(s)
    slept: list = []
    c = C()
    b = Budget(tmp_path / "b.json", monthly_credits=99, max_calls=99,
               window_sec=600, min_gap_sec=15, clock=c)
    b.record_call()                            # a call "just now" -> ~15s gap
    real = b.acquire
    monkeypatch.setattr(b, "acquire", lambda max_wait=90: real(sleep=c.sleep, max_wait=max_wait))
    monkeypatch.setattr(server, "_budget", b)
    monkeypatch.setattr(server, "search_with_diagnostics",
                        lambda q: ([], {"backend": "", "credits": 0,
                                        "unresponsive_engines": [], "errors": []}))
    r = server.research("anything at all here")
    assert slept and 0 < sum(slept) <= 15
    assert r["paced"]["waited_sec"] >= 1 and "tell the user" in r["paced"]["note"].lower()


# --- cached_only: rank over already-fetched pages; free, no search, no slot ---

from library.cache import CachedEntry
from library.chunkers import Chunk


def _seed(server_mod):
    t = time.time()
    chunks = [Chunk(0, "Toy Story opened to $29.1 million in its first weekend.", (0, 10), {}),
              Chunk(1, "Rotten Tomatoes lists a 100% critics score.", (10, 20), {})]
    server_mod._cache.put(CachedEntry(entry_id="w_t", source="web", label="https://e.com/ts",
                                      chunks=chunks, embeddings=[[1.0, 0.0], [0.0, 1.0]],
                                      fetch_time=t))


def test_cached_only_ranks_cached_pages_without_searching_or_budget(monkeypatch, tmp_path):
    from library.cache import Cache
    monkeypatch.setattr(server, "_cache", Cache(ttl_sec=600))
    _seed(server)
    b = Budget(tmp_path / "b.json", monthly_credits=0, max_calls=0, window_sec=600)  # everything exhausted
    monkeypatch.setattr(server, "_budget", b)
    monkeypatch.setattr(server, "search_with_diagnostics", _no_search)
    monkeypatch.setattr(server, "embed_one", lambda q: [1.0, 0.0])
    r = server.research("opening weekend box office", return_chunks=True, cached_only=True)
    assert r["layer"] == "chunks"
    assert "29.1 million" in r["results"][0]["content"]
    assert r["results"][0]["metadata"]["url_or_path"] == "https://e.com/ts"
    assert b._load()["calls"] == []                      # no rate slot consumed
    assert b._load()["credits"] == 0                     # and no spend


def test_cached_only_with_empty_cache_says_so(monkeypatch):
    from library.cache import Cache
    monkeypatch.setattr(server, "_cache", Cache(ttl_sec=600))
    monkeypatch.setattr(server, "search_with_diagnostics", _no_search)
    r = server.research("anything at all here", cached_only=True)
    assert r["layer"] == "error" and "no cached pages" in r["error"].lower()


# --- summary path uses the dossier, with fallback ----------------------------

def _seed_with_text(server_mod):
    from library.cache import Cache
    server_mod._cache = Cache(ttl_sec=600)
    t = time.time()
    chunks = [Chunk(0, "Toy Story opened to $29.1 million.", (0, 10), {})]
    server_mod._cache.put(CachedEntry(entry_id="w_t", source="web", label="https://e.com/ts",
                                      chunks=chunks, embeddings=[[1.0, 0.0]], fetch_time=t,
                                      text="Toy Story opened to $29.1 million. More text."))


def test_summary_uses_dossier_when_available(monkeypatch):
    _seed_with_text(server)
    monkeypatch.setattr(server, "embed_one", lambda q: [1.0, 0.0])
    seen = {}
    def fake_build(question, pages, **kw):
        seen["pages"] = pages
        return {"layer": "summary", "query": question, "summary": "- ok", "facts": [], "quotes": [],
                "sources": [], "confidence": "high", "notes": "", "gaps": "", "can_escalate": True,
                "verification": {"facts_in": 1, "facts_kept": 1, "quotes_in": 0,
                                 "quotes_kept": 0, "model_check": "ok", "dropped": []}}
    monkeypatch.setattr(server._dossier, "build", fake_build)
    monkeypatch.setattr(server, "summarize", lambda *a, **k: (_ for _ in ()).throw(AssertionError("fallback used")))
    r = server.research("opening weekend", cached_only=True)
    assert r["layer"] == "findings" and r["check"] == "ok"
    p = seen["pages"][0]
    assert p["url"] == "https://e.com/ts" and "29.1" in p["text"] and p["hits"]


def test_falls_back_to_chunk_summary_when_dossier_unavailable(monkeypatch):
    from library.summarizer import SummaryResult
    _seed_with_text(server)
    monkeypatch.setattr(server, "embed_one", lambda q: [1.0, 0.0])
    monkeypatch.setattr(server._dossier, "build", lambda *a, **k: None)
    monkeypatch.setattr(server, "summarize",
                        lambda q, c: SummaryResult("chunk summary", [], "medium", ""))
    assert server.research("opening weekend", cached_only=True)["summary"] == "chunk summary"


def test_dossier_can_be_disabled(monkeypatch):
    from library.summarizer import SummaryResult
    _seed_with_text(server)
    monkeypatch.setattr(server, "embed_one", lambda q: [1.0, 0.0])
    monkeypatch.setattr(server, "DOSSIER_ENABLED", False)
    monkeypatch.setattr(server._dossier, "build", lambda *a, **k: (_ for _ in ()).throw(AssertionError("used")))
    monkeypatch.setattr(server, "summarize", lambda q, c: SummaryResult("old path", [], "medium", ""))
    assert server.research("opening weekend", cached_only=True)["summary"] == "old path"
