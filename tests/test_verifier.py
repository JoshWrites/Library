"""Verifier sidecar contract, Library client, evidence lookup, dossier integration."""
from __future__ import annotations

import importlib.util
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from library import dossier, nli
from library.chunkers import Chunk
from library.cache import CachedEntry

SIDECAR = Path(__file__).parent.parent / "sidecar" / "verifier" / "server.py"


def _load_sidecar():
    spec = importlib.util.spec_from_file_location("verifier_sidecar", SIDECAR)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def sidecar(monkeypatch):
    mod = _load_sidecar()
    seen = []
    def fake_score(pairs):
        seen.extend(pairs)
        return [0.99 if "SUPPORTED" in p["evidence"] else 0.01 for p in pairs]
    monkeypatch.setattr(mod, "score_pairs", fake_score)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), mod.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    monkeypatch.setattr(nli, "VERIFIER_URL", url)
    yield url, seen
    srv.shutdown()


def _post(url, body, raw=False):
    data = body if raw else json.dumps(body).encode()
    req = urllib.request.Request(url + "/verify", data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_sidecar_scores_pairs_in_order(sidecar):
    url, _ = sidecar
    code, out = _post(url, {"pairs": [{"claim": "a", "evidence": "SUPPORTED text"},
                                      {"claim": "b", "evidence": "other"}]})
    assert code == 200 and out["scores"] == [0.99, 0.01]


def test_sidecar_health_and_bad_requests(sidecar):
    url, _ = sidecar
    assert json.loads(urllib.request.urlopen(url + "/health").read())["ok"] is True
    assert _post(url, {"pairs": []})[0] == 400
    assert _post(url, {"pairs": [{"claim": 1, "evidence": "x"}]})[0] == 400
    assert _post(url, b"not json", raw=True)[0] == 400
    assert _post(url, {"pairs": [{"claim": "c", "evidence": "e"}] * 65})[0] == 400


def test_sidecar_truncates_oversized_inputs(sidecar):
    url, seen = sidecar
    _post(url, {"pairs": [{"claim": "c" * 5000, "evidence": "e" * 50000}]})
    assert len(seen[0]["claim"]) == 1000 and len(seen[0]["evidence"]) == 6000


def test_client_returns_none_when_sidecar_down(monkeypatch):
    monkeypatch.setattr(nli, "VERIFIER_URL", "http://127.0.0.1:1")
    assert nli.score_pairs([{"claim": "c", "evidence": "e"}]) is None


def test_checker_sends_each_fact_with_its_own_pages_best_chunks(sidecar):
    url, seen = sidecar
    mk = lambda t: Chunk(0, t, (0, 1), {})
    entry = CachedEntry(entry_id="w", source="web", label="https://a.com", fetch_time=0,
                        chunks=[mk("noise one"), mk("SUPPORTED opening weekend figure"), mk("noise two"),
                                mk("noise three")],
                        embeddings=[[0, 1], [1, 0], [0, 1], [0, 1]])
    checker = nli.make_checker({"https://a.com": entry}, lambda q: [1, 0],
                               lambda a, b: a[0] * b[0] + a[1] * b[1], top_k=2)
    scores = checker([{"text": "It opened to $29.1 million.", "source_url": "https://a.com"}])
    assert scores == [0.99]
    assert "SUPPORTED opening weekend figure" in seen[0]["evidence"]
    assert seen[0]["claim"].startswith("It opened")


def test_checker_returns_none_for_unknown_source_page():
    checker = nli.make_checker({}, lambda q: [1], lambda a, b: 0)
    assert checker([{"text": "x", "source_url": "https://nowhere"}]) is None


# -- dossier integration ------------------------------------------------------

PAGE = "Toy Story opened to $29.1 million over its weekend. It won eight Annie Awards."
PAGES = [{"url": "https://a.com", "title": "A", "text": PAGE, "hits": []}]
OUT = {"facts": [{"text": "Toy Story opened to $29.1 million over its weekend.", "source": "S1"},
                 {"text": "It won eight Annie Awards.", "source": "S1"}], "quotes": [], "gaps": ""}


def _chat(m, n, t): return json.dumps(OUT)


def test_model_check_drops_low_scoring_facts_and_records_support():
    out = dossier.build("q", PAGES, chat=_chat, checker=lambda facts: [0.995, 0.40], threshold=0.97)
    assert [f["text"] for f in out["facts"]] == ["Toy Story opened to $29.1 million over its weekend."]
    assert out["facts"][0]["support"] == 0.995
    v = out["verification"]
    assert v["model_check"] == "ok" and v["facts_in"] == 2 and v["facts_kept"] == 1
    assert any("p=0.40" in d["why"] for d in v["dropped"])
    assert "Annie" not in out["summary"]


def test_checker_unavailable_keeps_exact_match_facts_and_says_so():
    out = dossier.build("q", PAGES, chat=_chat, checker=lambda facts: None)
    assert len(out["facts"]) == 2
    assert out["verification"]["model_check"] == "unavailable"
    assert "model check unavailable" in out["notes"]


def test_checker_exception_is_treated_as_unavailable():
    def boom(facts): raise RuntimeError("x")
    out = dossier.build("q", PAGES, chat=_chat, checker=boom)
    assert len(out["facts"]) == 2 and out["verification"]["model_check"] == "unavailable"


def test_no_checker_means_model_check_off():
    assert dossier.build("q", PAGES, chat=_chat)["verification"]["model_check"] == "off"
