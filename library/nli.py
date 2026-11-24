"""Client for the verifier sidecar + evidence lookup for dossier facts.

make_checker() returns a function that, for each (fact, source page), finds the
page's best-matching chunks with the cached embeddings and asks the sidecar how
well that evidence supports the fact. Returns None when the sidecar is
unreachable so callers can degrade gracefully (exact-match checks still apply).

Env: LIBRARY_VERIFIER_URL (default http://127.0.0.1:11440)
     LIBRARY_VERIFY_THRESHOLD (default 0.97)  facts scoring below are dropped
     LIBRARY_VERIFY (default 1; 0 disables the model check)
"""
from __future__ import annotations

import json
import os
import urllib.request
from typing import Any, Callable

VERIFIER_URL = (os.environ.get("LIBRARY_VERIFIER_URL") or "http://127.0.0.1:11440").rstrip("/")
THRESHOLD = float(os.environ.get("LIBRARY_VERIFY_THRESHOLD") or 0.97)
ENABLED = (os.environ.get("LIBRARY_VERIFY") or "1") != "0"
TIMEOUT_SEC = 60


def score_pairs(pairs: list[dict]) -> list[float] | None:
    try:
        req = urllib.request.Request(
            VERIFIER_URL + "/verify", data=json.dumps({"pairs": pairs}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=TIMEOUT_SEC) as r:
            scores = json.loads(r.read())["scores"]
        return scores if len(scores) == len(pairs) else None
    except Exception:
        return None


def make_checker(entry_by_url: dict[str, Any], embed_one: Callable, cosine: Callable,
                 top_k: int = 3) -> Callable[[list[dict]], list[float] | None]:
    def checker(facts: list[dict]) -> list[float] | None:
        if not facts:
            return []
        pairs = []
        for f in facts:
            entry = entry_by_url.get(f["source_url"])
            if entry is None or not entry.chunks:
                return None
            qv = embed_one(f["text"])
            order = sorted(range(len(entry.chunks)),
                           key=lambda i: -cosine(qv, entry.embeddings[i]))[:top_k]
            evidence = "\n---\n".join(entry.chunks[i].content for i in sorted(order))
            pairs.append({"claim": f["text"], "evidence": evidence})
        return score_pairs(pairs)
    return checker
