"""Dossier summarizer: let the small model READ the full pages.

Instead of summarizing the top few 400-char chunks, give the (stateless) model
the full text of the fetched pages, up to a prompt budget, and ask for the
evidence relevant to the question: concrete facts and verbatim quotes, each
tagged with its source. Every statement is then verified against its source
page (library.verify) and anything that does not check out is dropped before
the primary model sees it.

Prompt layout is sources-first, question-last, in a stable page order, so a
follow-up question over the same pages reuses the llama-server prompt cache.

build() returns a summary-layer dict, or None when the model is unreachable or
returns garbage (the caller then falls back to the chunk summarizer).
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Any, Callable

from .summarizer import LLAMA_MODEL, LLAMA_URL
from .verify import verify_fact, verify_quote

DOSSIER_TOKENS = int(os.environ.get("LIBRARY_DOSSIER_TOKENS") or 18000)
DOSSIER_TIMEOUT_SEC = int(os.environ.get("LIBRARY_DOSSIER_TIMEOUT_SEC") or 110)
MAX_OUT_TOKENS = 1400
_CHARS_PER_TOKEN = 4
WINDOW_RADIUS = 700          # chars of context kept around each hit when trimming

_SYSTEM = """\
You pull evidence out of numbered sources (S1, S2, ...) for another model that is waiting on
your answer. It tells you what it is looking for. Use ONLY what the sources say; add nothing
from memory. Output ONLY valid JSON, no fences, no prose:

{"findings": [{"text": "<what the source says>", "source": "S1", "verbatim": false}],
 "note": ""}

How to answer:
- Decide what from these sources would meet that need, and return exactly that, in whatever
  shape and amount the sources support. There is no template: return as many findings as
  the sources hold for it, and none when they hold nothing.
- A finding is one claim from one source, written as a self-contained sentence, with numbers
  and names copied exactly. Never merge sources, infer, or fill a gap with a guess.
- Set "verbatim": true only for a short passage copied character-for-character, when the
  exact wording matters; then "text" is that passage.
- Skip the irrelevant and never repeat a finding.
- "note": a few words, only if something the other model asked for is clearly not in the
  sources; otherwise leave it empty.
"""


def _chat(messages: list[dict], max_tokens: int, timeout: float) -> str:
    payload = {"model": LLAMA_MODEL, "messages": messages, "max_tokens": max_tokens,
               "temperature": 0.1, "stream": False, "cache_prompt": True}
    req = urllib.request.Request(LLAMA_URL, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def select_windows(text: str, hits: list[str], cap_chars: int) -> str:
    """Trim an over-long page to windows around the best-ranked chunks, in page order."""
    if len(text) <= cap_chars:
        return text
    spans: list[tuple[int, int]] = []
    used = 0
    for h in hits:                                   # hits arrive best-first
        i = text.find(h[:80])
        if i < 0:
            continue
        a, b = max(0, i - WINDOW_RADIUS), min(len(text), i + len(h) + WINDOW_RADIUS)
        if used + (b - a) > cap_chars:
            break
        spans.append((a, b)); used += b - a
    if not spans:
        return text[:cap_chars]
    spans.sort()
    merged = [list(spans[0])]
    for a, b in spans[1:]:
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return "\n[...]\n".join(text[a:b] for a, b in merged)


def _prompt(question: str, pages: list[dict], budget_tokens: int, looking_for: str = "") -> str:
    total = sum(len(p["text"]) for p in pages)
    cap_total = max(1000, budget_tokens * _CHARS_PER_TOKEN - 1500)
    parts = []
    for i, p in enumerate(pages, 1):
        if total <= cap_total:
            body = p["text"]
        else:                                        # share the budget by page size, floor 3K chars
            cap = max(3000, int(cap_total * len(p["text"]) / total))
            body = select_windows(p["text"], p.get("hits", []), cap)
        parts.append(f"=== S{i}: {p.get('title') or p['url']} ({p['url']}) ===\n{body}\n")
    need = (f"\nThe other model is looking for: {looking_for.strip()}\n" if looking_for.strip() else "")
    return "\n".join(parts) + f"\nQuestion: {question}\n{need}\nReturn JSON only."


def _parse(raw: str) -> dict | None:
    m = re.search(r"\{[\s\S]*\}", raw.strip())
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return d if isinstance(d, dict) else None


_WORD = re.compile(r"[a-z0-9]+")


def _is_dup(text: str, url: str, facts: list[dict]) -> bool:
    a = set(_WORD.findall(text.lower()))
    for f in facts:
        b = set(_WORD.findall(f["text"].lower()))
        if a and b and len(a & b) / len(a | b) >= 0.75:
            return True
    return False


def lean(out: dict) -> dict:
    """Compact machine-oriented form of a dossier result. Only the calling model reads
    it, so: no prose, no dropped-statement text, rows as arrays, sources listed once.
    findings rows are [source, text] or [source, text, "q"] for a verbatim passage."""
    num = {s["url_or_path"]: f"S{i}" for i, s in enumerate(out["sources"], 1)}
    used = {x["source_url"] for x in out["facts"] + out["quotes"]}
    v = out["verification"]
    res = {
        "layer": "findings", "confidence": out["confidence"],
        "src": {num[u]: u for u in num if u in used},
        "findings": [[num[f["source_url"]], f["text"]] for f in out["facts"]]
                    + [[num[q["source_url"]], q["text"], "q"] for q in out["quotes"]],
        "note": out.get("gaps", ""),
        "removed": len(v["dropped"]), "check": v["model_check"],
        "can_escalate": True,
    }
    if not res["findings"]:
        why = (f"all {res['removed']} candidate statements failed verification against the pages"
               if res["removed"] else "the pages held nothing for this need")
        res["note"] = f"{res['note']} ({why})".strip()
    if not res["note"]:
        del res["note"]
    return res


def build(question: str, pages: list[dict], chat: Callable | None = None,
          budget_tokens: int | None = None, checker: Callable | None = None,
          threshold: float = 0.97, looking_for: str = "") -> dict | None:
    """pages: [{url, title, text, hits}] in a stable order. See module docstring.

    checker(facts) -> [p_supported, ...] | None is the model-based layer 2 run after
    the exact-match checks; facts scoring below `threshold` are dropped. None (checker
    unreachable) keeps the exact-match-verified facts and says so in the result.
    """
    chat = chat or _chat
    msgs = [{"role": "system", "content": _SYSTEM},
            {"role": "user", "content": _prompt(question, pages, budget_tokens or DOSSIER_TOKENS, looking_for)}]
    try:
        parsed = _parse(chat(msgs, MAX_OUT_TOKENS, DOSSIER_TIMEOUT_SEC))
    except Exception:
        return None
    if parsed is None:
        return None

    by_id = {f"S{i}": p for i, p in enumerate(pages, 1)}
    dropped: list[dict[str, Any]] = []
    facts, quotes = [], []
    findings = [f for f in (parsed.get("findings") or []) if isinstance(f, dict)]
    raw_facts = [f for f in findings if f.get("verbatim") is not True]
    raw_quotes = [f for f in findings if f.get("verbatim") is True]

    for f in raw_facts:
        text, sid = str(f.get("text", "")).strip(), f.get("source")
        page = by_id.get(sid)
        if not text:
            continue
        if page is None:
            dropped.append({"text": text, "why": f"unknown source {sid}"}); continue
        ok, why = verify_fact(text, page["text"])
        if ok:
            if _is_dup(text, page["url"], facts):
                continue
            facts.append({"text": text, "source": sid, "source_url": page["url"]})
        else:
            dropped.append({"text": text, "why": why})

    model_check = "off"
    if checker is not None and facts:
        try:
            scores = checker(facts)
        except Exception:
            scores = None
        if scores is None:
            model_check = "unavailable"
        else:
            model_check = "ok"
            kept_facts = []
            for f, sc in zip(facts, scores):
                if sc >= threshold:
                    f["support"] = round(sc, 3); kept_facts.append(f)
                else:
                    dropped.append({"text": f["text"],
                                    "why": f"not supported by the source page (p={sc:.2f})"})
            facts = kept_facts

    for q in raw_quotes:
        text, sid = str(q.get("text", "")).strip(), q.get("source")
        page = by_id.get(sid)
        if not text:
            continue
        if page is None:
            dropped.append({"text": text, "why": f"unknown source {sid}"}); continue
        if verify_quote(text, page["text"]):
            quotes.append({"text": text, "source": sid, "source_url": page["url"]})
        else:
            dropped.append({"text": text, "why": f"quote not found verbatim in {sid}"})

    used = {x["source_url"] for x in facts + quotes}
    sources = [{"url_or_path": p["url"], "title": p.get("title") or p["url"],
                "used_for": "facts/quotes" if p["url"] in used else "read, nothing kept"}
               for p in pages]
    n_in, n_kept = len(raw_facts) + len(raw_quotes), len(facts) + len(quotes)
    if n_kept == 0 or (n_in and (n_in - n_kept) / n_in > 0.5):
        confidence = "low"
    elif len(facts) >= 4 and (n_in - n_kept) / max(n_in, 1) <= 0.15:
        confidence = "high"
    else:
        confidence = "medium"

    sid_num = {p["url"]: i for i, p in enumerate(pages, 1)}
    summary = "\n".join(f"- {f['text']} [S{sid_num[f['source_url']]}]" for f in facts)
    notes = str(parsed.get("note") or "").strip()
    if dropped:
        note = f"{len(dropped)} unverifiable statement(s) were removed."
        notes = f"{notes} {note}".strip()
    if model_check == "unavailable":
        notes = (f"{notes} Facts were checked against the pages by exact match only "
                 "(model check unavailable).").strip()

    return {
        "layer": "summary", "query": question, "summary": summary,
        "facts": facts, "quotes": quotes, "sources": sources,
        "confidence": confidence, "notes": notes, "gaps": str(parsed.get("note") or "").strip(),
        "verification": {"facts_in": len(raw_facts), "facts_kept": len(facts),
                         "quotes_in": len(raw_quotes), "quotes_kept": len(quotes),
                         "model_check": model_check, "dropped": dropped},
        "can_escalate": True,
    }
