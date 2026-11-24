"""Dossier summarizer: full-page read -> facts+quotes -> deterministic verification."""
from __future__ import annotations

import json

from library import dossier

PAGE1 = ("Toy Story opened to $29.1 million over its three-day weekend. It holds a 100% score "
         "on Rotten Tomatoes based on 163 reviews. Roger Ebert wrote that it “takes apart "
         "the universe of cinematic visuals and puts it back together again.”")
PAGE2 = "Richard Corliss of Time called it the year's most inventive comedy. It won eight Annie Awards."
PAGES = [{"url": "https://a.com/1", "title": "A", "text": PAGE1, "hits": []},
         {"url": "https://b.com/2", "title": "B", "text": PAGE2, "hits": []}]


def _fake(payload):
    def chat(messages, max_tokens, timeout):
        chat.seen = messages
        return payload if isinstance(payload, str) else json.dumps(payload)
    return chat


GOOD = {"findings": [
    {"text": "Toy Story opened to $29.1 million over its three-day weekend.", "source": "S1"},
    {"text": "It holds a 100% score on Rotten Tomatoes from 163 reviews.", "source": "S1"},
    {"text": "It won eight Annie Awards.", "source": "S2"},
    {"text": "It opened to $39.1 million.", "source": "S1"},                      # wrong number
    {"text": "Gene Siskel gave it two thumbs up.", "source": "S2"},               # unknown name
    {"text": "Something about S9.", "source": "S9"},                              # unknown source id
    {"text": "takes apart the universe of cinematic visuals", "source": "S1", "verbatim": True},
    {"text": "the greatest animated film ever made", "source": "S1", "verbatim": True},      # invented
    {"text": "the year's most inventive comedy", "source": "S1", "verbatim": True},          # real, wrong page
], "note": "Modern critical consensus not covered."}


def test_verified_content_kept_and_bad_content_dropped():
    out = dossier.build(  "Toy Story reception?", PAGES, chat=_fake(GOOD))
    kept = [f["text"] for f in out["facts"]]
    assert len(kept) == 3 and not any("39.1" in t or "Siskel" in t for t in kept)
    assert [q["text"] for q in out["quotes"]] == ["takes apart the universe of cinematic visuals"]
    v = out["verification"]
    assert (v["facts_in"], v["facts_kept"], v["quotes_in"], v["quotes_kept"]) == (6, 3, 3, 1)
    assert {d["why"].split()[0] for d in v["dropped"]} >= {"number", "name", "unknown", "quote"}


def test_summary_text_is_built_only_from_verified_facts():
    out = dossier.build("Toy Story reception?", PAGES, chat=_fake(GOOD))
    assert "$29.1 million" in out["summary"] and "39.1" not in out["summary"]
    assert out["layer"] == "summary" and out["can_escalate"] is True
    assert "Modern critical consensus" in out["notes"]
    assert {s["url_or_path"] for s in out["sources"]} == {"https://a.com/1", "https://b.com/2"}
    assert all(f["source_url"].startswith("https://") for f in out["facts"])


def test_fenced_json_is_accepted():
    out = dossier.build("q", PAGES, chat=_fake("```json\n" + json.dumps(GOOD) + "\n```"))
    assert out and out["verification"]["facts_kept"] == 3


def test_model_failure_or_garbage_returns_none_for_fallback():
    def boom(messages, max_tokens, timeout): raise OSError("server down")
    assert dossier.build("q", PAGES, chat=boom) is None
    assert dossier.build("q", PAGES, chat=_fake("not json at all")) is None


def test_confidence_reflects_how_much_survived():
    out = dossier.build("q", PAGES, chat=_fake({"findings": [{"text": "It opened to $1 million.", "source": "S1"}]}))
    assert out["confidence"] == "low" and out["verification"]["facts_kept"] == 0


def test_prompt_has_sources_first_question_last_in_stable_order():
    chat = _fake(GOOD)
    dossier.build("my question here", PAGES, chat=chat)
    user = chat.seen[-1]["content"]
    assert user.index("=== S1") < user.index("=== S2") < user.index("my question here")
    assert user.rstrip().endswith("my question here") or "Return JSON only" in user.split("my question here")[-1]


def test_oversized_pages_are_trimmed_around_the_best_chunks():
    filler = "Lorem ipsum dolor sit amet. " * 4000          # ~112K chars
    needle = "The film grossed $373,554,033 worldwide."
    text = filler[:60000] + needle + filler[:60000]
    pages = [{"url": "https://big.com", "title": "Big", "text": text, "hits": [needle]}]
    chat = _fake({"findings": []})
    dossier.build("gross?", pages, chat=chat, budget_tokens=4000)    # ~16K chars
    sent = chat.seen[-1]["content"]
    assert needle in sent and len(sent) < 24000


def test_small_pages_are_sent_whole():
    chat = _fake({"findings": []})
    dossier.build("q", PAGES, chat=chat)
    sent = chat.seen[-1]["content"]
    assert PAGE1 in sent and PAGE2 in sent


def test_lean_form_is_compact_and_machine_oriented():
    import json as _json
    out = dossier.build("q", [{"url": "https://a.com", "title": "A", "text": "In 1995 it made $29.1 million. In 1995 it made $29.1 million!", "hits": []}],
                        chat=lambda m, n, t: _json.dumps({"findings": [
                            {"text": "In 1995 it made $29.1 million.", "source": "S1"},
                            {"text": "In 1995 it made $29.1 million!", "source": "S1"},
                            {"text": "In 1995 it made", "source": "S1", "verbatim": True}],
                            "note": "no reviews"}))
    lean = dossier.lean(out)
    assert lean["layer"] == "findings"
    assert lean["findings"] == [["S1", "In 1995 it made $29.1 million."], ["S1", "In 1995 it made", "q"]]
    assert lean["src"] == {"S1": "https://a.com"} and lean["note"] == "no reviews"
    assert "summary" not in lean and "verification" not in lean and lean["removed"] == 0


def test_looking_for_reaches_the_summarizer_and_empty_findings_are_valid():
    seen = {}
    def chat(m, n, t):
        seen["user"] = m[1]["content"]; return json.dumps({"findings": []})
    out = dossier.build("q", PAGES, chat=chat, looking_for="release-era box office only")
    assert "looking for: release-era box office only" in seen["user"]
    assert out["facts"] == [] and "summary" not in dossier.lean(out)


def test_empty_findings_always_explain_themselves():
    pg = [{"url": "https://a.com", "title": "A", "text": "It opened big.", "hits": []}]
    nothing = dossier.lean(dossier.build("q", pg, chat=lambda m, n, t: json.dumps({"findings": []})))
    assert "held nothing" in nothing["note"]
    bad = dossier.lean(dossier.build("q", pg, chat=lambda m, n, t: json.dumps(
        {"findings": [{"text": "It opened to $9 million.", "source": "S1"}]})))
    assert "failed verification" in bad["note"] and bad["removed"] == 1
