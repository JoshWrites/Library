"""Deterministic, model-free checks that dossier statements appear in a page.

Layer 0 of hallucination protection. Cheap and exact:
  verify_quote -- a quotation must occur verbatim (modulo whitespace, case,
                  typographic punctuation, and "..." gaps) in the source page
  verify_fact  -- every number and every proper name in a statement must occur
                  in the source page (rounded scaled figures like "$373.6
                  million" may match an exact page figure within 1%)

Statements with no checkable literals pass this layer; judging those is the
job of the model-based verifier.
"""
from __future__ import annotations

import re

_PUNCT = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                        "–": "-", "—": "-", " ": " "})
_SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
_NUM = re.compile(r"(?<![\w.])\$?(\d[\d,]*(?:\.\d+)?)(?:\s*(thousand|million|billion|trillion))?",
                  re.IGNORECASE)
_NAME = re.compile(r"\b[A-Z][A-Za-z'’-]{2,}\b")
_NOT_NAMES = frozenset("""the and but for with that this these those from into over under about after before
 when while where which who whom whose what why how its his her their our your not all any some
 monday tuesday wednesday thursday friday saturday sunday january february march april may june july
 august september october november december""".split())


def _norm(s: str) -> str:
    s = s.translate(_PUNCT).casefold()
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def verify_quote(quote: str, page: str, min_len: int = 12) -> bool:
    parts = [p for p in re.split(r"\s*(?:\.\.\.|…)\s*", quote) if p.strip()]
    if not parts:
        return False
    hay = _norm(page)
    pos = 0
    for part in parts:
        needle = _norm(part).strip(" .,;:!?\"'")
        if len(needle) < min_len:
            return False
        i = hay.find(needle, pos)
        if i < 0:
            return False
        pos = i + len(needle)
    return True


def _page_values(page: str) -> tuple[set[str], list[float]]:
    text = re.sub(r"(?<=\d),(?=\d{3})", "", page.translate(_PUNCT))
    raw = set(re.findall(r"\d+(?:\.\d+)?", text))
    vals = []
    for m in _NUM.finditer(page.translate(_PUNCT)):
        v = float(m.group(1).replace(",", ""))
        if m.group(2):
            v *= _SCALES[m.group(2).lower()]
        vals.append(v)
    return raw, vals


def _number_ok(num: str, scale: str | None, raw: set[str], vals: list[float]) -> bool:
    clean = num.replace(",", "")
    if not scale and clean in raw:
        return True
    value = float(clean) * (_SCALES[scale.lower()] if scale else 1)
    if not scale and value < 1000:
        return False                     # small bare numbers must match exactly
    return any(v and abs(v - value) / max(abs(v), abs(value)) <= 0.01 for v in vals) \
        or (scale is not None and clean in raw)


def verify_fact(fact: str, page: str) -> tuple[bool, str]:
    raw, vals = _page_values(page)
    for m in _NUM.finditer(fact.translate(_PUNCT)):
        if not _number_ok(m.group(1), m.group(2), raw, vals):
            return False, f"number {m.group(1)}{' ' + m.group(2) if m.group(2) else ''} not found in source"
    hay = _norm(page)
    for m in _NAME.finditer(fact):
        word = re.sub(r"['\u2019]s$", "", m.group(0))      # possessive: TIME's -> TIME
        before = fact[:m.start()].rstrip()
        if not before or before[-1] in ".!?:;\"\u201c(":      # sentence-initial: just capitalisation
            continue
        if word.casefold() in _NOT_NAMES:
            continue
        if not re.search(r"\b" + re.escape(_norm(word)) + r"\b", hay):
            return False, f"name {word} not found in source"
    return True, ""
