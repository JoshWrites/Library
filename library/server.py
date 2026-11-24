#!/usr/bin/env python3
"""Library MCP server.

Four active tools:

  research(question, max_sources, return_chunks, force_refresh)
    -> summary layer (default) or chunk layer (return_chunks=True)
    Web acquisition: SearxNG search -> fetch -> chunk -> embed -> rank -> summarize

  read_file(path, query, return_chunks)
    -> summary layer (default) or chunk layer (return_chunks=True)
    Local acquisition: read file -> chunk -> embed -> rank -> summarize

  convert(src_path, dest_path, output_format, overwrite)
    -> {src_path, dest_path, output_format, bytes}
    Binary doc -> text format on disk via the docling-serve sidecar.

  export(src_path, dest_path, output_format, overwrite)
    -> {src_path, dest_path, output_format, bytes}
    Markdown -> binary format (docx/pdf/odt/etc.) on disk via pandoc.

A fifth tool, context_usage, is implemented but its @mcp.tool()
decorator is commented out. Zed's ACP-beta context-window indicator
renders the same information in the UI without burning a tool call.
Re-enable by uncommenting the decorator if the UI surface ever
regresses; see the comment block above the function for details.

Skill loading is handled by opencode's native skill tool, gated through
opencode's permission system. Library does not expose a skill tool.

Escalation protocol (primary carries round count) -- applies to research
and read_file:
  - Call with return_chunks=False first (summary layer, can_escalate=True)
  - Call again with return_chunks=True if summary is insufficient (same round)
  - A new/refined query starts a new round (max 3 rounds per topic)
  - After 3 rounds on a topic without sufficient result: fetch directly
  - A new topic always starts at round 1
"""

from __future__ import annotations

import json
import os
import sys
import functools
import inspect
import time
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from .cache import Cache, CachedEntry, make_file_id, make_web_id
from .chunkers import chunk as chunk_file, chunk_document
from .converters import (
    ConversionError,
    OUTPUT_FORMATS as DOCLING_OUTPUT_FORMATS,
    convert_to_disk,
    convert_to_markdown,
    is_supported as is_binary_doc,
)
from .exporters import EXPORT_FORMATS, ExportError, export_to_disk
from .embedder import EmbedderError, cosine_similarity, embed_batch, embed_one
from .fetcher import FetchError, fetch_and_extract
from .opencode_state import get_active_session_state
from . import dossier as _dossier
from . import nli as _nli
from .budget import Budget
from .searcher import search_with_diagnostics, rank_results
from .summarizer import summarize


# ── Configuration ────────────────────────────────────────────────────────────

DEFAULT_MAX_SOURCES = 5
DEFAULT_TOP_K = 5
_EMBED_BATCH = 16


# ── Logging ──────────────────────────────────────────────────────────────────

def _log(event: str, **fields: Any) -> None:
    line = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "event": event, **fields}
    print(json.dumps(line), file=sys.stderr, flush=True)


# ── Shared pipeline helpers ───────────────────────────────────────────────────

_cache = Cache(ttl_sec=float(os.environ.get("LIBRARY_CACHE_IDLE_TTL_SEC") or 600))
_budget = Budget.from_env()


def _embed_chunks(contents: list[str]) -> list[list[float]]:
    vectors: list[list[float]] = []
    for i in range(0, len(contents), _EMBED_BATCH):
        batch = contents[i: i + _EMBED_BATCH]
        vectors.extend(embed_batch(batch))
    return vectors


def _error(msg: str) -> dict:
    return {"layer": "error", "error": msg, "can_escalate": False}


DOSSIER_ENABLED = (os.environ.get("LIBRARY_DOSSIER") or "1") != "0"


def _dossier_pages(all_chunks, source_map, top_idx_all, entry_by_url) -> list[dict]:
    """Full pages (stable fetch order) with their best-ranked chunk texts, for the dossier."""
    hits: dict[str, list[str]] = {}
    for _, i in top_idx_all[:60]:                       # best-first
        hits.setdefault(source_map[i]["url_or_path"], []).append(all_chunks[i].content)
    pages = []
    for url, entry in sorted(entry_by_url.items(), key=lambda kv: kv[1].fetch_time):
        if not getattr(entry, "text", ""):
            return []                                   # a legacy entry without text: use chunks
        pages.append({"url": url, "title": source_map[next(
            k for k, m in enumerate(source_map) if m["url_or_path"] == url)]["title"],
            "text": entry.text, "hits": hits.get(url, [])})
    return pages


def _budget_error(blocked: dict) -> dict:
    """Search budget gone: tell the model to ask the user rather than carry on."""
    mins = max(1, blocked["resets_in_sec"] // 60)
    when = f"about {mins} minute(s)" if mins < 120 else f"about {mins // 60} hour(s)"
    return {
        "layer": "error",
        "code": "budget_exhausted",
        "error": f"Library search is not available right now: {blocked['reason']}. "
                 f"It frees up in {when} (around {blocked['resets_at']}).",
        "can_escalate": False,
        "budget": blocked,
        "next_step": (
            "Tell the user plainly that Library search is not available right now and "
            "why, then offer exactly two options: (1) you search for it yourself with "
            "webfetch (less efficient, uses more context), or (2) come back to this "
            "question later once Library is available again. Do NOT retry "
            "library_research and do NOT start searching on your own until the user "
            "chooses."),
    }


def _search_failure_message(diag: dict) -> str:
    """Explain an empty search: which backends failed and why."""
    parts = [f"{e[0]} ({e[1]})" for e in diag.get("unresponsive_engines") or []]
    parts += diag.get("errors") or []
    if parts:
        return ("Search returned no results; backends failed: " + "; ".join(parts)
                + ". Retrying immediately will not help; use webfetch on a known "
                "URL or try again later.")
    return "Search returned no results for this query"


# ── MCP tools ─────────────────────────────────────────────────────────────────

mcp = FastMCP("library")


def _paced(fn):
    """Take a search slot before running: pace if the wait is short, refuse if not.

    Pacing is what lets a many-call workflow (e.g. a deep-research run) share
    the budget: it just takes longer. The response carries a `paced` note so
    the model can tell the user what is happening.
    """
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if sig.bind(*args, **kwargs).arguments.get("cached_only"):
            return fn(*args, **kwargs)     # reads local cache only: no search, no budget
        max_wait = float(os.environ.get("LIBRARY_BUDGET_MAX_WAIT_SEC") or 90)
        blocked, waited = _budget.acquire(max_wait=max_wait)
        if blocked:
            _log("budget_blocked", kind=blocked["kind"], reason=blocked["reason"])
            return _budget_error(blocked)
        if waited > 0:
            _log("paced", waited_sec=round(waited, 1))
        result = fn(*args, **kwargs)
        if waited > 0 and isinstance(result, dict):
            result["paced"] = {
                "waited_sec": round(waited),
                "note": f"Library paused {round(waited)}s before searching to stay "
                        "within its search budget. Tell the user briefly that searches "
                        "are being paced and why, so a slow run is not mistaken for "
                        "a hang."}
        return result
    return wrapper


@mcp.tool()
@_paced
def research(
    question: str,
    max_sources: int = DEFAULT_MAX_SOURCES,
    return_chunks: bool = False,
    force_refresh: bool = False,
    cached_only: bool = False,
    looking_for: str = "",
) -> dict:
    """Answer a research question from the web, with cited sources.

    looking_for: optional, in your own words, what you need from the sources for THIS
    question (e.g. "release-era box office and review scores, and current critic
    standing"). The reader tailors what it returns to it. Say what you need, not a
    format; it returns only what the sources actually contain.

    Use this for a question, or a few related questions (up to ~3), that need
    information from several web sources: facts, comparisons, history,
    reception/opinion, current docs. It searches, fetches and ranks pages and
    returns a short sourced answer, so it costs far less context than reading
    pages yourself. For a broad multi-part topic that needs a written report
    (4+ separate sub-questions), use the deep-research skill and have its
    researchers call this tool for their searching. Searches are paced and
    budgeted; if a response says `paced`, tell the user why it is slow.

    Returns a summary by default. If the summary is insufficient, call again
    with return_chunks=True to get the ranked raw chunks (same round -- does
    not count toward the 3-round limit).

    Escalation protocol:
      Round 1: research(question)                       -> summary
               research(question, return_chunks=True)   -> chunks (same round)
      Round 2: research(refined_question)               -> summary
      Round 3: research(further_refined_question)       -> summary
      After 3 rounds without sufficient result: fetch directly (last resort).
      A new topic always resets to round 1.

    force_refresh=True bypasses the cache and re-fetches all sources. Use
    only when instructed by the user -- the user is a more reliable judge of
    staleness than the primary model, which never sees the raw source.

    Args:
        question: Research question in plain English.
        max_sources: Number of sources to fetch and consult (default 5, max 8).
        return_chunks: If True, return ranked chunks instead of summary.
        force_refresh: If True, bypass cache and re-fetch all sources.
        cached_only: If True, do NOT search: rank this question over the pages
            already fetched by earlier calls (kept ~10 min after last use).
            Free (no search credit, no rate slot). Use with return_chunks=True
            for exact figures/quotes after a summary call, even with a
            reworded question.

    Returns:
        Findings layer (web research): {"layer": "findings", "confidence": ..., "src": {"S1": url}, "findings": [[src, text] or [src, text, "q"] for a verbatim passage], "note"?: ..., "removed": N, "check": ..., "can_escalate": true}. Findings are checked against the fetched pages, not against the truth. (Fallback summary layer: {"layer": "summary", "query": ..., "summary": ...,
                        "sources": [...], "confidence": ..., "notes": ..., "can_escalate": true}
        Chunk layer:   {"layer": "chunks", "query": ..., "results": [...], "can_escalate": false}
        Error layer:   {"layer": "error", "error": ..., "can_escalate": false}
    """
    max_sources = max(1, min(int(max_sources), 8))
    t0 = time.time()
    _log("research_start", question=question, max_sources=max_sources,
         return_chunks=return_chunks, force_refresh=force_refresh)

    all_chunks: list = []
    all_embeddings: list = []
    source_map: list[dict] = []
    entry_by_url: dict[str, Any] = {}

    if cached_only:
        # Rank the question over pages already fetched (and not yet idle-expired).
        # No search, no credit, no rate slot; every page used gets its timer reset.
        for entry in _cache.web_entries():
            entry_by_url[entry.label] = entry
            all_chunks.extend(entry.chunks)
            all_embeddings.extend(entry.embeddings)
            source_map.extend([{"url_or_path": entry.label, "title": entry.label}]
                              * len(entry.chunks))
        if not all_chunks:
            return _error("No cached pages to search: none fetched yet, or they expired "
                          "after 10 minutes unused. Run a normal library_research call "
                          "first.")
        _log("cached_only", pages=len({m["url_or_path"] for m in source_map}))
    else:
        all_results, search_diag = search_with_diagnostics(question)
        _budget.charge(search_diag.get("credits", 0))
        _log("search_done", backend=search_diag.get("backend"),
             credits=search_diag.get("credits", 0))
        if not all_results:
            _log("search_empty", **search_diag)
            return _error(_search_failure_message(search_diag))

        picked = rank_results(all_results, question, max_sources)
        if not picked:
            _log("search_irrelevant", pool=len(all_results), **search_diag)
            return _error("Search returned results but none were relevant to the "
                          "question; refine the query or use webfetch on a known URL")
        _log("picked", count=len(picked), urls=[p.get("url") for p in picked])

        for r in picked:
            url = r.get("url", "")
            if not url:
                continue

            cached = None if force_refresh else _cache.get_by_label(url)

            if cached is not None:
                _log("web_cache_hit", url=url)
                entry = cached
            else:
                try:
                    title, text = fetch_and_extract(url)
                except FetchError as e:
                    _log("fetch_error", url=url, error=str(e))
                    continue

                _, chunks = chunk_file(url + ".md", text)
                try:
                    embeddings = _embed_chunks([c.content for c in chunks])
                except EmbedderError as e:
                    _log("embed_error", url=url, error=str(e))
                    continue

                fetch_time = time.time()
                entry_id = make_web_id(url, fetch_time)
                entry = CachedEntry(
                    entry_id=entry_id,
                    source="web",
                    label=url,
                    chunks=chunks,
                    embeddings=embeddings,
                    fetch_time=fetch_time,
                    text=text,
                )
                _cache.put(entry)
                _log("web_cached", url=url, entry_id=entry_id, n_chunks=len(chunks))

            entry_by_url[url] = entry
            all_chunks.extend(entry.chunks)
            all_embeddings.extend(entry.embeddings)
            source_map.extend([{"url_or_path": url, "title": r.get("title", url)}] * len(entry.chunks))

    if not all_chunks:
        return _error("no sources could be fetched or embedded")

    try:
        query_vec = embed_one(question)
    except EmbedderError as e:
        return _error(f"embed server unreachable for query ranking: {e}")
    scored = [(cosine_similarity(query_vec, all_embeddings[i]), i)
              for i in range(len(all_chunks))]
    scored.sort(reverse=True)
    top = scored[:max(1, min(DEFAULT_TOP_K, len(scored)))]

    if return_chunks:
        results = []
        for score, i in top:
            c = all_chunks[i]
            results.append({
                "chunk_id": c.chunk_id,
                "score": round(score, 4),
                "content": c.content,
                "metadata": {**c.metadata, "url_or_path": source_map[i]["url_or_path"]},
            })
        _log("research_chunks_returned", n=len(results), elapsed_sec=round(time.time() - t0, 2))
        return {"layer": "chunks", "query": question, "results": results, "can_escalate": False}

    top_chunks_for_summary = [
        {
            "content": all_chunks[i].content,
            "url_or_path": source_map[i]["url_or_path"],
            "title": source_map[i]["title"],
        }
        for _, i in top
    ]
    out = None
    if DOSSIER_ENABLED:
        pages = _dossier_pages(all_chunks, source_map, top_idx_all=scored,
                               entry_by_url=entry_by_url)
        checker = (_nli.make_checker(entry_by_url, embed_one, cosine_similarity)
                   if _nli.ENABLED else None)
        out = (_dossier.build(question, pages, checker=checker, threshold=_nli.THRESHOLD,
                              looking_for=looking_for)
               if pages else None)
        if out is not None:
            v = out["verification"]
            _log("dossier_verified", facts_in=v["facts_in"], facts_kept=v["facts_kept"],
                 quotes_in=v["quotes_in"], quotes_kept=v["quotes_kept"],
                 model_check=v["model_check"],
                 dropped=[{"why": d["why"], "text": d["text"][:80]} for d in v["dropped"]])
            out = _dossier.lean(out)
        _log("dossier", used=out is not None, elapsed_sec=round(time.time() - t0, 2),
             **({"kept": len(out["findings"]), "dropped": out["removed"]}
                if out else {}))
    if out is None:                          # model offline/garbage/no page text: chunk summary
        result = summarize(question, top_chunks_for_summary)
        out = result.to_dict(question)
    _log("research_done", confidence=out.get("confidence"), elapsed_sec=round(time.time() - t0, 2))
    if not cached_only:
        pages = len({m["url_or_path"] for m in source_map})
        out["follow_up"] = (f"{pages} pages cached 10 min. Exact figures/quotes or an uncovered "
                            "part: re-call with return_chunks=True, cached_only=True (free).")
    return out


@mcp.tool()
def read_file(
    path: str,
    query: str,
    return_chunks: bool = False,
) -> dict:
    """Read a local file BY QUESTION. Use for any task framed as
    "summarize this file", "what does this config do", "find the part
    where X is defined", "explain this code", or any other request to
    understand or extract from a file's contents. Returns a focused
    summary, not raw bytes -- protects the agent's primary context
    budget.

    PREFER THIS OVER the built-in `read` tool whenever the user is
    asking *about* a file. Only use the built-in `read` when the user
    explicitly wants the verbatim bytes (e.g. "show me the file",
    "open the file for editing") OR when you are about to *modify*
    the file via edit/write and need its current exact contents.

    Returns a summary by default. If the summary is insufficient, call again
    with return_chunks=True to get ranked verbatim chunks (same round).

    Supported formats:
      - Text: .md .txt .rst .py .js .ts .go .rs .json .yaml .toml ... (chunked directly)
      - Binary documents: .pdf .docx .pptx .xlsx .epub .html .htm
        and images .png .jpg .jpeg .tiff (converted to markdown via docling-serve
        sidecar, then chunked). Conversion needs the docling-serve daemon
        running on :5001; if down, returns a structured error.

    Escalation: same 3-round protocol as research(). A new query on the same
    file is a new round; return_chunks=True on the same query is not.

    Args:
        path: Absolute or workspace-relative path.
        query: The question or topic to match chunks against.
        return_chunks: If True, return ranked chunks instead of summary.

    Returns:
        Findings layer (web research): {"layer": "findings", "confidence": ..., "src": {"S1": url}, "findings": [[src, text] or [src, text, "q"] for a verbatim passage], "note"?: ..., "removed": N, "check": ..., "can_escalate": true}. Findings are checked against the fetched pages, not against the truth. (Fallback summary layer: {"layer": "summary", "query": ..., "summary": ...,
                        "sources": [...], "confidence": ..., "notes": ..., "can_escalate": true}
        Chunk layer:   {"layer": "chunks", "query": ..., "results": [...], "can_escalate": false}
        Error layer:   {"layer": "error", "error": ..., "can_escalate": false}
    """
    abs_path = os.path.abspath(path)
    if not os.path.exists(abs_path):
        return _error(f"file not found: {abs_path}")
    if not os.path.isfile(abs_path):
        return _error(f"not a regular file: {abs_path}")

    cached = _cache.lookup_file(abs_path)
    if cached is not None:
        _log("file_cache_hit", path=abs_path)
        entry = cached
    else:
        if is_binary_doc(abs_path):
            try:
                content = convert_to_markdown(abs_path)
            except ConversionError as e:
                return _error(f"document conversion failed: {e}")
            chunks = chunk_document(content)
            strategy = "document"
            _log("converted", path=abs_path, n_chunks=len(chunks), md_chars=len(content))
        else:
            try:
                with open(abs_path, "r", encoding="utf-8", errors="replace") as f:
                    content = f.read()
            except OSError as e:
                return _error(f"cannot read file: {e}")
            strategy, chunks = chunk_file(abs_path, content)
        try:
            embeddings = _embed_chunks([c.content for c in chunks])
        except EmbedderError as e:
            return _error(f"embed server unreachable: {e}")
        mtime = os.path.getmtime(abs_path)
        entry_id = make_file_id(abs_path, mtime)
        entry = CachedEntry(
            entry_id=entry_id,
            source="file",
            label=abs_path,
            chunks=chunks,
            embeddings=embeddings,
            fetch_time=mtime,
        )
        _cache.put(entry)
        _log("file_cached", path=abs_path, entry_id=entry_id, n_chunks=len(chunks), strategy=strategy)

    try:
        query_vec = embed_one(query)
    except EmbedderError as e:
        return _error(f"embed server unreachable for query ranking: {e}")
    scored = [(cosine_similarity(query_vec, entry.embeddings[i]), i)
              for i in range(len(entry.chunks))]
    scored.sort(reverse=True)
    top = scored[:max(1, min(DEFAULT_TOP_K, len(scored)))]

    if return_chunks:
        results = []
        for score, i in top:
            c = entry.chunks[i]
            results.append({
                "chunk_id": c.chunk_id,
                "score": round(score, 4),
                "content": c.content,
                "metadata": c.metadata,
            })
        return {"layer": "chunks", "query": query, "results": results, "can_escalate": False}

    top_chunks = [
        {"content": entry.chunks[i].content, "url_or_path": abs_path,
         "title": os.path.basename(abs_path)}
        for _, i in top
    ]
    result = summarize(query, top_chunks)
    return result.to_dict(query)


@mcp.tool()
def convert(
    src_path: str,
    dest_path: str | None = None,
    output_format: str = "md",
    overwrite: bool = False,
) -> dict:
    """Convert a binary document to a text format on disk.

    Use this when the user wants the *full* converted file (e.g. "convert
    foo.docx to markdown" or "give me the markdown of this PDF"), as
    opposed to read_file which returns a query-targeted summary or chunks.

    The converted content is written to disk and NOT returned -- the
    response is metadata only, so this tool's footprint on the primary
    context is constant regardless of source size.

    Backed by the docling-serve sidecar (default :5001). Supported source
    extensions: .pdf .docx .pptx .xlsx .epub .html .htm .png .jpg .jpeg
    .tiff .tif. 50 MB cap per document.

    For the inverse direction (markdown to .docx/.pdf/.odt/etc.), use
    the `export` tool.

    Args:
        src_path: Absolute or workspace-relative path to the source document.
        dest_path: Where to write the result. If omitted, writes to
                   <src_dir>/<src_stem><ext> where <ext> matches output_format
                   (e.g. foo.docx -> foo.md).
        output_format: One of: md, json, html, text, doctags. Default "md".
        overwrite: If False (default) and dest_path exists, return an error
                   instead of clobbering. Pass True only when the user has
                   explicitly asked to replace the existing file.

    Returns:
        Success: {"layer": "converted", "src_path": ..., "dest_path": ...,
                  "output_format": ..., "bytes": N}
        Error:   {"layer": "error", "error": ..., "can_escalate": false}
    """
    if not is_binary_doc(src_path):
        return _error(
            f"src_path extension not supported by docling-serve. "
            f"For text->binary export use the `export` tool instead."
        )
    if output_format not in DOCLING_OUTPUT_FORMATS:
        return _error(
            f"unknown output_format {output_format!r}; "
            f"expected one of {sorted(DOCLING_OUTPUT_FORMATS)}"
        )
    try:
        result = convert_to_disk(
            src_path=src_path,
            dest_path=dest_path,
            output_format=output_format,
            overwrite=overwrite,
        )
    except ConversionError as e:
        return _error(f"conversion failed: {e}")
    _log("converted_to_disk",
         src_path=result["src_path"],
         dest_path=result["dest_path"],
         output_format=output_format,
         bytes=result["bytes"])
    return {"layer": "converted", **result}


@mcp.tool()
def export(
    src_path: str,
    dest_path: str | None = None,
    output_format: str = "docx",
    overwrite: bool = False,
) -> dict:
    """Export a markdown (or other text) document to a binary format on disk.

    Inverse of `convert`. Use this when the user wants to produce a .docx,
    .pdf, .odt, .html, .epub, etc. from markdown they (or you) wrote.

    The result is written to disk; the response is metadata only.

    Backed by `pandoc` (system binary; install with `apt install pandoc`,
    plus `texlive-xetex` if you want PDF output).

    Source formats pandoc accepts: .md (default), .markdown, .rst, .html,
    .htm, .tex, .org, .txt. Files with other extensions are read as
    markdown.

    Args:
        src_path: Path to the source text document.
        dest_path: Where to write the result. If omitted, writes to
                   <src_dir>/<src_stem><ext> matching output_format.
        output_format: One of: docx, odt, rtf, html, epub, pdf, latex.
                       Default "docx".
        overwrite: If False (default) and dest_path exists, return an error.

    Returns:
        Success: {"layer": "exported", "src_path": ..., "dest_path": ...,
                  "output_format": ..., "bytes": N}
        Error:   {"layer": "error", "error": ..., "can_escalate": false}
    """
    if output_format not in EXPORT_FORMATS:
        return _error(
            f"unknown output_format {output_format!r}; "
            f"expected one of {sorted(EXPORT_FORMATS)}"
        )
    try:
        result = export_to_disk(
            src_path=src_path,
            dest_path=dest_path,
            output_format=output_format,
            overwrite=overwrite,
        )
    except ExportError as e:
        return _error(f"export failed: {e}")
    _log("exported_to_disk",
         src_path=result["src_path"],
         dest_path=result["dest_path"],
         output_format=output_format,
         bytes=result["bytes"])
    return {"layer": "exported", **result}


# context_usage is currently DISABLED as an MCP tool. Zed's ACP-beta
# feature flag (`feature_flags.acp-beta = "on"` in the Zed settings)
# renders a live context-window indicator -- a ring with a percentage,
# next to the model picker -- driven by opencode's `usage_update`
# events. That UI surface answers the same question this tool was
# built for ("how much context have I used?") without burning a tool
# call or any tokens at all.
#
# The implementation below is left in place because the UI fix
# depends on a Zed beta flag. If the flag is removed in a future Zed
# release, or the indicator regresses, re-enable this tool by
# uncommenting the @mcp.tool() decorator. No other changes needed --
# the function and its opencode_state backend remain working.
#
# @mcp.tool()
def context_usage(directory: str | None = None) -> dict:
    """Report current context-window usage for the active opencode session.

    Use this when the user asks "how much context have I used", before a long
    operation that would consume significant context, or when deciding
    whether to start a new session. Returns ground-truth numbers from
    opencode's own session store -- no estimation.

    Resolution: prefers the most recent session whose working directory
    matches `directory` (default: this server's cwd, which is usually the
    agent's project root). If no session is found in that directory, falls
    back to the most recently updated session anywhere on the calling user's
    account. The `directory_match` field in the response signals which path
    was taken, so the answer can be honest about scope.

    Per-user by construction: an MCP server spawned by opencode runs as the
    calling user's uid and reads ~/.local/share/opencode/opencode.db, so
    each Linux user on the workstation sees only their own sessions.

    Args:
        directory: Optional working-directory filter. Defaults to the
                   server's cwd. Pass an explicit absolute path to inspect a
                   different project's session.

    Returns:
        Context layer:
            {"layer": "context",
             "session_id": "ses_...",
             "session_title": "Dev server startup",
             "session_directory": "/path/to/project",
             "directory_match": true,                  # false on fallback
             "model": "providerID/modelID",
             "context_limit": 65536,                   # tokens; null if unknown
             "current_tokens": 33962,                  # last turn total input
             "pct_used": 0.518,                        # null if limit unknown
             "input": 213,                             # last turn fresh input
             "output": 241,                            # last turn output
             "reasoning": 0,
             "cache_read": 33508,                      # cache reuse this turn
             "cache_write": 0,
             "turn_count": 47,                         # assistant turns total
             "session_age_min": 12.4}
        Error layer:  {"layer": "error", "error": ..., "can_escalate": false}
    """
    state = get_active_session_state(directory)
    if "error" in state:
        return _error(state["error"])
    return {"layer": "context", **state}


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    _log("library_start")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
