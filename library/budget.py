"""Search budget for Library: a spend cap and a call-rate (time) cap.

Two independent limits gate `library_research`:
  spend -- paid-API credits (Tavily/Brave, 1 per search) per calendar month
  rate  -- at most N research calls in a rolling window

When either is exhausted, check() returns a description of what ran out and
when it frees up; the caller turns that into a user-facing "Library is not
available right now" response. State is a tiny JSON file of counts and
timestamps (no queries, no results). Any I/O problem fails OPEN: a broken
budget file must never take search down.

Env (all optional):
  LIBRARY_BUDGET_MONTHLY_CREDITS  default 800   (Tavily free tier is 1000)
  LIBRARY_BUDGET_MAX_CALLS        default 6
  LIBRARY_BUDGET_WINDOW_SEC       default 600
  LIBRARY_STATE_DIR               default ~/.local/state/library
"""
from __future__ import annotations

import json
import os
import pathlib
import time
from typing import Any, Callable


class Budget:
    def __init__(self, path: pathlib.Path, monthly_credits: int, max_calls: int,
                 window_sec: int, clock: Callable[[], float] = time.time):
        self.path = pathlib.Path(path)
        self.monthly_credits = monthly_credits
        self.max_calls = max_calls
        self.window_sec = window_sec
        self.clock = clock

    @classmethod
    def from_env(cls) -> "Budget":
        d = pathlib.Path(os.environ.get("LIBRARY_STATE_DIR")
                         or "~/.local/state/library").expanduser()
        return cls(d / "budget.json",
                   int(os.environ.get("LIBRARY_BUDGET_MONTHLY_CREDITS") or 800),
                   int(os.environ.get("LIBRARY_BUDGET_MAX_CALLS") or 6),
                   int(os.environ.get("LIBRARY_BUDGET_WINDOW_SEC") or 600))

    # -- state ---------------------------------------------------------------
    def _month(self) -> str:
        return time.strftime("%Y-%m", time.localtime(self.clock()))

    def _load(self) -> dict[str, Any]:
        try:
            s = json.loads(self.path.read_text())
            if not isinstance(s, dict):
                raise ValueError
        except Exception:
            s = {}
        if s.get("month") != self._month():
            s = {"month": self._month(), "credits": 0, "calls": s.get("calls", [])}
        s.setdefault("credits", 0)
        now = self.clock()
        s["calls"] = [t for t in s.get("calls", []) if now - t < self.window_sec]
        return s

    def _save(self, s: dict[str, Any]) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(s))
            tmp.replace(self.path)
        except Exception:
            pass                                    # fail open

    # -- api -----------------------------------------------------------------
    def check(self) -> dict[str, Any] | None:
        """None if within budget, else {kind, reason, resets_in_sec, resets_at, ...}."""
        s = self._load()
        now = self.clock()
        if s["credits"] >= self.monthly_credits:
            lt = time.localtime(now)
            nxt = time.mktime((lt.tm_year + (lt.tm_mon == 12), lt.tm_mon % 12 + 1,
                               1, 0, 0, 0, 0, 0, -1))
            return {"kind": "spend",
                    "reason": f"monthly search credits used up "
                              f"({s['credits']}/{self.monthly_credits})",
                    "credits_used": s["credits"], "credits_limit": self.monthly_credits,
                    "resets_in_sec": int(nxt - now),
                    "resets_at": time.strftime("%Y-%m-%d %H:%M", time.localtime(nxt))}
        if len(s["calls"]) >= self.max_calls:
            free = min(s["calls"]) + self.window_sec
            return {"kind": "rate",
                    "reason": f"{self.max_calls} searches already made in the last "
                              f"{self.window_sec // 60} minutes",
                    "resets_in_sec": max(1, int(free - now)),
                    "resets_at": time.strftime("%Y-%m-%d %H:%M", time.localtime(free))}
        return None

    def record_call(self) -> None:
        s = self._load()
        s["calls"].append(self.clock())
        self._save(s)

    def charge(self, credits: int) -> None:
        if credits <= 0:
            return
        s = self._load()
        s["credits"] += credits
        self._save(s)
