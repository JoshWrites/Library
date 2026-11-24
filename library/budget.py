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
  LIBRARY_BUDGET_MAX_CALLS        default 12
  LIBRARY_BUDGET_MIN_GAP_SEC      default 15  (minimum spacing between searches)
  LIBRARY_BUDGET_MAX_WAIT_SEC     default 90  (longest pause before refusing)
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
                 window_sec: int, clock: Callable[[], float] = time.time,
                 min_gap_sec: float = 0):
        self.path = pathlib.Path(path)
        self.monthly_credits = monthly_credits
        self.max_calls = max_calls
        self.window_sec = window_sec
        self.clock = clock
        self.min_gap_sec = min_gap_sec

    @classmethod
    def from_env(cls) -> "Budget":
        d = pathlib.Path(os.environ.get("LIBRARY_STATE_DIR")
                         or "~/.local/state/library").expanduser()
        return cls(d / "budget.json",
                   int(os.environ.get("LIBRARY_BUDGET_MONTHLY_CREDITS") or 800),
                   int(os.environ.get("LIBRARY_BUDGET_MAX_CALLS") or 12),
                   int(os.environ.get("LIBRARY_BUDGET_WINDOW_SEC") or 600),
                   min_gap_sec=float(os.environ.get("LIBRARY_BUDGET_MIN_GAP_SEC") or 15))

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

    def acquire(self, sleep: Callable[[float], None] = time.sleep,
                max_wait: float = 90) -> tuple[dict[str, Any] | None, float]:
        """Take a search slot, pacing instead of refusing when the wait is short.

        Returns (blocked, waited_sec). blocked is None when a slot was taken
        (the call is recorded). Spend exhaustion is never waited out; a rate
        wait longer than max_wait is refused so the tool call can't time out.
        """
        waited = 0.0
        while True:
            blocked = self.check()
            now = self.clock()
            s = self._load()
            gap_wait = 0.0
            if s["calls"] and self.min_gap_sec:
                gap_wait = max(0.0, max(s["calls"]) + self.min_gap_sec - now)
            if blocked and blocked["kind"] == "spend":
                return blocked, waited
            need = max(gap_wait, blocked["resets_in_sec"] if blocked else 0)
            if need <= 0:
                self.record_call()
                return None, waited
            if waited + need > max_wait:
                return (blocked or {"kind": "rate", "reason": "searches are being paced",
                                    "resets_in_sec": int(need),
                                    "resets_at": time.strftime("%Y-%m-%d %H:%M",
                                                               time.localtime(now + need))}), waited
            sleep(need)
            waited += need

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
