"""Budget gate tests: spend (monthly credits) and time (call-rate window)."""
from __future__ import annotations

import json
import time

from library.budget import Budget


class Clock:
    def __init__(self, t): self.t = t
    def __call__(self): return self.t


def _b(tmp_path, clock, monthly=10, max_calls=3, window=600):
    return Budget(tmp_path / "budget.json", monthly_credits=monthly,
                  max_calls=max_calls, window_sec=window, clock=clock)


T0 = time.mktime((2026, 11, 24, 12, 0, 0, 0, 0, -1))


def test_fresh_budget_allows(tmp_path):
    assert _b(tmp_path, Clock(T0)).check() is None


def test_rate_window_blocks_then_frees(tmp_path):
    c = Clock(T0); b = _b(tmp_path, c)
    for _ in range(3):
        assert b.check() is None
        b.record_call()
    blocked = b.check()
    assert blocked["kind"] == "rate"
    assert 0 < blocked["resets_in_sec"] <= 600
    c.t += 601
    assert b.check() is None


def test_spend_cap_blocks(tmp_path):
    b = _b(tmp_path, Clock(T0), monthly=5)
    b.charge(3); assert b.check() is None
    b.charge(2)
    blocked = b.check()
    assert blocked["kind"] == "spend"
    assert blocked["credits_used"] == 5 and blocked["credits_limit"] == 5


def test_spend_resets_next_month(tmp_path):
    c = Clock(T0); b = _b(tmp_path, c, monthly=5)
    b.charge(5); assert b.check() is not None
    c.t = time.mktime((2026, 12, 1, 0, 0, 5, 0, 0, -1))
    assert b.check() is None


def test_spend_block_reports_reset_time(tmp_path):
    b = _b(tmp_path, Clock(T0), monthly=1); b.charge(1)
    blocked = b.check()
    assert blocked["resets_in_sec"] > 5 * 86400        # ~6 days to Dec 1
    assert blocked["resets_at"].startswith("2026-12-01")


def test_state_persists_across_instances(tmp_path):
    c = Clock(T0)
    _b(tmp_path, c, monthly=4).charge(4)
    assert _b(tmp_path, c, monthly=4).check()["kind"] == "spend"


def test_corrupt_or_unwritable_state_fails_open(tmp_path):
    p = tmp_path / "budget.json"; p.write_text("{not json")
    b = Budget(p, monthly_credits=1, max_calls=1, window_sec=60, clock=Clock(T0))
    assert b.check() is None
    bad = Budget(tmp_path / "no" / "such" / "dir" / "b.json", monthly_credits=1,
                 max_calls=1, window_sec=60, clock=Clock(T0))
    bad.record_call(); bad.charge(1)          # must not raise


# --- pacing: wait for a slot instead of refusing, up to a cap -------------

class SleepClock(Clock):
    """sleep() advances the fake clock so acquire() loops deterministically."""
    def sleep(self, s): self.t += s


def _paced(tmp_path, c, **kw):
    kw.setdefault("monthly", 100)
    return Budget(tmp_path / "b.json", monthly_credits=kw["monthly"],
                  max_calls=kw.get("max_calls", 3), window_sec=kw.get("window", 600),
                  min_gap_sec=kw.get("gap", 15), clock=c)


def test_first_call_does_not_wait(tmp_path):
    c = SleepClock(T0); b = _paced(tmp_path, c)
    blocked, waited = b.acquire(sleep=c.sleep)
    assert blocked is None and waited == 0


def test_min_gap_is_enforced_by_sleeping(tmp_path):
    c = SleepClock(T0); b = _paced(tmp_path, c)
    b.acquire(sleep=c.sleep)
    c.t += 4                                   # 4s later
    blocked, waited = b.acquire(sleep=c.sleep)
    assert blocked is None and 10 <= waited <= 12      # topped up to the 15s gap


def test_window_cap_waits_when_short_enough(tmp_path):
    c = SleepClock(T0); b = _paced(tmp_path, c, max_calls=2, window=60, gap=0)
    b.acquire(sleep=c.sleep); c.t += 10
    b.acquire(sleep=c.sleep); c.t += 10          # 2 calls in last 60s; oldest frees in ~40s
    blocked, waited = b.acquire(sleep=c.sleep, max_wait=90)
    assert blocked is None and 35 <= waited <= 45


def test_window_cap_refuses_when_wait_too_long(tmp_path):
    c = SleepClock(T0); b = _paced(tmp_path, c, max_calls=1, window=600, gap=0)
    b.acquire(sleep=c.sleep)
    blocked, waited = b.acquire(sleep=c.sleep, max_wait=90)
    assert blocked["kind"] == "rate" and waited == 0


def test_spend_exhaustion_is_never_waited_out(tmp_path):
    c = SleepClock(T0); b = _paced(tmp_path, c, monthly=1)
    b.charge(1)
    blocked, waited = b.acquire(sleep=c.sleep)
    assert blocked["kind"] == "spend" and waited == 0
