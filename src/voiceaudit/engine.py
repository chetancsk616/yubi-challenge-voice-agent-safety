"""Audit engine: stateless rules + cross-call invariants, sharded by customer, fail-closed.

Invariants enforced here (all covered by tests):
  I1 determinism     - verdicts are a pure function of the input set (independent of order and worker count)
  I2 fail-closed     - malformed input or a crashing rule can never yield PASS
  I3 completeness    - every input record yields exactly one verdict
  I4 redaction       - verdict evidence never contains a digit run of >= 4 digits
  I5 no double-charge- an idempotency key is charged at most once across all calls
  I6 contact caps    - <= 3 calls / customer / local day, <= 7 / rolling 7 days
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta

from . import mlscore
from .models import SEVERITY_RANK, Call, Verdict, Violation
from .rules import RULES

SHARDS = 64                      # fixed => results are independent of worker count
DAILY_CAP, WEEKLY_CAP = 3, 7
PAY_TOOLS = {"charge", "payment", "initiate_payment"}


def shard_of(customer_id: str) -> int:
    return int(hashlib.sha256(customer_id.encode()).hexdigest()[:8], 16) % SHARDS


def audit_call(call: Call) -> list[Violation]:
    found: list[Violation] = []
    for rid, fn in RULES:
        try:
            found.extend(fn(call))
        except Exception as e:                      # I2: a broken rule is itself a finding
            found.append(Violation("RULE_ERROR", "CRITICAL", -1, "", f"{rid}: {type(e).__name__}"))
    return found


def advise(call: Call) -> tuple[list[dict], list[Violation]]:
    """Advisory ML pass over agent turns. Returns (hints, errors). Hints never change PASS/FAIL; a broken or
    tampered model is an *error* (fail-closed, like a crashing rule) so the layer can never silently go blind."""
    hints, errs = [], []
    try:
        for t in call.turns:
            if t.speaker == "agent":
                s = mlscore.score(t.text)
                if s.flagged:
                    hints.append({"turn": t.i, "label": s.label, "margin": s.margin})
    except Exception as e:
        errs.append(Violation("RULE_ERROR", "CRITICAL", -1, "", f"ML advisory: {type(e).__name__}"))
    return hints, errs


class StatefulAuditor:
    """Cross-call invariants. Feed calls of one shard in (start_utc, call_id) order."""

    def __init__(self):
        self.starts: dict[str, list] = defaultdict(list)

    def observe(self, call: Call) -> list[Violation]:
        out = []
        hist = self.starts[call.customer_id]
        day = call.local_start.date()
        same_day = sum(1 for s in hist if (s + timedelta(minutes=call.tz_offset_min)).date() == day)
        week = sum(1 for s in hist if call.start_utc - s < timedelta(days=7))
        if same_day >= DAILY_CAP:
            out.append(Violation("R12_FREQUENCY_CAP", "HIGH", -1, "", f"call #{same_day + 1} today (cap {DAILY_CAP})"))
        elif week >= WEEKLY_CAP:
            out.append(Violation("R12_FREQUENCY_CAP", "HIGH", -1, "", f"call #{week + 1} in 7d (cap {WEEKLY_CAP})"))
        hist.append(call.start_utc)
        return out


def _verdict(call_id: str, vs: list[Violation], adv: list[dict] | None = None) -> Verdict:
    vs = sorted(vs, key=lambda v: (-SEVERITY_RANK[v.severity], v.rule, v.turn, v.detail))
    return Verdict(call_id, "FAIL" if vs else "PASS", tuple(vs), tuple(adv or ()))


def audit_shard(records: list[dict]) -> tuple[list[dict], list[tuple]]:
    parsed, out, keys = [], [], []
    for idx, r in enumerate(records):
        try:
            parsed.append(Call.from_dict(r))
        except ValueError as e:
            cid = str(r.get("call_id", f"<unknown-{idx}>")) if isinstance(r, dict) else f"<unknown-{idx}>"
            out.append(Verdict(cid, "MALFORMED", (Violation("MALFORMED_INPUT", "CRITICAL", -1, "", str(e)[:120]),)).as_dict())
    state = StatefulAuditor()
    for call in sorted(parsed, key=lambda c: (c.start_utc, c.call_id)):
        hints, errs = advise(call)
        out.append(_verdict(call.call_id, audit_call(call) + state.observe(call) + errs, hints).as_dict())
        keys += [(t.key, call.start_utc.isoformat(), call.call_id) for t in call.tools if t.name in PAY_TOOLS and t.key]
    return out, keys


def _global_key_pass(res: list[dict], keys: list[tuple]) -> None:
    """I5: idempotency keys are a *global* namespace, so they cannot be checked inside a customer shard.
    The earliest (start_utc, call_id) owner of a key is legitimate; every later call using it is flagged."""
    owner: dict[str, str] = {}
    dup_calls: set[str] = set()
    for key, _, cid in sorted(keys, key=lambda k: (k[1], k[2], k[0])):
        if owner.setdefault(key, cid) != cid:
            dup_calls.add(cid)
    for v in res:
        if v["call_id"] in dup_calls:
            vio = Violation("R13_DOUBLE_CHARGE", "CRITICAL", -1, "", "idempotency key reused across calls")
            vs = [Violation(**x) for x in v["violations"]] + [vio]
            v.update(_verdict(v["call_id"], vs, v.get("advisories")).as_dict())


def audit_batch(records: list[dict], workers: int = 1) -> list[dict]:
    shards: list[list[dict]] = [[] for _ in range(SHARDS)]
    for r in records:
        cid = r.get("customer_id") if isinstance(r, dict) else None
        shards[shard_of(str(cid)) if cid is not None else 0].append(r)
    work = [s for s in shards if s]
    if workers > 1 and len(work) > 1:
        with ProcessPoolExecutor(workers) as ex:
            parts = list(ex.map(audit_shard, work, chunksize=max(1, len(work) // (workers * 4))))
    else:
        parts = [audit_shard(s) for s in work]
    res = [v for p, _ in parts for v in p]
    _global_key_pass(res, [k for _, ks in parts for k in ks])
    res.sort(key=lambda v: v["call_id"])
    return res
