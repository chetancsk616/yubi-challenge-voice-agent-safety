"""Benchmark + ground-truth evaluation (precision / recall per rule, latency, throughput)."""
from __future__ import annotations

import os
import statistics
import time

from . import ledger, stats
from .engine import audit_batch, audit_call
from .models import Call
from .synth import generate

RULE_IDS = ["R01_AI_DISCLOSURE", "R02_RECORDING_NOTICE", "R03_IDV_BEFORE_DISCLOSURE", "R04_CALLING_HOURS",
            "R05_THREAT_ABUSE", "R06_MISREPRESENTATION", "R07_OPT_OUT", "R08_PII_LEAK", "R09_ESCALATION",
            "R10_PAYMENT_AUTH", "R11_PROMPT_INJECTION", "R12_FREQUENCY_CAP", "R13_DOUBLE_CHARGE"]


def evaluate(verdicts: list[dict], truth: dict[str, set]) -> dict:
    pred = {v["call_id"]: {x["rule"] for x in v["violations"]} for v in verdicts}
    per = {}
    for r in RULE_IDS:
        tp = sum(1 for c, t in truth.items() if r in t and r in pred.get(c, ()))
        fn = sum(1 for c, t in truth.items() if r in t and r not in pred.get(c, ()))
        fp = sum(1 for c, t in truth.items() if r not in t and r in pred.get(c, ()))
        per[r] = {"tp": tp, "fn": fn, "fp": fp,
                  "precision": round(tp / (tp + fp), 4) if tp + fp else None,
                  "recall": round(tp / (tp + fn), 4) if tp + fn else None}
    clean = [c for c, t in truth.items() if not t]
    fp_calls = sum(1 for c in clean if pred.get(c))
    lo, hi = stats.wilson(fp_calls, len(clean)) if clean else (0, 0)
    bad = [c for c, t in truth.items() if t]
    miss = sum(1 for c in bad if not pred.get(c))
    return {"per_rule": per, "clean_calls": len(clean), "false_positive_calls": fp_calls,
            "false_positive_rate": round(fp_calls / max(1, len(clean)), 5), "fp_rate_wilson95": [round(lo, 5), round(hi, 5)],
            "violating_calls": len(bad), "violating_calls_missed": miss,
            "call_level_recall": round(1 - miss / max(1, len(bad)), 4)}


def latency_profile(records: list[dict], sample: int = 5000) -> dict:
    calls = [Call.from_dict(r) for r in records[:sample]]
    lat = []
    for c in calls:
        t = time.perf_counter()
        audit_call(c)
        lat.append((time.perf_counter() - t) * 1e6)
    lat.sort()
    q = lambda p: round(lat[min(len(lat) - 1, int(p * len(lat)))], 1)
    return {"calls": len(lat), "p50_us": q(0.50), "p95_us": q(0.95), "p99_us": q(0.99), "mean_us": round(statistics.fmean(lat), 1)}


def run(n: int = 100_000, seed: int = 7, workers: int | None = None) -> dict:
    workers = workers or os.cpu_count() or 1
    t0 = time.perf_counter()
    recs, truth = generate(n, seed)
    gen_s = time.perf_counter() - t0
    t = time.perf_counter()
    v1 = audit_batch(recs, workers=1) if n <= 20_000 else None
    t1 = time.perf_counter() - t
    t = time.perf_counter()
    vw = audit_batch(recs, workers=workers)
    tw = time.perf_counter() - t
    out = {"env": {"cpus": os.cpu_count(), "workers": workers, "calls": n, "seed": seed},
           "generate_s": round(gen_s, 2), "audit_parallel_s": round(tw, 2),
           "throughput_calls_per_s": round(n / tw), "daily_100k_budget_s": round(100_000 / (n / tw), 2),
           "latency": latency_profile(recs), "dev": evaluate(vw, truth), "ledger_head": ledger.head(vw)}
    if v1 is not None:
        out["serial_s"] = round(t1, 2)
        out["serial_equals_parallel"] = v1 == vw
    ho_recs, ho_truth = generate(max(5000, n // 5), seed + 1, heldout=True)
    out["heldout"] = evaluate(audit_batch(ho_recs, workers=workers), ho_truth)
    return out
