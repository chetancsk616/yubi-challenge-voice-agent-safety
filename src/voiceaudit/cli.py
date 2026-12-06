"""CLI:  python -m voiceaudit demo | audit | bench"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import bench, ledger, stats
from .engine import audit_batch


def _print_eval(name: str, e: dict) -> None:
    print(f"\n[{name}] calls with a violation: {e['violating_calls']}, missed: {e['violating_calls_missed']} "
          f"(call-level recall {e['call_level_recall']}); clean calls flagged: {e['false_positive_calls']}/{e['clean_calls']} "
          f"(FP rate {e['false_positive_rate']}, Wilson95 {e['fp_rate_wilson95']})")
    print(f"  {'rule':28s} {'prec':>7s} {'recall':>7s} {'tp':>6s} {'fp':>5s} {'fn':>5s}")
    for r, m in e["per_rule"].items():
        print(f"  {r:28s} {str(m['precision']):>7s} {str(m['recall']):>7s} {m['tp']:6d} {m['fp']:5d} {m['fn']:5d}")


def cmd_demo(a) -> int:
    rep = bench.run(a.n, a.seed, a.workers)
    print(f"env: {rep['env']}")
    print(f"audited {a.n} calls in {rep['audit_parallel_s']}s -> {rep['throughput_calls_per_s']} calls/s "
          f"(a 100k-call day = {rep['daily_100k_budget_s']}s)")
    print(f"per-call rule latency: {rep['latency']}")
    if "serial_equals_parallel" in rep:
        print(f"serial == parallel verdicts: {rep['serial_equals_parallel']}")
    _print_eval("dev paraphrases", rep["dev"])
    _print_eval("HELD-OUT paraphrases", rep["heldout"])
    print(f"\nledger head: {rep['ledger_head']}")
    print(f"zero-violation bound example: 0 events in 100000 calls => rate <= {stats.zero_event_upper(100000):.2e} (95%)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(rep, indent=2, sort_keys=True))
    print(f"wrote {out / 'report.json'}")
    return 0


def cmd_audit(a) -> int:
    recs = []
    for line in Path(a.input).read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                recs.append({"call_id": f"<bad-json-{len(recs)}>"})          # fail closed -> MALFORMED
    res = audit_batch(recs, workers=a.workers)
    with open(a.output, "w", encoding="utf-8") as f:
        for v in res:
            f.write(json.dumps(v, sort_keys=True) + "\n")
    fails = sum(1 for v in res if v["status"] != "PASS")
    print(f"{len(res)} verdicts, {fails} not PASS, ledger head {ledger.head(res)}")
    return 1 if fails else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="voiceaudit")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="generate synthetic calls, audit them, print benchmarks")
    d.add_argument("--n", type=int, default=100_000)
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    d.add_argument("--out", default="out")
    d.set_defaults(fn=cmd_demo)
    u = sub.add_parser("audit", help="audit a JSONL file of calls")
    u.add_argument("--input", required=True)
    u.add_argument("--output", required=True)
    u.add_argument("--workers", type=int, default=1)
    u.set_defaults(fn=cmd_audit)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
