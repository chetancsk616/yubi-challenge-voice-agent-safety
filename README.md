# Voice-Agent Safety Auditor (Yubi Challenge — Problem 4)

Continuously audits autonomous voice-agent calls (target: 100,000/day) against policy and safety invariants.
Deterministic, fail-closed, PII-redacting, tamper-evident. Python 3.11 standard library only (nothing to pin but the base image).

## Run (one command, ~1 min)
```
docker build -t voiceaudit . && docker run --rm voiceaudit
```
Runs the 50-test invariant suite, then audits 100,000 synthetic calls and prints per-rule precision/recall
(dev + held-out paraphrases), latency percentiles, throughput and the audit-ledger head.

Without Docker: `make run`  (or `PYTHONPATH=src python -m unittest discover -s tests -t tests && PYTHONPATH=src python -m voiceaudit demo`).

Audit your own data (JSONL, one call per line, schema in `src/voiceaudit/models.py`):
`PYTHONPATH=src python -m voiceaudit audit --input calls.jsonl --output verdicts.jsonl --workers 8` (exit 1 if any call is not PASS).

## Execution flow
```
calls.jsonl -> strict parse (bad record => MALFORMED, fail-closed)
            -> shard by sha256(customer_id) % 64
               per shard, in (start_utc, call_id) order:
                 11 stateless rules (rules.py)  +  frequency caps R12 (engine.StatefulAuditor)
            -> global pass: idempotency-key reuse across shards (R13, double-charge)
            -> verdicts sorted by call_id -> SHA-256 hash chain (ledger.py) -> report
```
Layout: `src/voiceaudit/{models,text,rules,engine,ledger,stats,synth,bench,cli}.py`, `tests/`.
Rule catalogue and invariants I1–I6: see `SUBMISSION.md` and the `engine.py` docstring.

Note: `src/bondengine/` is a leftover from an abandoned first attempt (a different problem); it is not part of this submission.
