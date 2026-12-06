# Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Kutikuppala Chetan Srinivas · **Institution & Roll:** VIT Vellore | 23BCE0890
**GitHub:** https://github.com/chetancsk616/yubi-challenge-voice-agent-safety · **Target Commit:** 141cc891497a3d555a80899b7a0c441a1b897b58

## 1. Problem Definition
Voice agents place ~100,000 calls/day. Build a continuous auditor that detects policy and safety breaches (undisclosed AI, PII leaks, unauthorised charges, harassment, ignored opt-outs) with provable guarantees: no silent passes, no PII in the audit trail, reproducible verdicts.

## 2. Solution Approach
1. Calls (turns, tool events, metadata) arrive as JSONL and are parsed strictly; malformed ⇒ `MALFORMED`, never PASS.
2. 11 deterministic rules plus 2 cross-call invariants emit severity-ranked, PII-redacted findings.
3. An integer ML scorer adds advisory hints only.
4. Verdicts are hash-chained; the head is the day's fingerprint.

Trade-offs: rules gate, ML advises — rules are reproducible and explainable but lexical; the ML layer is weak on recall (below), so it cannot be trusted as a gate. Sentiment analysis was tested and rejected (§8).

## 3. User Interface
CLI (`demo`, `audit`); JSONL verdicts (rule, severity, turn, redacted evidence, advisories); exit 1 on any non-PASS.

## 4. System Architecture
Rules R01–R11: AI disclosure, recording notice, identity-before-figures, local calling hours, threats/legal pressure/third-party disclosure, negation-aware guarantees, opt-out handling, PII (Luhn cards, spoken digits, PAN, OTP), escalation, payment authorisation, injection compliance. R12: ≤3 calls/day, <7/week, customer-local. R13: idempotency key never reused.
State is sharded by customer (64 fixed shards ⇒ worker-count independent); the global key check is a second pass. **Real-data step:** 24,146 CFPB debt-collection narratives (public Hugging Face mirror — the official file no longer carries narratives) were mined by log-odds against a control group; candidate regexes were admitted only with 0 hits on 175k clean Schema-Guided-Dialogue utterances and lift ≥2 (14/22 passed; `court` and `yell|curs|swor` were rejected for 216/214 false hits).
ML: one-vs-rest logistic regression on 1–2-grams, trained offline, exported as **integer weights**; scoring is integer addition in stdlib Python, SHA-256-verified on load.

## 5. Invariants, Concurrency & Edge Conditions
- I1 verdicts are a pure function of the input set (shuffle, 1 vs 4 workers, identical ledger head).
- I2 fail-closed: malformed input, crashing rule, tampered model ⇒ never PASS.
- I3 one verdict per input; a bad record cannot poison a batch.
- I4 evidence never holds ≥4-digit runs, spoken digits or PANs (property test).
- I5 an idempotency key is charged once, even across shards.
- I6 contact caps on customer-local days; exact 7-day boundary tested.
- **ML determinism:** integers only, order-independent sums, lowest-index tie-break, no randomness; 20,000 texts scored in 4 fresh processes (different `PYTHONHASHSEED`/cwd) gave one identical digest; a 1-byte model change is rejected.
Tests (62): word-boundary and negation traps, Luhn-invalid digits, 200k-char and repeat inputs, empty transcripts, ledger tamper/deletion/reorder.

## 6. Benchmarks (100k synthetic calls, seed 7, Windows 11, 20 CPUs)
- Throughput ≈12k calls/s (a day in ≈8–10 s); per-call p50 0.29 ms, p99 0.6 ms.
- Dev phrasings: recall 1.00, 0/66,763 clean calls flagged (95% upper bound 6e-5) — optimistic, written alongside the rules.
- **Held-out phrasings:** recall 0.964, 0/13,265 flagged. Gaps: R06 0.66 ("completely safe"), R09 0.87.
- **ML (real held-out test):** flagged-sentence precision 0.905, recall 0.164, 10% of control flagged, 5/34,007 clean utterances flagged (0.015%); 0/4 guarantee phrases caught. Margin fixed on dev before scoring test.
- Ground truth is synthetic; accuracy on real call audio/transcripts is unmeasured.

## 7. Trade-Offs & Scalability
Lexical rules are fast and auditable but brittle to paraphrase, ASR noise and Hinglish. Complaint text is consumer-voice, not agent-voice, and labels are per-complaint, capping ML recall. Calling hours could not be validated (4 timed mentions). At 10×: move history/keys to a partitioned store (Kafka keyed by customer; Redis `SETNX` or a gateway unique index), add a sampled LLM/human review tier, ASR-confidence and multilingual normalisers.

## 8. AI Assistance Audit Log
Claude Code (Claude Sonnet 5.5) wrote most code; I reviewed and directed it.
1. **R13 recall 1.5%:** sharding by customer hid keys reused across customers. Fixed with a global second pass and a cross-shard test.
2. **Benchmark mislabelled misses:** the generator skipped injection in one flow (R11 recall 0.5). Fixed the generator.
3. **Over-fit lexicon:** held-out phrasings exposed false positives; fixed with class patterns, gaps documented.
4. **Wrong data assumption:** the AI assumed the official CFPB bulk file carries narratives; the first real run failed on a missing column, I verified the file and API no longer publish them, and we switched to a mirror and disclosed it.
5. **Sentiment:** pre-registered gate failed (0.686 < 0.70); not adopted.
