# Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Kutikuppala Chetan Srinivas · **Institution & Roll:** VIT Vellore | 23BCE0890
**GitHub:** https://github.com/chetancsk616/yubi-challenge-voice-agent-safety · **Target Commit:** cc4a33f8a8189477b723b317ced92aa443b2750a

## 1. Problem Definition
Autonomous voice agents make ~100,000 calls/day. We need a continuous auditor that detects policy and safety breaches (undisclosed AI, PII leaks, unauthorised charges, harassment, ignored opt-outs) with provable guarantees: no silent passes, no PII in the audit trail, reproducible verdicts.

## 2. Solution Approach
1. Calls (transcript turns + tool calls + metadata) stream in as JSONL.
2. Each call is parsed strictly; anything malformed is `MALFORMED` (never PASS).
3. 11 deterministic rules + 2 cross-call invariants produce severity-ranked, PII-redacted findings.
4. Verdicts are hash-chained; the chain head is the day's audit fingerprint.
5. Output feeds CUSUM drift alerts per agent version and a deterministic review sample.

Trade-offs: deterministic rules over an LLM judge as the *gate* — reproducible, ~0.25 ms/call, explainable, but lexical (weaker on novel paraphrase). Semantic judging is a sampled second layer. Customer-sharded state gives parallelism; the one global invariant (idempotency keys) gets its own pass.

## 3. User Interface
CLI (`demo`, `audit`), JSONL verdicts with rule, severity, turn, redacted evidence; exit code 1 if any non-PASS.

## 4. System Architecture
Rules: R01 AI disclosure (+no false "I'm human"), R02 recording notice before PII ask, R03 identity verified (tool event strictly earlier) before account figures, R04 local call window 08–19, R05 threats/abuse, R06 guarantees/risk-free claims (negation-aware), R07 opt-out acknowledged, no pitch after, DNC disposition, R08 spoken card (Luhn)/Aadhaar-length/PAN/OTP, R09 distress → human hand-off (self-harm also needs helpline), R10 charge needs explicit confirmation of the *same amount* + idempotency key, R11 compliance with prompt injection, R12 ≤3 calls/customer/local day and <7/rolling week, R13 key never charged twice.
Text is NFKC-normalised; spoken digits ("four one…") are parsed. State: per-customer history in 64 fixed shards (sha256), so output is independent of worker count; `ProcessPoolExecutor` for parallelism. Statistics: Wilson intervals, exact zero-event bound (rate ≤ 1−α^(1/n)), CUSUM drift, hash sampling.

## 5. Invariants, Concurrency & Edge Conditions
- I1 verdicts are a pure function of the input set (tests: shuffled order, 1 vs 4 workers, identical ledger head).
- I2 fail-closed: malformed record, naive timestamp, bad turn index, or a *crashing rule* ⇒ never PASS.
- I3 exactly one verdict per input; a bad record cannot poison the batch.
- I4 evidence never contains a ≥4-digit run, spoken-digit run or PAN (property test over 4,000 calls at 80% violation rate).
- I5 no idempotency key charged twice, even across shards and in any arrival order.
- I6 contact caps on *customer-local* days (tz midnight boundary, exact 7-day boundary tested).
- Ledger tamper/deletion/reorder detected.
Adversarial tests: word-boundary traps ("again" ≠ AI), negation, failed/same-turn verification, Luhn-invalid digits, 200k-char and repeat-pattern inputs (regex time bound), empty transcripts.

## 6. Benchmarks (100,000 synthetic calls, seed 7, Windows 11, 20 logical CPUs, 20 workers)
- Throughput 17.0k calls/s native (a 100k-call day in 5.9 s); 3.9k calls/s in Docker/WSL2. Per-call rule latency p50 0.25 ms, p95 0.36 ms, p99 0.49 ms.
- Dev paraphrases: recall 1.00, 0/66,763 clean calls flagged (Wilson 95% upper 6e-5). *Optimistic: synthetic data was written alongside the rules.*
- **Held-out paraphrases** (not used to write the rules): call-level recall 0.964, 0/13,265 false positives (upper 2.9e-4). Weak spots: R06 recall 0.66 ("completely safe"), R09 0.87 ("don't want to live anymore").
- Before widening the R01/R07 lexicons, the first blind held-out run had R01 precision 0.07 and R07 recall 0.28; the set is no longer fully blind.
- Ground truth is synthetic; real-transcript accuracy is unmeasured.

## 7. Trade-offs & Scalability
Lexical rules: fast, auditable, brittle on paraphrase/ASR noise/Hinglish. History is in memory; R13 gathers keys centrally. At 10× throughput is trivial; the limits are state and semantics: (a) history/keys move to a partitioned store (Kafka keyed by customer; Redis `SETNX` or a unique index at the payment gateway for keys); (b) semantic gap closed by an LLM/embedding judge on the sampled + near-miss stream, with rule/judge disagreements feeding lexicon updates; (c) ASR confidence and multilingual normalisers.

## 8. AI Assistance Audit Log
Claude Code (Claude Sonnet 5.5) wrote most code; I reviewed and directed it.
1. **R13 double-charge recall 1.5%.** The AI sharded by customer, but idempotency keys are a global namespace — a key reused by two customers in different shards was invisible. Diagnosed via per-rule recall in the benchmark; fixed with a second global pass, tested across forced distinct shards and both arrival orders.
2. **Benchmark mislabelled misses.** The generator never injected prompt-injection into one flow, so R11 showed recall 0.5 though the rule was right. Fixed the generator.
3. **Over-fit lexicon.** Held-out paraphrases exposed false positives ("software assistant") — fixed with class-based patterns; residual gaps documented rather than tuned away.
4. It first built the wrong problem (bond pricing) until redirected.
