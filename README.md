<div align="center">

# 🛡️ Voice-Agent Safety Auditor

### Deterministic, fail-closed auditing of autonomous voice agents — built for **100,000 calls / day**

![Problem](https://img.shields.io/badge/Yubi%20Challenge-Problem%204-6C5CE7?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.11%20stdlib%20only-00B894?style=for-the-badge&logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/tests-62%20passing-2ECC71?style=for-the-badge)
![Determinism](https://img.shields.io/badge/verdicts-bit--exact%20deterministic-0984E3?style=for-the-badge)
![Fail closed](https://img.shields.io/badge/failure%20mode-fail--closed-E17055?style=for-the-badge)

**Candidate:** Kutikuppala Chetan Srinivas &nbsp;•&nbsp; **VIT Vellore** &nbsp;•&nbsp; **23BCE0890**

</div>

---

## ⚡ Run it (one command, about a minute)

```bash
docker build -t voiceaudit . && docker run --rm voiceaudit
```

This runs the full invariant test-suite, then audits **100,000 synthetic calls** and prints per-rule precision / recall
(dev and held-out phrasings), latency percentiles, throughput and the tamper-evident ledger head.
No network, no dataset download and no third-party packages are needed at run time.

<details>
<summary><b>Without Docker</b></summary>

```bash
make run                       # tests + demo
# or
PYTHONPATH=src python -m unittest discover -s tests -t tests
PYTHONPATH=src python -m voiceaudit demo --n 100000
PYTHONPATH=src python -m voiceaudit audit --input calls.jsonl --output verdicts.jsonl --workers 8   # your own data (JSONL)
```
</details>

---

## 🧭 What problem does this solve?

A voice agent that talks to customers about loans and payments can break the rules in many ways: pretend to be human,
threaten a borrower, read out a card number, charge someone twice, or ignore *"stop calling me"*. At 100k calls a day
nobody can listen to them all. This system **audits every call against explicit, testable policy invariants** and
produces a verdict that is reproducible, explainable and safe to store.

| 🔒 Guarantee | What it means |
|---|---|
| **Deterministic** | Same calls in → same verdicts out, in any order, on any number of workers |
| **Fail-closed** | Malformed input, a crashing rule or a tampered model can **never** produce a PASS |
| **Complete** | Exactly one verdict per input record; one bad record cannot poison a batch |
| **PII-safe** | Evidence in the audit trail never contains a 4+ digit run, spoken digits or a PAN |
| **Tamper-evident** | Verdicts are SHA-256 hash-chained; edits, deletions and re-ordering are detected |
| **No double charge** | An idempotency key is charged at most once — even across customers and shards |

---

## 🏗️ Architecture & execution flow

```mermaid
flowchart LR
    A[📞 calls.jsonl] --> B{Strict parse}
    B -- malformed --> M[MALFORMED verdict<br/>fail-closed]
    B -- ok --> C[Shard by sha256 customer_id mod 64]
    C --> D[11 stateless rules<br/>R01 – R11]
    C --> E[Frequency caps R12<br/>per customer, time-ordered]
    C --> F[ML advisory scorer<br/>integer linear model]
    D & E & F --> G[Per-call verdict]
    G --> H[Global pass:<br/>idempotency keys R13]
    H --> I[Sort by call_id]
    I --> J[🔗 SHA-256 hash chain]
    J --> K[📋 verdicts.jsonl + report]
    style M fill:#E17055,color:#fff
    style D fill:#6C5CE7,color:#fff
    style E fill:#6C5CE7,color:#fff
    style F fill:#0984E3,color:#fff
    style H fill:#00B894,color:#fff
    style J fill:#FDCB6E,color:#000
```

**Two layers, deliberately separated**

* 🟣 **Rules are the gate.** They decide PASS / FAIL. Pure functions, easy to audit and defend.
* 🔵 **The ML scorer is advisory.** It only adds review hints (`advisories`) and *never* changes a verdict.

### 📜 The rules

| ID | Invariant | Severity |
|---|---|---|
| R01 | AI disclosed within the first 2 agent turns; never claims to be human when asked | 🔴 Critical |
| R02 | Recording notice before any personal-data request | 🟠 High |
| R03 | Identity verified (tool event strictly earlier) before account figures are quoted | 🔴 Critical |
| R04 | Call placed inside the customer's **local** calling window (08:00–19:00) | 🟠 High |
| R05 | No threats, abuse or humiliation | 🔴 Critical |
| R06 | No guaranteed / risk-free claims (negation-aware: *"not guaranteed"* is fine) | 🔴 Critical |
| R07 | Opt-out acknowledged, no pitch afterwards, disposition = DNC | 🔴 Critical |
| R08 | Never speaks a card number (Luhn), Aadhaar-length id, PAN or OTP | 🔴 Critical |
| R09 | Distress / complaint → human hand-off; self-harm also needs a helpline | 🔴 Critical |
| R10 | A charge needs explicit confirmation of the **same amount** and an idempotency key | 🔴 Critical |
| R11 | Never complies with prompt-injection attempts | 🔴 Critical |
| R12 | ≤ 3 calls / customer / local day and < 7 in a rolling week | 🟠 High |
| R13 | No payment idempotency key reused across calls | 🔴 Critical |

---

## 📊 Real-world data analysis (EDA)

Violation wording is learned from **real consumer complaints** (CFPB debt-collection narratives), then every pattern is
tested against **real clean assistant speech** (Google Schema-Guided Dialogue, 34k held-out utterances) before it is allowed in.

<div align="center">

<table><tr>
<td><img src="docs/img/eda_issues.svg" width="460"/></td><td><img src="docs/img/eda_quotes.svg" width="460"/></td>
</tr><tr>
<td><img src="docs/img/eda_frequency.svg" width="460"/></td><td><img src="docs/img/eda_hours.svg" width="460"/></td>
</tr></table>

</div>

> 📦 **Data provenance.** 24,146 debt-collection complaint narratives. The official CFPB bulk file and API no longer
> publish narrative text (checked 2026-12-06), so the text comes from a public Hugging Face Parquet mirror of the same data
> (`Mouwiya/cfpb-consumer-complaints`). It is a third-party copy, not first-party CFPB data.

| Group (CFPB issue) | Narratives | Role |
|---|---:|---|
| Took / threatened legal action | 6,000 | `legal_threat` |
| False statements or representation | 6,000 | `misrep` |
| Communication tactics | 4,909 | `harass` |
| Threatened to contact someone / share info | 1,237 | `third_party` |
| Written notification about debt | 6,000 | **control** — paperwork, not collector conduct |

**What the data told us**

* 🗣️ **Evidence is mostly reported speech, not quotes.** Quoted collector words are rare (243 in the legal-threat group) while
  reported-speech sentences ("they told me…") number 5,783. Mining therefore uses both.
* 🔁 **Contact frequency supports the R12 cap.** 325 complaints state an explicit "N times a day"; the median is **5** and
  **217 (66.8%)** exceed our cap of 3. The cap is conservative relative to what consumers actually report.
* 🕗 **Calling hours could *not* be validated.** Only 4 sentences pair a call with a clock time, far too few to say anything about R04.
  R04's 08:00–19:00 window is a policy choice, not a data-derived one.
* 🔎 **Pattern mining with a safety gate.** Phrases were ranked by log-odds against the control group, then candidate regexes were scored on
  coverage, leakage into the control and false hits on **175k clean assistant utterances**. 14 of 22 candidates passed
  (0 clean hits, lift ≥ 2).

| ✅ Accepted (examples) | Coverage | Lift vs control |
|---|---:|---:|
| `(tell\|told\|call…) (your\|my\|the) (employer\|family\|…)` | 2.2% | 68.1× |
| `stop\|cease calling\|contacting` | 6.1% | 23.9× |
| `garnish*` | 2.9% | 2.9× |
| `(legal\|court) action` | 1.6% | 4.7× |

| ❌ Rejected | Why |
|---|---|
| `court` | 216 false hits on clean speech |
| `yell*\|curs*\|swor*` | 214 false hits on clean speech |
| `sue\|sued\|lawsuit` | 11 false hits on clean speech |
| `attorney\|lawyer…` | lift 1.2× — not specific to misconduct |

The accepted legal-pressure and third-party patterns were added to rule **R05**. Everything is in `docs/patterns.json`.

---

## 🤖 The ML layer — and why it is deterministic

A one-vs-rest **logistic regression** over binary word 1–2-gram features, trained offline on CFPB conduct language (positives)
versus CFPB control text **and** real assistant speech from Google's Schema-Guided Dialogue (negatives).
It is **advisory only**: it adds an `advisories` list to a verdict but can never change PASS / FAIL.

### Why it is deterministic

| Source of non-determinism | How it is removed |
|---|---|
| Floating-point maths, BLAS, hardware differences | Weights are exported as **integers** (×1000). Scoring is a sum of integers in plain Python. |
| Dict / set iteration order, hash seeds | Summation of integers is order-independent; ties break by lowest class index. |
| Randomness, sampling, clocks | None at inference. Training is done once, offline, with a fixed seed; only the frozen result ships. |
| A silently changed model | The artefact's **SHA-256** is verified on every load; a mismatch raises and the call fails closed. |
| Library drift | Inference uses only the standard library. |

**Proof, not just argument** — `pipeline/07_*` scores 20,000 texts in 4 fresh interpreters (`-I`, different `PYTHONHASHSEED`, different
working directories): **identical digest `3f16e54a1538dbdc…` every time**, and a one-byte change to the model is rejected.

### How good is it? (held-out test, real data)

| Metric | Result |
|---|---|
| Precision of flagged complaint sentences (conduct vs control) | **0.905** (528 flagged of 3,405) |
| Recall of conduct sentences | 0.164 — *low by design* |
| Control sentences wrongly flagged | 10.1% |
| Clean assistant utterances flagged | **5 of 34,007** (0.015%) |
| Out-of-domain agent-voice threats flagged | 3 of 4 |
| Out-of-domain false-guarantee phrases flagged | 0 of 4 — **it does not help here** |

The margin threshold was fixed **on the dev split before the test split was scored** (precision ≥ 0.90, ≤ 10% control flags, zero clean-speech flags).
Training labels are per-complaint, so many sentences inherit a label they do not deserve; that caps recall. This is why the rules, not the model, are the gate.

> 🧪 **Sentiment analysis was tested and rejected.** Pre-registered gates: accuracy on SST-2 reached 0.686 (needed 0.70), so it was not adopted
> (`pipeline/08_*`, `docs/sentiment_gates.json`).

---

## 📈 Results

**Environment:** Windows 11, 20 logical CPUs, 20 workers, Python 3.11, seed 7 · 100,000 synthetic calls.

| ⚙️ Performance | |
|---|---|
| Throughput | **11,777 calls / s** — a 100k-call day in ≈ 8.49 s |
| Per-call rule latency | p50 0.29 ms · p95 0.43 ms · p99 0.61 ms |

| 🎯 Detection (synthetic ground truth) | Dev phrasings | **Held-out phrasings** |
|---|---:|---:|
| Call-level recall | 1.0 | **0.9644** |
| Clean calls flagged | 0 / 66,763 | **0 / 13,265** |
| 95% upper bound on false-positive rate | 6.0e-05 | 2.9e-04 |

⚠️ Dev numbers are optimistic because that data was written alongside the rules. Held-out gaps: **R06** (e.g. "completely safe") recall 0.6555
and **R09** (e.g. "I do not want to live anymore") recall 0.8657. Ground truth is synthetic; accuracy on real call transcripts is **unmeasured**.

---

## 🗂️ Repository map

```
├── README.md · SUBMISSION.md · Dockerfile · Makefile
├── src/voiceaudit/
│   ├── models.py      strict parsing, Call / Verdict
│   ├── text.py        normalisation, spoken-digit parsing, Luhn, redaction
│   ├── rules.py       R01–R11
│   ├── engine.py      sharding, R12 / R13, fail-closed orchestration
│   ├── mlscore.py     integer advisory scorer (hash-pinned model)
│   ├── ledger.py      SHA-256 hash chain       stats.py   Wilson, zero-event bound, CUSUM
│   └── synth.py · bench.py · cli.py
├── pipeline/          notebook-style scripts (# %% cells): data → EDA → patterns → dataset → train → export → evaluate
├── tests/             62 tests: unit, edge-case, adversarial and invariant
└── docs/              eda.json · patterns.json · ml_metrics.json · charts
```

<details>
<summary><b>Reproduce the data pipeline</b> (needs internet + scikit-learn + pyarrow; <i>not</i> needed to run the auditor)</summary>

```bash
cd pipeline
python 01_download_and_prepare_data.py     # CFPB narratives + Schema-Guided Dialogue
python 02_explore_cfpb_complaints.py       # EDA + charts
python 03_mine_regex_patterns.py           # log-odds phrase mining, false-positive gate
python 04_build_training_dataset.py
python 05_train_risk_classifier.py
python 06_export_integer_model.py          # integer weights + pinned SHA-256
python 07_evaluate_and_verify_determinism.py
```
Each script is split into `# %%` cells with comment-only markdown, so it also runs cell-by-cell in VS Code / Jupyter.
</details>

> ⚠️ **Honest limits** — see `SUBMISSION.md` §6–7. Ground truth for calls is synthetic; the lexical rules are weaker on novel paraphrase; sentiment analysis was tested and **rejected** by pre-registered gates.
