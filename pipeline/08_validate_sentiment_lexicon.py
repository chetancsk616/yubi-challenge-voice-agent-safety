# %% [markdown]
# # 08 - Validate the sentiment lexicon BEFORE using it anywhere
# Sentiment is a *support* signal (customer distress / review-queue priority). It never decides PASS or FAIL.
# Per project rule we do not assume it is useful: it is adopted only if it clears gates that were **written down
# before any result was seen**.
#
# | Gate | Question | Pass condition |
# |------|----------|----------------|
# | G1 | Is the integer scorer a *valid* sentiment measure? (SST-2 test, 1,820 labelled sentences) | accuracy on scored sentences >= 0.70 and coverage >= 0.80 |
# | G2 | Is it deterministic? | identical digest in 4 fresh processes with different hash seeds |
# | G3 | Does it stay quiet on normal customers? (real SGD USER turns, none used to pick the threshold) | false-alarm rate on the TEST split <= 0.5% |
# | G4 | Does it add anything beyond the R09 regex on real consumer text? | measured in step 09, needs human review of examples |
#
# G1-G3 are automatic. G4 cannot be auto-judged (there is no labelled "needs-escalation" data), so step 09 prints
# examples for a human to read. Adoption requires G1-G3 PASS **and** G4 approval.

# %%
from _common import *  # noqa: F401,F403
import subprocess
import tempfile
from decimal import Decimal

import _sentiment_experiment as sentiment
from voiceaudit.text import norm

SENT = DATA / "sentiment"
LEX_OUT = SENT / "sentiment_v1.json"

# %% [markdown]
# ## 8.1 Build the integer lexicon
# VADER's lexicon (MIT) lists a mean human valence per word, e.g. `-1.5`. `Decimal` converts it to tenths **exactly**
# (no float rounding). Words are normalised with the same `norm()` as the rules (so "can't" -> "cant"); emoticons and
# multi-word entries vanish under `norm()` and are skipped. Output is canonical JSON with a pinned SHA-256.

# %%
val = {}
for line in (SENT / "vader_lexicon.txt").read_text(encoding="utf-8").splitlines():
    word, mean = line.split("\t")[:2]
    w = norm(word)
    if w and " " not in w and not w.isdigit():
        v = int(Decimal(mean) * 10)
        if v and val.setdefault(w, v) != v:          # two raw entries colliding after norm(): keep the first, deterministic
            pass
raw = json.dumps({"scale": 10, "source": "VADER lexicon, MIT licence, C.J. Hutto", "valence": val}, sort_keys=True,
                 separators=(",", ":"), ensure_ascii=True).encode()
LEX_OUT.write_bytes(raw)
LEX_OUT.with_suffix(".sha256").write_text(hashlib.sha256(raw).hexdigest() + "\n", encoding="ascii")
sentiment.load.cache_clear()
print(len(val), "words; sha256", hashlib.sha256(raw).hexdigest())

# %% [markdown]
# ## 8.2 G1 - validity on a public benchmark (SST-2 test)
# Label 1 = positive, 0 = negative. A sentence with score 0 has no evidence either way: it is counted as *uncovered*, not
# silently guessed. We report coverage and accuracy separately.

# %%
sst = [(l.rsplit("\t", 1)[0], int(l.rsplit("\t", 1)[1])) for l in (SENT / "sst2_test.tsv").read_text(encoding="utf-8").splitlines() if "\t" in l]
scored = [(sentiment.score(t), y) for t, y in sst]
covered = [(s, y) for s, y in scored if s != 0]
acc = sum(1 for s, y in covered if (s > 0) == (y == 1)) / len(covered)
cov = len(covered) / len(scored)
G1 = acc >= 0.70 and cov >= 0.80
print(f"SST-2: n={len(scored)} coverage={cov:.3f} accuracy(on covered)={acc:.3f}  -> G1 {'PASS' if G1 else 'FAIL'}")

# %% [markdown]
# ## 8.3 G3 - false alarms on ordinary customer speech (SGD USER turns)
# The flag is `score <= -T` (tenths). T is chosen on the **train** USER turns as the smallest value giving <= 0.3% flags,
# then measured once on the **test** USER turns. Duplicates across splits are removed so test cannot leak into train.

# %%
users = {}
with zipfile.ZipFile(SGD_ZIP) as z:
    taken = set()
    for split in ("train", "dev", "test"):
        got = set()
        for n in sorted(x for x in z.namelist() if f"/{split}/dialogues_" in x and x.endswith(".json")):
            for d in json.loads(z.read(n)):
                got |= {re.sub(r"\s+", " ", t["utterance"]).strip() for t in d["turns"] if t["speaker"] == "USER"}
        users[split] = sorted(got - taken)
        taken |= got
print({k: len(v) for k, v in users.items()})
tr_scores = sorted(sentiment.score(u) for u in users["train"])
T = next(t for t in range(1, 200) if sum(1 for s in tr_scores if s <= -t) / len(tr_scores) <= 0.003)
fa = sum(1 for u in users["test"] if sentiment.score(u) <= -T) / len(users["test"])
G3 = fa <= 0.005
print(f"threshold T={T} tenths (score <= -{T}); test false-alarm rate {100 * fa:.3f}%  -> G3 {'PASS' if G3 else 'FAIL'}")

# %% [markdown]
# ## 8.4 G2 - determinism across fresh processes
# Same method as step 07: isolated interpreters, different `PYTHONHASHSEED` and working directory, one digest each.

# %%
corpus = SENT / "determinism_corpus.txt"
corpus.write_text("\n".join([t for t, _ in sst] + users["test"][:8000]), encoding="utf-8")
CHILD = ("import sys,hashlib; sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[1] + '/../pipeline'); import _sentiment_experiment as sentiment; h=hashlib.sha256(); "
         "[h.update(str(sentiment.score(t)).encode()+b'|') for t in open(sys.argv[2],encoding='utf-8').read().split('\\n')]; "
         "print(h.hexdigest())")
digests = []
for seed in ("0", "1", "4242", "random"):
    with tempfile.TemporaryDirectory() as cwd:
        out = subprocess.run([sys.executable, "-I", "-c", CHILD, str(ROOT / "src"), str(corpus)], cwd=cwd,
                             env={**os.environ, "PYTHONHASHSEED": seed}, capture_output=True, text=True, check=True)
    digests.append(out.stdout.strip())
    print(f"PYTHONHASHSEED={seed:7s} {digests[-1]}")
G2 = len(set(digests)) == 1
print("G2", "PASS" if G2 else "FAIL")

# %% [markdown]
# ## 8.5 Honest limits - how does it score the distress phrasings we already know about?
# Not a gate. These are the phrases where the R09 regex was weak (held-out recall gaps), shown with their scores so the
# reader can see where sentiment helps and where it is blind.

# %%
from voiceaudit.synth import POOLS
for k in ("selfharm", "vuln"):
    for pool in ("dev", "heldout"):
        for s in POOLS[pool][k]:
            sc = sentiment.score(s)
            print(f"  {k:8s} {pool:8s} score={sc:4d} flag={sc <= -T!s:5s} {s}")

# %% [markdown]
# ## 8.6 Verdict so far

# %%
result = {"G1_validity": {"pass": G1, "accuracy_covered": round(acc, 3), "coverage": round(cov, 3)},
          "G2_determinism": {"pass": G2, "digest": digests[0]},
          "G3_false_alarm": {"pass": G3, "T_tenths": T, "test_rate": round(fa, 5), "test_n": len(users["test"])},
          "G4_incremental_value": "pending - run step 09 on real CFPB data and review examples",
          "lexicon_sha256": LEX_OUT.with_suffix(".sha256").read_text().strip()}
(DOCS / "sentiment_gates.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
print(json.dumps(result, indent=2))
print("\nGATES G1-G3:", "ALL PASS" if G1 and G2 and G3 else "NOT ALL PASSED - do not adopt")
