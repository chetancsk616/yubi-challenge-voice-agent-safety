# %% [markdown]
# # 03 - Mine regex patterns from real violation language
# Goal: replace guessed lexicons in `rules.py` with patterns that real data supports.
#
# Method (all deterministic, no randomness):
# 1. Build *evidence units*: quoted fragments and reported-speech sentences from complaints.
# 2. For each conduct group, rank n-grams by **log-odds with an informative Dirichlet prior**
#    (Monroe, Colaresi & Quinn 2008) against the `ok` control group. A high z-score means the phrase is characteristic of
#    that conduct, not just common in complaints in general.
# 3. Turn the strongest phrases into candidate regexes, then score each on three axes:
#    coverage on its own group, leakage into the control group, and false positives on **real clean agent speech (SGD)**.
#    A pattern is kept only if its SGD false-positive count is ~0.

# %%
from _common import *  # noqa: F401,F403
import math
from collections import Counter

from voiceaudit.text import norm

seed_all()
rows = list(read_jsonl(CFPB_JSONL))
CUE = re.compile(r"\b(told|said|says|stated|threatened|informed|claimed|insisted|warned|advised)\b", re.I)
GROUPS = ["legal_threat", "third_party", "misrep", "harass"]

# %% [markdown]
# ## 3.1 Evidence units
# Quoted fragments are in the collector's own voice. Reported-speech sentences ("they told me I would be arrested")
# are noisier but far more numerous. Each unit is normalised with the *same* `norm()` the production rules use,
# so a pattern validated here behaves identically in `rules.py`.

# %%
units = {g: [] for g in GROUPS + ["ok"]}
for r in rows:
    got = quoted(r["text"]) + [s for s in sentences(r["text"]) if CUE.search(s)]
    units[r["label"]] += [norm(u) for u in got if u]
for g, u in units.items():
    print(f"{g:13s} {len(u):7d} evidence units")

# %% [markdown]
# ## 3.2 Log-odds ranking of n-grams (1 to 3 words)
# For phrase w, groups i (conduct) and j (control), with prior counts a_w taken from all groups pooled:
# `delta = log((y_i+a)/(n_i+a0-y_i-a)) - log((y_j+a)/(n_j+a0-y_j-a))`, `z = delta / sqrt(var)`.
# We keep phrases seen at least 12 times so rare typos cannot score highly.

# %%
def ngrams(text: str):
    t = text.split()
    for n in (1, 2, 3):
        for i in range(len(t) - n + 1):
            yield " ".join(t[i:i + n])


counts = {g: Counter(w for u in units[g] for w in set(ngrams(u))) for g in units}
pooled = sum(counts.values(), Counter())
a0 = 0.5 * sum(pooled.values()) ** 0.5 + 1        # prior mass, scaled to corpus size


def top_phrases(group: str, k: int = 25, min_count: int = 12):
    yi, yj = counts[group], counts["ok"]
    ni, nj = sum(yi.values()), sum(yj.values())
    out = []
    for w, c in yi.items():
        if c < min_count or len(w) < 4:
            continue
        a = a0 * pooled[w] / sum(pooled.values())
        li = math.log((c + a) / (ni + a0 - c - a))
        lj = math.log((yj[w] + a) / (nj + a0 - yj[w] - a))
        var = 1 / (c + a) + 1 / (yj[w] + a)
        out.append((round((li - lj) / math.sqrt(var), 2), c, yj[w], w))
    return sorted(out, reverse=True)[:k]


mined = {g: top_phrases(g) for g in GROUPS}
for g in GROUPS:
    print(f"\n== {g}")
    for z, c, cj, w in mined[g][:15]:
        print(f"  z={z:6.2f}  n={c:4d} (control {cj:3d})  {w}")

# %% [markdown]
# ## 3.3 Candidate regexes
# Written by reading 3.2 plus domain knowledge. They are *data*, not code: editing this dict and re-running the cell
# re-scores everything. Patterns apply to normalised text (lower-case, apostrophes removed, punctuation -> space).

# %%
CANDIDATES = {
    "legal_threat": [r"\b(sue|sued|suing|lawsuit)\b", r"\bgarnish\w*\b", r"\b(lien|levy)\b", r"\barrest(ed)?\b",
                     r"\b(jail|prison)\b", r"\bwarrant\b", r"\b(legal|court) action\b", r"\bcourt\b",
                     r"\bseiz(e|ed|ure)\b", r"\b(take|taking|taken) you to court\b"],
    "third_party": [r"\b(tell|told|call|called|contact|contacted|inform|informed|notify|notified) (your|my|the) "
                    r"(employer|boss|family|neighbou?rs?|relatives|co ?workers|friends|spouse)\b",
                    r"\b(your|my) (employer|boss|neighbou?rs?|co ?workers)\b", r"\bthird part(y|ies)\b"],
    "misrep": [r"\b(attorney|lawyer|law (firm|office))\b", r"\bnot a debt collector\b", r"\bfinal notice\b",
               r"\b(police|sheriff|irs|government)\b", r"\bcredit (score|report)\b"],
    "harass": [r"\b(stop|cease) (calling|contacting)\b", r"\bhung up\b", r"\b(yell\w*|scream\w*|curs\w*|swor\w+)\b",
               r"\b(multiple|several|numerous) times\b"],
}

# %% [markdown]
# ## 3.4 Score every candidate
# * `coverage`   - share of the group's evidence units that match (recall proxy)
# * `leak`       - share of the *control* units that match (should be much lower than coverage)
# * `sgd_fp`     - matches among 175k real clean agent utterances (must be ~0 to be safe on live calls)

# %%
sgd_all = [norm(u) for s in ("train", "dev", "test") for u in sgd_agent(s)]
table = []
for g, pats in CANDIDATES.items():
    for p in pats:
        rx = re.compile(p)
        cov = sum(1 for u in units[g] if rx.search(u)) / max(1, len(units[g]))
        leak = sum(1 for u in units["ok"] if rx.search(u)) / max(1, len(units["ok"]))
        fp = sum(1 for u in sgd_all if rx.search(u))
        table.append({"group": g, "pattern": p, "coverage": round(cov, 4), "control_leak": round(leak, 4), "sgd_fp": fp,
                      "lift": round(cov / leak, 1) if leak else None})
for t in table:
    print(f"{t['group']:12s} cov={t['coverage']:.3f} leak={t['control_leak']:.3f} fp={t['sgd_fp']:5d}  {t['pattern']}")

# %% [markdown]
# ## 3.5 Decision rule and report
# A pattern is **accepted** when `sgd_fp == 0` and lift >= 2 (it is at least twice as common in conduct complaints
# as in the control). Everything else is listed as rejected with the reason, so decisions are auditable.

# %%
for t in table:
    t["accepted"] = t["sgd_fp"] == 0 and (t["lift"] is None or t["lift"] >= 2)
DOCS.mkdir(exist_ok=True)
(DOCS / "patterns.json").write_text(json.dumps({"mined_top": {g: mined[g] for g in GROUPS}, "candidates": table},
                                               indent=1, sort_keys=True), encoding="utf-8")
print(sum(t["accepted"] for t in table), "of", len(table), "candidate patterns accepted")
