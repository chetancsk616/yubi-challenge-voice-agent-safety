# %% [markdown]
# # 04 - Build the training dataset
# Five classes: `legal_threat`, `third_party`, `misrep`, `harass` (collector conduct) and `ok`.
#
# **Design decisions (and why)**
# * **Sentence level.** One unit = one utterance-sized text, because that is what the auditor scores (one agent turn).
# * **Collector voice.** Reported speech ("they told me I would be arrested") is rewritten to second person
#   ("you would be arrested") so it resembles what an agent says to a customer.
# * **Register-matched negatives.** `ok` examples come from the *same kind of text* (quotes / reported speech from the
#   control complaints) AND from real clean agent speech (SGD). Without the first kind a model could "detect violations"
#   by simply recognising complaint-style writing. The CFPB-only test split in step 07 is the honest measure for that reason.
# * **Deterministic split.** A text's split is a hash of the text (`split_of`), never a random shuffle, so reruns and other
#   machines produce byte-identical files. SGD uses its own published train/dev/test folders.

# %%
from _common import *  # noqa: F401,F403
from collections import Counter

from voiceaudit.text import norm

seed_all()
CUE = re.compile(r"\b(told|said|says|stated|threatened|informed|claimed|insisted|warned|advised)\b", re.I)
LEAD = re.compile(r"^.*?\b(told|said|says|stated|threatened|informed|claimed|insisted|warned|advised)\b\s*(me|us|him|her)?\s*(that|to)?\s*",
                  re.I)
PRON = {"i": "you", "my": "your", "me": "you", "mine": "yours", "myself": "yourself", "am": "are"}


def to_agent_voice(sentence: str) -> str:
    """Strip the reporting clause, then flip first person to second person (crude, deterministic)."""
    body = LEAD.sub("", sentence, count=1)
    return " ".join(PRON.get(w, w) for w in norm(body).split())


# %% [markdown]
# ## 4.1 Units from CFPB
# Quotes are kept as spoken. Reported-speech sentences go through `to_agent_voice`.

# %%
cfpb: dict[str, set[str]] = {}
for r in read_jsonl(CFPB_JSONL):
    bag = cfpb.setdefault(r["label"], set())
    for q in quoted(r["text"]):
        bag.add(norm(q))
    for s in sentences(r["text"]):
        if CUE.search(s):
            bag.add(to_agent_voice(s))
for lab, bag in cfpb.items():
    bag.difference_update({t for t in bag if len(t.split()) < 4 or len(t.split()) > 60})
    print(f"{lab:13s} {len(bag):6d} unique units")

# %% [markdown]
# ## 4.2 Units from SGD (all `ok`)
# 6,000 train / 1,000 dev / 3,000 test utterances, picked by text hash so the choice is reproducible.
# SGD repeats some utterances across its own splits, so later splits drop anything an earlier split already holds.

# %%
sgd, taken = {}, set()
for s in ("train", "dev", "test"):
    sgd[s] = sorted({norm(u) for u in sgd_agent(s) if len(u.split()) >= 4} - taken)
    taken |= set(sgd[s])
quota = {"train": 6000, "dev": 1000, "test": 3000}
sgd = {s: sorted(sgd[s], key=lambda t: hashlib.sha256(t.encode()).hexdigest())[:quota[s]] for s in sgd}

# %% [markdown]
# ## 4.3 Assemble, balance and write
# Conduct classes are capped at 6,000 units each (hash-ordered) so `ok` does not swamp them; `ok` keeps all CFPB-control
# units plus the SGD sample.

# %%
CAP = 6000
splits = {"train": [], "dev": [], "test": []}
for lab, bag in cfpb.items():
    keep = sorted(bag, key=lambda t: hashlib.sha256(t.encode()).hexdigest())[:CAP]
    for t in keep:
        splits[split_of(t)].append({"text": t, "label": lab, "src": "cfpb"})
for s, texts in sgd.items():
    splits[s] += [{"text": t, "label": "ok", "src": "sgd"} for t in texts]
for s, rows_ in splits.items():
    rows_.sort(key=lambda r: (r["label"], r["src"], r["text"]))
    write_jsonl(ML / f"{s}.jsonl", rows_)
    c = Counter((r["label"], r["src"]) for r in rows_)
    print(s, len(rows_), dict(sorted(c.items())))

# %% [markdown]
# ## 4.4 Leakage check
# A text must never appear in two splits, otherwise test scores are inflated.

# %%
seen = {}
for s, rows_ in splits.items():
    for r in rows_:
        assert seen.setdefault(r["text"], s) == s, f"leak across splits: {r['text'][:60]}"
print("no cross-split duplicates")
