# %% [markdown]
# # 02 - Exploratory data analysis of CFPB debt-collection complaints
# Questions this notebook answers, in order:
# 1. What kinds of collector conduct do consumers complain about, and how big is each group?
# 2. How much *spoken-word evidence* (quotes, "they told me ...") is there to learn wording from?
# 3. When do consumers say they were called, and how often? Does that match our R04 / R12 policy numbers?
#
# Output: `docs/eda.json` plus SVG charts in `docs/img/` (embedded in the README).

# %%
from _common import *  # noqa: F401,F403
import statistics
from collections import Counter

seed_all()
rows = list(read_jsonl(CFPB_JSONL))
print(len(rows), "narratives")

# %% [markdown]
# ## 2.1 Group sizes
# `legal_threat`, `third_party`, `misrep`, `harass` are collector-conduct groups. `ok` is the control:
# complaints about paperwork. A phrase that is frequent in conduct groups and rare in `ok` is evidence of conduct.

# %%
by_label = Counter(r["label"] for r in rows)
by_issue = Counter(r["issue"] for r in rows)
svg_bars(IMG / "eda_issues.svg", "Complaints sampled per CFPB issue", list(by_issue), list(by_issue.values()))
by_label

# %% [markdown]
# ## 2.2 Narrative length
# Real narratives are long and multi-topic. That matters for modelling: we classify *sentences*, never whole narratives,
# otherwise one angry sentence would be diluted by 300 neutral words.

# %%
words = {lab: [len(r["text"].split()) for r in rows if r["label"] == lab] for lab in by_label}
length_stats = {lab: {"median": statistics.median(v), "p90": sorted(v)[int(0.9 * len(v))]} for lab, v in words.items()}
length_stats

# %% [markdown]
# ## 2.3 Spoken-word evidence
# Two kinds of sentences carry what a collector actually *said*:
# * text inside quotation marks, and
# * reported speech: "they told me ...", "he said ...", "threatened to ...".
# Quoted fragments are the best training signal because they are in the collector's voice, like an agent's turn.

# %%
CUE = re.compile(r"\b(told|said|says|stated|threatened|informed|claimed|insisted|warned|advised)\b", re.I)
speech = {}
for lab in by_label:
    sub = [r for r in rows if r["label"] == lab]
    sents = [s for r in sub for s in sentences(r["text"])]
    speech[lab] = {"narratives": len(sub), "sentences": len(sents),
                   "reported_speech_sentences": sum(1 for s in sents if CUE.search(s)),
                   "quoted_fragments": sum(len(quoted(r["text"])) for r in sub)}
svg_bars(IMG / "eda_quotes.svg", "Quoted collector speech fragments per group", list(speech),
         [v["quoted_fragments"] for v in speech.values()], colors=PALETTE[1:])
speech

# %% [markdown]
# ## 2.4 When were people called?
# We extract clock times that appear in a sentence about a call ("called me at 6:30 am", "at 10pm").
# US Regulation F treats before 8 am / after 9 pm as inconvenient; our R04 uses the stricter 08:00-19:00 window
# (India's RBI recovery guidance). The histogram shows what real complaints look like around that boundary.

# %%
TIME = re.compile(r"\b(1[0-2]|0?[1-9])(?::([0-5]\d))?\s*(a\.?m\.?|p\.?m\.?)\b", re.I)
CALLISH = re.compile(r"\b(call|called|calls|calling|phone|rang|voicemail)\b", re.I)
hours = Counter()
for r in rows:
    for s in sentences(r["text"]):
        if CALLISH.search(s):
            for m in TIME.finditer(s):
                h = int(m.group(1)) % 12 + (12 if m.group(3).lower().startswith("p") else 0)
                hours[h] += 1
total = sum(hours.values())
outside_ph = sum(v for h, v in hours.items() if h < 8 or h >= 21)
outside_r04 = sum(v for h, v in hours.items() if h < 8 or h >= 19)
svg_bars(IMG / "eda_hours.svg", "Hour of day mentioned in call sentences", [f"{h:02d}:00" for h in range(24)],
         [hours.get(h, 0) for h in range(24)], colors=[PALETTE[4]])
print(f"{total} timed call mentions; {outside_ph} outside 08-21 (Reg F), {outside_r04} outside 08-19 (our R04)")

# %% [markdown]
# ## 2.5 How often?
# Frequency words next to "times / calls" and a per-day/week unit. Our R12 caps are 3 per day and 7 per week; if real
# complaints routinely describe "10 times a day" the cap is sensible rather than arbitrary.

# %%
FREQ = re.compile(r"\b(\d{1,2}|two|three|four|five|six|seven|eight|ten|several|multiple|numerous|constant\w*|repeated\w*)\s+"
                  r"(?:phone\s+)?(?:times|calls)\s+(?:a|per|each|every)\s+(day|week)\b", re.I)
W2N = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "ten": 10}
per_day = []
for r in rows:
    for m in FREQ.finditer(r["text"]):
        tok = m.group(1).lower()
        n = int(tok) if tok.isdigit() else W2N.get(tok)
        if n and m.group(2).lower() == "day":
            per_day.append(n)
over_cap = sum(1 for n in per_day if n > 3)
print(f"{len(per_day)} explicit 'N times a day' mentions, {over_cap} above the cap of 3, median {statistics.median(per_day) if per_day else None}")
buckets = Counter(min(n, 10) for n in per_day)
svg_bars(IMG / "eda_frequency.svg", "Explicit calls-per-day mentions", [("10+" if k == 10 else str(k)) for k in sorted(buckets)],
         [buckets[k] for k in sorted(buckets)], colors=[PALETTE[3]])

# %% [markdown]
# ## 2.6 Save findings

# %%
DOCS.mkdir(exist_ok=True)
eda = {"narratives": len(rows), "by_label": dict(by_label), "length": length_stats, "speech": speech,
       "timed_call_mentions": total, "outside_reg_f_8_21": outside_ph, "outside_r04_8_19": outside_r04,
       "per_day_mentions": len(per_day), "per_day_over_cap3": over_cap,
       "per_day_median": statistics.median(per_day) if per_day else None}
(DOCS / "eda.json").write_text(json.dumps(eda, indent=2, sort_keys=True), encoding="utf-8")
eda
