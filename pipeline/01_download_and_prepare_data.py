# %% [markdown]
# # 01 - Prepare data
# Two public datasets feed everything downstream.
#
# * **CFPB Consumer Complaint Database** (US government, public domain). Real consumers describe what
#   debt collectors did to them. We use it to *discover how violations are worded in the real world*.
#   **Provenance note:** the official bulk CSV and search API no longer publish the narrative text (checked
#   2026-12-06: the CSV has no narrative column). We therefore use the Hugging Face Parquet mirror
#   `Mouwiya/cfpb-consumer-complaints` (license tag "other"; it is a conversion of the official file). It is a
#   third-party copy, not first-party CFPB data - a limitation we state in SUBMISSION.md.
# * **Schema-Guided Dialogue (SGD)** (Google, CC BY-SA 4.0). Task-oriented assistant dialogues. Its
#   SYSTEM turns are clean, natural agent speech: our source of true negatives / false-positive tests.
#
# Raw data lives in `data/` (git-ignored). Only small derived artefacts are committed.

# %%
from _common import *  # noqa: F401,F403
import urllib.request

# %% [markdown]
# ## 1.1 Download (skipped when the files are already present)
# The CFPB narrative text is *not* exposed by the public search API, so we use the official bulk file.

# %%
HF_BASE = "https://huggingface.co/datasets/Mouwiya/cfpb-consumer-complaints/resolve/main/data/complaints-{:05d}.parquet"
SHARDS = range(16)                      # ~4k debt-collection narratives per shard
SGD_URL = "https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/archive/refs/heads/master.zip"


def fetch(url: str, dest: Path) -> None:
    if dest.exists() and zipfile.is_zipfile(dest):          # a truncated download is not a valid zip
        print("have", dest.name, dest.stat().st_size)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print("downloading", url)
    urllib.request.urlretrieve(url, dest)


fetch(SGD_URL, SGD_ZIP)
for i in SHARDS:
    dest = CFPB_PARQUET_DIR / f"complaints-{i:05d}.parquet"
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(HF_BASE.format(i), dest)
print(len(list(CFPB_PARQUET_DIR.glob("*.parquet"))), "parquet shards present")

# %% [markdown]
# ## 1.2 SGD: keep the agent side only
# `SYSTEM` turns are what an agent says. Duplicates are dropped so frequent phrases ("Is there anything else?")
# cannot dominate a metric. The split comes from the existing train/dev/test folders of the dataset.

# %%
for split in ("train", "dev", "test"):
    seen, rows = set(), []
    with zipfile.ZipFile(SGD_ZIP) as z:
        for n in sorted(x for x in z.namelist() if f"/{split}/dialogues_" in x and x.endswith(".json")):
            for d in json.loads(z.read(n)):
                for t in d["turns"]:
                    u = re.sub(r"\s+", " ", t["utterance"]).strip()
                    if t["speaker"] == "SYSTEM" and u and u not in seen:
                        seen.add(u)
                        rows.append(u)
    (DATA / "sgd" / f"agent_{split}.txt").write_text("\n".join(rows), encoding="utf-8")
    print(f"sgd agent turns {split}: {len(rows)}")

# %% [markdown]
# ## 1.3 CFPB: keep debt-collection narratives of the issues we care about
# Rows are visited in sorted-shard order and capped per issue, so the sample is identical on every run.
# Narratives contain `XXXX` redactions by the CFPB; we keep them (they are part of real data).

# %%
CAP_PER_ISSUE = 6000
count, rows = {}, []
for r in cfpb_parquet_rows():
    if "debt collection" not in (r["product"] or "").lower():
        continue
    narrative, issue = (r["consumer_complaint_narrative"] or "").strip(), r["issue"]
    if not narrative or issue not in ISSUE_LABEL or count.get(issue, 0) >= CAP_PER_ISSUE:
        continue
    count[issue] = count.get(issue, 0) + 1
    rows.append({"id": str(r["complaint_id"]), "issue": issue, "label": ISSUE_LABEL[issue],
                 "date": str(r["date_received"]), "text": narrative})
    if len(count) == len(ISSUE_LABEL) and all(v >= CAP_PER_ISSUE for v in count.values()):
        break
print(write_jsonl(CFPB_JSONL, rows), "narratives written")
for k, v in sorted(count.items()):
    print(f"  {v:6d}  {k}")
