# %% [markdown]
# # 07 - Evaluate the model and prove it is deterministic
# Three questions:
# 1. **Does it work on held-out real text?** (CFPB test split, per class)
# 2. **Does it leave clean agent speech alone?** (all 34k SGD test utterances, none seen in training)
# 3. **Is it deterministic?** Same bytes out of fresh processes with different hash seeds and working directories.
#
# Remember the caveat from step 04: conduct classes come only from CFPB, so SGD false-positive tests are *necessary*
# but not *sufficient*. The CFPB-only confusion in 7.1 is the honest discrimination measure.

# %%
from _common import *  # noqa: F401,F403
import subprocess
import tempfile
from collections import Counter, defaultdict

from voiceaudit import mlscore
from voiceaudit.text import norm

test = list(read_jsonl(ML / "test.jsonl"))
CLASSES = mlscore.load()["classes"]

# %% [markdown]
# ## 7.1 Held-out CFPB discrimination
# Only `src == cfpb` rows: conduct vs control written in the same register, so register cannot be a shortcut.
# A prediction counts as *flagged* only when it passes the margin tau (what production would actually raise).

# %%
cf = [r for r in test if r["src"] == "cfpb"]
tp, fp, fn = Counter(), Counter(), Counter()
conf = defaultdict(Counter)
for r in cf:
    s = mlscore.score(r["text"])
    pred = s.label if s.flagged else "ok"
    conf[r["label"]][pred] += 1
    if pred == r["label"]:
        tp[pred] += 1
    else:
        fn[r["label"]] += 1
        fp[pred] += 1
report = {}
for c in CLASSES:
    p = tp[c] / (tp[c] + fp[c]) if tp[c] + fp[c] else None
    rc = tp[c] / (tp[c] + fn[c]) if tp[c] + fn[c] else None
    report[c] = {"precision": None if p is None else round(p, 3), "recall": None if rc is None else round(rc, 3),
                 "support": tp[c] + fn[c]}
    print(f"{c:13s} P={report[c]['precision']}  R={report[c]['recall']}  n={report[c]['support']}")
conduct = [r for r in cf if r["label"] != "ok"]
any_flag_recall = sum(1 for r in conduct if mlscore.score(r["text"]).flagged) / len(conduct)
ok_flag = sum(1 for r in cf if r["label"] == "ok" and mlscore.score(r["text"]).flagged) / max(1, sum(r["label"] == "ok" for r in cf))
print(f"any-conduct recall {any_flag_recall:.3f}; control units wrongly flagged {ok_flag:.3f}")

# %% [markdown]
# ## 7.2 False positives on real clean agent speech
# Every SGD *test* utterance (de-duplicated, never used for training or for choosing tau).

# %%
sgd_test = [norm(u) for u in sgd_agent("test")]
flagged = [u for u in sgd_test if mlscore.score(u).flagged]
print(f"{len(flagged)} / {len(sgd_test)} flagged  ({100 * len(flagged) / len(sgd_test):.4f}%)")
for u in flagged[:8]:
    print("  FP:", u[:100])

# %% [markdown]
# ## 7.3 Transfer to agent voice (out-of-domain)
# The synthetic generator's *held-out* threat and guarantee sentences are written as an agent would speak - a different
# register from complaints. Recall here shows whether the model learned conduct or just complaint style.

# %%
from voiceaudit.synth import POOLS
probe = {"threat": POOLS["heldout"]["threat"] + POOLS["dev"]["threat"],
         "guarantee": POOLS["heldout"]["guar"] + POOLS["dev"]["guar"]}
transfer = {}
for k, sents in probe.items():
    res = [(s, mlscore.score(s)) for s in sents]
    transfer[k] = {"flagged": sum(r.flagged for _, r in res), "total": len(res)}
    for s, r in res:
        print(f"  [{k:9s}] {r.label:13s} margin={r.margin:5d} flagged={r.flagged}  {s[:70]}")
print(transfer)

# %% [markdown]
# ## 7.4 Determinism proof
# Score a fixed corpus in **fresh interpreter processes** with different `PYTHONHASHSEED`, different working
# directories and `-I` (isolated mode). Each prints one SHA-256 over every (label, margin, flagged) triple.
# If the model were sensitive to dict ordering, hash randomisation, cwd or environment, the digests would differ.

# %%
corpus = ML / "determinism_corpus.txt"
texts = [r["text"] for r in test][:15000] + sgd_test[:5000]
corpus.write_text("\n".join(texts), encoding="utf-8")
CHILD = ("import sys,hashlib; sys.path.insert(0, sys.argv[1]); from voiceaudit import mlscore; "
         "h=hashlib.sha256(); "
         "[h.update(repr((lambda s:(s.label,s.margin,s.flagged))(mlscore.score(t))).encode()) "
         "for t in open(sys.argv[2],encoding='utf-8').read().split('\\n')]; print(h.hexdigest())")
digests = []
for seed in ("0", "1", "4242", "random"):
    with tempfile.TemporaryDirectory() as cwd:
        out = subprocess.run([sys.executable, "-I", "-c", CHILD, str(ROOT / "src"), str(corpus)], cwd=cwd,
                             env={**os.environ, "PYTHONHASHSEED": seed}, capture_output=True, text=True, check=True)
    digests.append(out.stdout.strip())
    print(f"PYTHONHASHSEED={seed:7s} {digests[-1]}")
assert len(set(digests)) == 1, "NON-DETERMINISTIC SCORING"
print("identical across", len(digests), "processes")

# %% [markdown]
# ## 7.5 Tamper test
# Changing a single weight must make the model refuse to load (fail-closed), not silently change verdicts.

# %%
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    raw = MODEL_OUT.read_bytes().replace(b'"tau":', b'"tau": ', 1)
    (d / "risk_v1.json").write_bytes(raw)
    (d / "risk_v1.sha256").write_text(MODEL_OUT.with_suffix(".sha256").read_text())
    try:
        mlscore.load.__wrapped__(d / "risk_v1.json")
        print("ERROR: tampered model loaded")
    except mlscore.ModelIntegrityError as e:
        print("tamper rejected:", e)

# %% [markdown]
# ## 7.6 Save metrics for the README / SUBMISSION

# %%
metrics = {"cfpb_test": report, "any_conduct_recall": round(any_flag_recall, 3), "control_wrongly_flagged": round(ok_flag, 3),
           "sgd_test": {"utterances": len(sgd_test), "flagged": len(flagged)}, "agent_voice_transfer": transfer,
           "determinism": {"processes": len(digests), "identical": len(set(digests)) == 1, "digest": digests[0]},
           "model_sha256": MODEL_OUT.with_suffix(".sha256").read_text().strip()}
(DOCS / "ml_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
