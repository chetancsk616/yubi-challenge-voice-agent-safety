# %% [markdown]
# # 06 - Export the model as integers and pin its hash
# Floating-point weights become **integers** (`round(w * 1000)`). At audit time the score is a sum of integers, so
# there is no rounding mode, no fused multiply-add, no BLAS, no `exp()` - nothing that can vary between machines.
#
# Safety rails:
# * The artefact's SHA-256 is written next to it and re-checked every time the model loads (fail-closed on mismatch).
# * Zero rows (n-grams whose weight rounded to 0 for every class) are dropped to keep the file small.

# %%
from _common import *  # noqa: F401,F403

SCALE = 1000
f = json.loads((ML / "model_float.json").read_text(encoding="utf-8"))
print(len(f["vocab"]), "float features")

# %% [markdown]
# ## 6.1 Quantise
# `round()` here runs once, offline, on a stored float - so the integer that ships is a constant, not a computation.

# %%
weights = {}
for i, ng in enumerate(f["vocab"]):
    row = [int(round(f["coef"][c][i] * SCALE)) for c in range(len(f["classes"]))]
    if any(row):
        weights[ng] = row
intercepts = [int(round(b * SCALE)) for b in f["intercept"]]
tau = int(round(f["tau"] * SCALE))
print(len(weights), "non-zero features; intercepts", intercepts, "tau", tau)

# %% [markdown]
# ## 6.2 Write the artefact and its hash
# Canonical JSON (sorted keys, fixed separators, ASCII) so the bytes - and therefore the hash - are reproducible.

# %%
body = {"version": 1, "scale": SCALE, "classes": f["classes"], "tau": tau, "intercepts": intercepts, "weights": weights,
        "provenance": {"trained_with": "sklearn " + f["sklearn"], "C": f["C"], "train_sha256": f["train_sha256"],
                       "data": "CFPB complaints (public domain) + Schema-Guided Dialogue (CC BY-SA 4.0)"}}
MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
raw = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
MODEL_OUT.write_bytes(raw)
digest = hashlib.sha256(raw).hexdigest()
MODEL_OUT.with_suffix(".sha256").write_text(digest + "\n", encoding="ascii")
print(MODEL_OUT.name, len(raw) // 1024, "KiB  sha256", digest)

# %% [markdown]
# ## 6.3 Explainability sample
# The strongest phrases per class, straight from the integer weights: this is exactly what the auditor "knows".

# %%
for c, name in enumerate(f["classes"][1:], start=1):
    top = sorted(weights.items(), key=lambda kv: -kv[1][c])[:8]
    print(f"{name:13s}", ", ".join(f"{k} ({v[c]})" for k, v in top))
