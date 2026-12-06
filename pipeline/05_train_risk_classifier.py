# %% [markdown]
# # 05 - Train the risk classifier (offline, once)
# **Model:** one-vs-rest logistic regression over *binary* word 1-2-gram features.
#
# **Why this model and not a neural net / embeddings / RAG?**
# * Its inference is `bias + sum of weights of present n-grams`: integer arithmetic after export (step 06), so the
#   score is bit-identical on any CPU, OS or Python build. Neural nets and embedding models bring float kernels whose
#   results can differ across hardware and library versions.
# * Every decision decomposes into per-phrase contributions, so an auditor can see *which words* caused a flag.
# * Training needs sklearn, but **inference needs only the standard library**, so the shipped system keeps zero dependencies.
#
# Training is the only step that touches floating point and it runs offline; its output (weights) is frozen and hashed.

# %%
from _common import *  # noqa: F401,F403
import sklearn
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score

seed_all()
tr, dv = list(read_jsonl(ML / "train.jsonl")), list(read_jsonl(ML / "dev.jsonl"))
CLASSES = ["ok", "legal_threat", "third_party", "misrep", "harass"]      # index 0 = ok (default / tie-break)
print(len(tr), "train /", len(dv), "dev; sklearn", sklearn.__version__)

# %% [markdown]
# ## 5.1 Features
# Whitespace tokens (text is already normalised), unigrams + bigrams, binary presence, minimum document frequency 5.
# `CountVectorizer` builds its vocabulary in sorted order, so feature indices are stable between runs.

# %%
vec = CountVectorizer(binary=True, ngram_range=(1, 2), min_df=5, lowercase=False, token_pattern=r"\S+", dtype="int8")
Xtr = vec.fit_transform([r["text"] for r in tr])
Xdv = vec.transform([r["text"] for r in dv])
ytr = [CLASSES.index(r["label"]) for r in tr]
ydv = [CLASSES.index(r["label"]) for r in dv]
print("features:", Xtr.shape[1])
assert set(ytr) == set(range(len(CLASSES))), "every class needs training examples; check step 04 counts"

# %% [markdown]
# ## 5.2 Choose regularisation on the dev split
# Stronger regularisation (small C) gives sparser, more explainable weights; we take the smallest C within 0.5 macro-F1
# points of the best, preferring simplicity.

# %%
results = {}
for C in (0.05, 0.1, 0.3, 1.0, 3.0):
    m = OneVsRestClassifier(LogisticRegression(C=C, solver="liblinear", class_weight="balanced", random_state=0, max_iter=1000))
    m.fit(Xtr, ytr)
    results[C] = (f1_score(ydv, m.predict(Xdv), average="macro"), m)
    print(f"C={C:<5} dev macro-F1 = {results[C][0]:.4f}")
best = max(r[0] for r in results.values())
C_star = min(C for C, (f, _) in results.items() if f >= best - 0.005)
model = results[C_star][1]
print("chosen C =", C_star)

# %% [markdown]
# ## 5.3 Choose the decision margin tau (rule fixed BEFORE looking at the test split)
# Prediction = argmax class. The **advisory flag** fires only when the winner is not `ok` AND beats the runner-up by at
# least tau. Real-data runs showed a low-tau model is noisy (about 25% of control complaints flagged), so tau is the
# smallest value on the **dev** split that satisfies all three conditions:
# 1. precision of flagged CFPB units (is it really conduct, not control?) >= 0.90
# 2. control (`ok`) CFPB units flagged <= 10%
# 3. zero false flags on the dev SGD utterances (real clean agent speech)
# The price is recall: this is a *high-precision hint*, not a detector. The rules remain the gate.

# %%
import numpy as np

S = model.decision_function(Xdv)
order = np.argsort(-S, axis=1, kind="stable")
top, second = order[:, 0], order[:, 1]
margin = S[np.arange(len(S)), top] - S[np.arange(len(S)), second]
src_sgd = np.array([r["src"] == "sgd" for r in dv])
is_ctrl = np.array([r["label"] == "ok" and r["src"] == "cfpb" for r in dv])
is_conduct = np.array([r["label"] != "ok" for r in dv])
tau = None
for cand in np.arange(0.0, 6.0, 0.005):
    fl = (top != 0) & (margin >= cand)
    n_cf = int((fl & ~src_sgd).sum())
    prec = float((fl & is_conduct).sum()) / max(1, n_cf)
    ctrl_rate = float((fl & is_ctrl).sum()) / max(1, int(is_ctrl.sum()))
    if prec >= 0.90 and ctrl_rate <= 0.10 and int((fl & src_sgd).sum()) == 0:
        tau = round(float(cand), 3)
        break
assert tau is not None, "no tau satisfies the dev constraints"
print(f"tau = {tau}  dev: flagged={n_cf} precision={prec:.3f} control_flag_rate={ctrl_rate:.3f}")

# %% [markdown]
# ## 5.4 Save the float model for the export step
# Vocabulary order, coefficients and intercepts only. Nothing here is used at audit time.

# %%
vocab = sorted(vec.vocabulary_, key=vec.vocabulary_.get)
payload = {"classes": CLASSES, "C": C_star, "tau": tau, "sklearn": sklearn.__version__, "vocab": vocab,
           "coef": [e.coef_[0].tolist() for e in model.estimators_],
           "intercept": [float(e.intercept_[0]) for e in model.estimators_],
           "train_sha256": hashlib.sha256((ML / "train.jsonl").read_bytes()).hexdigest()}
(ML / "model_float.json").write_text(json.dumps(payload), encoding="utf-8")
print("saved", len(vocab), "features")
