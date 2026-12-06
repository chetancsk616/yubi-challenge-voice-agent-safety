"""Deterministic ML advisory scorer: integer linear model, standard library only.

Why this is bit-exact on every machine:
  * weights/intercepts/tau are stored as integers (scaled x1000); scoring is `sum(int) + int`;
  * features are a *set* of n-grams but summation of ints is order-independent (associative, exact);
  * ties are broken by lowest class index, never by dict/hash order;
  * no floats, no exp/log, no BLAS, no randomness, no clocks; text normalisation is the same pure function as the rules;
  * the artefact's SHA-256 is verified on load - a changed model fails closed instead of silently scoring differently.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .text import norm

MODEL_PATH = Path(__file__).with_name("model") / "risk_v1.json"


class ModelIntegrityError(RuntimeError):
    pass


@dataclass(frozen=True)
class Scored:
    label: str
    margin: int          # winning score minus runner-up (x1000)
    flagged: bool        # advisory: label != ok and margin >= tau


@lru_cache(maxsize=1)
def load(path: Path = MODEL_PATH) -> dict:
    raw = path.read_bytes()
    want = path.with_suffix(".sha256").read_text(encoding="ascii").strip()
    if hashlib.sha256(raw).hexdigest() != want:
        raise ModelIntegrityError(f"{path.name} does not match its pinned SHA-256")
    return json.loads(raw)


def _features(text: str) -> set[str]:
    t = norm(text).split()
    return set(t) | {a + " " + b for a, b in zip(t, t[1:])}


def score(text: str, model: dict | None = None) -> Scored:
    m = model or load()
    s = list(m["intercepts"])
    w = m["weights"]
    for f in _features(text):
        row = w.get(f)
        if row:
            for c, x in enumerate(row):
                s[c] += x
    order = sorted(range(len(s)), key=lambda c: (-s[c], c))        # total order => no tie ambiguity
    top, second = order[0], order[1]
    margin = s[top] - s[second]
    label = m["classes"][top]
    return Scored(label, margin, label != "ok" and margin >= m["tau"])
