"""EXPERIMENT ONLY - REJECTED by its pre-registered gates (see 08_validate_sentiment_lexicon.py); not shipped in src/.
Deterministic lexicon sentiment (support signal only; never gates PASS/FAIL).

Integer arithmetic only: lexicon valences are tenths (VADER, MIT licence, C.J. Hutto), negation scales by -3/4 using
integer division, boosters add 3 tenths. No floats, no randomness, hash-pinned artefact verified on load.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from voiceaudit.text import norm

LEXICON_PATH = Path(__file__).resolve().parents[1] / "data" / "sentiment" / "sentiment_v1.json"
NEGATORS = frozenset("not no never cant cannot dont doesnt didnt wont wouldnt isnt arent wasnt werent hardly without "
                     "nothing neither nor nobody none couldnt shouldnt aint".split())
BOOSTERS = frozenset("very really extremely so totally completely absolutely incredibly utterly".split())
NEG_WINDOW = 3


class LexiconIntegrityError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def load(path: Path = LEXICON_PATH) -> dict:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != path.with_suffix(".sha256").read_text(encoding="ascii").strip():
        raise LexiconIntegrityError(f"{path.name} does not match its pinned SHA-256")
    return json.loads(raw)["valence"]


def _sign(x: int) -> int:
    return (x > 0) - (x < 0)


def score(text: str, lex: dict | None = None) -> int:
    """Sum of word valences in tenths (VADER scale x10). Negative = negative affect."""
    lex = lex or load()
    toks = norm(text).split()
    total = 0
    for i, t in enumerate(toks):
        v = lex.get(t)
        if not v:
            continue
        if i and toks[i - 1] in BOOSTERS:
            v += 3 * _sign(v)
        if any(p in NEGATORS for p in toks[max(0, i - NEG_WINDOW):i]):
            v = -_sign(v) * (abs(v) * 3 // 4)
        total += v
    return total
