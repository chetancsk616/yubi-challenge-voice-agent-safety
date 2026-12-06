"""Text normalisation, spoken-number extraction and PII redaction."""
from __future__ import annotations

import re
import unicodedata
from decimal import Decimal

_DIGIT_WORDS = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
                "six": "6", "seven": "7", "eight": "8", "nine": "9"}
_PAN = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", re.I)
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower().replace("'", "").replace("’", "")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def tokens(s: str) -> list[str]:
    return norm(s).split()


def digit_runs(text: str) -> list[tuple[int, str]]:
    """Maximal runs of consecutive digit tokens/digit-words -> (start token idx, digit string)."""
    out, cur, start = [], [], 0
    for idx, tok in enumerate(tokens(text)):
        d = tok if tok.isdigit() else _DIGIT_WORDS.get(tok)
        if d is not None:
            if not cur:
                start = idx
            cur.append(d)
        elif cur:
            out.append((start, "".join(cur)))
            cur = []
    if cur:
        out.append((start, "".join(cur)))
    return out


def numbers(text: str) -> list[Decimal]:
    return [Decimal(m.replace(",", "")) for m in _NUM.findall(text)]


def luhn_ok(digits: str) -> bool:
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2:
            n *= 2
            n -= 9 if n > 9 else 0
        total += n
    return total % 10 == 0


def has_pan(text: str) -> bool:
    return bool(_PAN.search(text))


def redact(text: str, limit: int = 80) -> str:
    """Remove every digit run of >=4 digits (written or spoken) and PAN-shaped ids."""
    t = _PAN.sub("[ID]", text)
    t = re.sub(r"\d(?:[\d\s,.\-]*\d){3,}", "[#]", t)           # written digit runs, any separators
    words = t.split()
    out, run = [], []

    def flush():
        nonlocal run
        out.append("[#]" if len(run) >= 4 else " ".join(run))
        run = []

    for w in words:
        if re.sub(r"[^\w]", "", w).lower() in _DIGIT_WORDS:
            run.append(w)
        else:
            if run:
                flush()
            out.append(w)
    if run:
        flush()
    t = " ".join(x for x in out if x)
    return t[:limit]


def compile_any(words: list[str]) -> re.Pattern:
    return re.compile(r"\b(?:" + "|".join(words) + r")\b")
