"""Tamper-evident audit trail: SHA-256 hash chain over canonical verdict JSON."""
from __future__ import annotations

import hashlib
import json

GENESIS = "0" * 64


def canonical(v: dict) -> bytes:
    return json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def chain(verdicts: list[dict]) -> list[str]:
    h, out = GENESIS, []
    for v in verdicts:
        h = hashlib.sha256(h.encode() + canonical(v)).hexdigest()
        out.append(h)
    return out


def head(verdicts: list[dict]) -> str:
    c = chain(verdicts)
    return c[-1] if c else GENESIS


def verify(verdicts: list[dict], expected_head: str) -> bool:
    return head(verdicts) == expected_head
