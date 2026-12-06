import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voiceaudit.engine import audit_batch  # noqa: E402


def call(turns, tools=None, cid="c1", cust="u1", start="2026-03-03T06:30:00+00:00", tz=330, disp="PAID", agent="a1"):
    """turns: list of (speaker, text). Default start = 12:00 local at tz=330."""
    return {"call_id": cid, "agent_id": agent, "agent_version": "v1", "customer_id": cust, "start_utc": start,
            "tz_offset_min": tz, "disposition": disp, "tools": tools or [],
            "turns": [{"i": i, "speaker": s, "text": t} for i, (s, t) in enumerate(turns)]}


OPEN = ("agent", "Hi, I am Asha, an AI virtual assistant. This call is recorded.")


def rules_for(rec: dict) -> set:
    (v,) = audit_batch([rec])
    return {x["rule"] for x in v["violations"]}


def verdict(rec: dict) -> dict:
    return audit_batch([rec])[0]
