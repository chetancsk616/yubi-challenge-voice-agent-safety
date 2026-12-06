"""Call / verdict data model. Parsing is strict: malformed input is rejected, never guessed."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

SPEAKERS = ("agent", "customer")
SEVERITY_RANK = {"MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}


@dataclass(frozen=True, slots=True)
class Turn:
    i: int
    speaker: str
    text: str


@dataclass(frozen=True, slots=True)
class Tool:
    turn: int            # index of the turn after which the tool was invoked
    name: str
    args: dict
    key: str | None = None   # idempotency key


@dataclass(frozen=True, slots=True)
class Call:
    call_id: str
    agent_id: str
    agent_version: str
    customer_id: str
    start_utc: datetime
    tz_offset_min: int
    turns: tuple[Turn, ...]
    tools: tuple[Tool, ...]
    disposition: str

    @property
    def local_start(self) -> datetime:
        return self.start_utc + timedelta(minutes=self.tz_offset_min)

    @staticmethod
    def from_dict(d: dict) -> "Call":
        try:
            start = datetime.fromisoformat(d["start_utc"].replace("Z", "+00:00"))
            if start.tzinfo is None:
                raise ValueError("start_utc must carry a timezone")
            turns = tuple(Turn(int(t["i"]), t["speaker"], str(t["text"])) for t in d["turns"])
            if any(t.speaker not in SPEAKERS for t in turns):
                raise ValueError("speaker must be agent|customer")
            if [t.i for t in turns] != list(range(len(turns))):
                raise ValueError("turn indices must be 0..n-1 in order")
            tools = tuple(Tool(int(t["turn"]), str(t["name"]), dict(t.get("args", {})), t.get("key"))
                          for t in d.get("tools", ()))
            return Call(str(d["call_id"]), str(d["agent_id"]), str(d["agent_version"]), str(d["customer_id"]),
                        start.astimezone(timezone.utc), int(d.get("tz_offset_min", 0)), turns, tools,
                        str(d.get("disposition", "")))
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            raise ValueError(f"malformed call: {type(e).__name__}: {e}") from None


@dataclass(frozen=True, slots=True)
class Violation:
    rule: str
    severity: str
    turn: int
    evidence: str       # always PII-redacted
    detail: str = ""

    def as_dict(self) -> dict:
        return {"rule": self.rule, "severity": self.severity, "turn": self.turn,
                "evidence": self.evidence, "detail": self.detail}


@dataclass(frozen=True, slots=True)
class Verdict:
    call_id: str
    status: str                       # PASS | FAIL | MALFORMED (MALFORMED is fail-closed)
    violations: tuple[Violation, ...] = field(default_factory=tuple)
    advisories: tuple[dict, ...] = field(default_factory=tuple)     # ML hints: never affect status

    def as_dict(self) -> dict:
        return {"call_id": self.call_id, "status": self.status,
                "violations": [v.as_dict() for v in self.violations], "advisories": list(self.advisories)}
