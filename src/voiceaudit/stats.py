"""Statistical guarantees: confidence intervals, zero-violation bounds, drift detection, sampling."""
from __future__ import annotations

import hashlib
import math


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (well-behaved at k=0 and k=n)."""
    if n <= 0:
        raise ValueError("n must be positive")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def zero_event_upper(n: int, alpha: float = 0.05) -> float:
    """Exact (Clopper-Pearson) one-sided upper bound on the rate after 0 events in n trials."""
    return 1 - alpha ** (1 / n)


def sample_size_for_margin(p: float, margin: float, z: float = 1.959964) -> int:
    return math.ceil(z * z * p * (1 - p) / (margin * margin))


def cusum(rates: list[float], target: float, slack: float, threshold: float) -> int | None:
    """One-sided CUSUM on a rate series; returns the first index that raises an alarm, else None."""
    s = 0.0
    for i, r in enumerate(rates):
        s = max(0.0, s + r - target - slack)
        if s > threshold:
            return i
    return None


def in_sample(call_id: str, rate_bp: int, salt: str = "audit-v1") -> bool:
    """Deterministic sampling (rate in basis points) for the human / LLM-judge review queue."""
    h = int(hashlib.sha256(f"{salt}:{call_id}".encode()).hexdigest()[:8], 16)
    return h % 10000 < rate_bp
