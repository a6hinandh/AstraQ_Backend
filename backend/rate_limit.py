"""
backend/rate_limit.py
Simple in-memory sliding-window rate limiter for single-instance deployment.

For multi-instance production, replace with Redis-backed limiting.
"""

import os
import time
import logging
from collections import defaultdict
from typing import Dict, Tuple

logger = logging.getLogger(__name__)

_DEFAULT_LIMIT = 20  # requests per minute
_DEFAULT_WINDOW = 60  # seconds


def _get_config() -> Tuple[int, int]:
    raw = os.getenv("CHAT_RATE_LIMIT_PER_MINUTE", "")
    try:
        limit = int(raw) if raw else _DEFAULT_LIMIT
    except ValueError:
        limit = _DEFAULT_LIMIT
    return max(limit, 1), _DEFAULT_WINDOW


class InMemoryRateLimiter:
    """Sliding-window rate limiter. Not safe for multi-instance without shared state."""

    def __init__(self) -> None:
        self._hits: Dict[str, list[float]] = defaultdict(list)

    def is_allowed(self, key: str) -> bool:
        limit, window = _get_config()
        now = time.time()
        cutoff = now - window

        # Evict old entries
        self._hits[key] = [t for t in self._hits[key] if t > cutoff]

        if len(self._hits[key]) >= limit:
            return False

        self._hits[key].append(now)
        return True

    def remaining(self, key: str) -> int:
        limit, window = _get_config()
        now = time.time()
        cutoff = now - window
        current = sum(1 for t in self._hits[key] if t > cutoff)
        return max(limit - current, 0)


_limiter = InMemoryRateLimiter()


def check_rate_limit(identifier: str) -> None:
    """
    Raise HTTPException 429 if rate limit exceeded.
    identifier should be Firebase UID or client IP.
    """
    from fastapi import HTTPException

    if not _limiter.is_allowed(identifier):
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Please try again later.")


def get_rate_limit_headers(identifier: str) -> Dict[str, str]:
    limit, _ = _get_config()
    remaining = _limiter.remaining(identifier)
    return {
        "X-RateLimit-Limit": str(limit),
        "X-RateLimit-Remaining": str(remaining),
    }
