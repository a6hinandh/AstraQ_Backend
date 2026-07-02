"""
backend/answer_cache.py
Simple in-memory TTL cache for domain answers (no user-private data).

For multi-instance deployment, replace with Redis-backed caching.
"""

import os
import time
import hashlib
import logging
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)

_DEFAULT_TTL = 86400  # 24 hours


def _get_ttl() -> int:
    raw = os.getenv("ANSWER_CACHE_TTL_SECONDS", "")
    try:
        ttl = int(raw) if raw else _DEFAULT_TTL
    except ValueError:
        ttl = _DEFAULT_TTL
    return max(ttl, 1)


def _is_enabled() -> bool:
    val = os.getenv("ENABLE_ANSWER_CACHE", "true").strip().lower()
    return val in ("true", "1", "yes", "on")


def _make_key(question: str, mode: str) -> str:
    normalized = question.strip().lower()
    raw = f"{normalized}|{mode}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


class AnswerCache:
    def __init__(self) -> None:
        self._store: Dict[str, Dict[str, Any]] = {}

    def get(self, question: str, mode: str) -> Optional[Dict[str, Any]]:
        if not _is_enabled():
            return None

        key = _make_key(question, mode)
        entry = self._store.get(key)
        if entry is None:
            return None

        if time.time() > entry["expires"]:
            del self._store[key]
            return None

        return entry["value"]

    def set(self, question: str, mode: str, value: Dict[str, Any]) -> None:
        if not _is_enabled():
            return

        key = _make_key(question, mode)
        self._store[key] = {
            "value": value,
            "expires": time.time() + _get_ttl(),
        }

        # Evict expired entries periodically (simple heuristic)
        if len(self._store) > 500:
            now = time.time()
            self._store = {
                k: v for k, v in self._store.items()
                if v["expires"] > now
            }


_cache = AnswerCache()


def get_cached_answer(question: str, mode: str) -> Optional[Dict[str, Any]]:
    return _cache.get(question, mode)


def set_cached_answer(question: str, mode: str, value: Dict[str, Any]) -> None:
    _cache.set(question, mode, value)
