"""Exact-match cache of the model's answers, in Redis.

The key is a hash of everything that is sent to the model: the system prompt,
the whole conversation, the model and the generation parameters. Change any of
them (another example, an earlier turn, one more token allowed) and it is a
different question, so nothing has to be flushed by hand.

The cache never breaks a request: without Redis, or with Redis down, every
lookup is a miss and every write is dropped.
"""

import json
from collections.abc import Mapping, Sequence
from hashlib import sha256
from typing import Any

import redis
import structlog

from app.config import get_settings
from app.services.redis_client import get_redis

log = structlog.get_logger()

KEY_PREFIX = "estimation:"


def cache_key(
    system: str, messages: Sequence[Mapping[str, str]], model: str, **params: Any
) -> str:
    """The key of one exchange: equal for equal questions, whatever the order of `params`."""
    question = {"system": system, "messages": list(messages), "model": model, "params": params}
    canonical = json.dumps(question, sort_keys=True, ensure_ascii=False)
    return KEY_PREFIX + sha256(canonical.encode()).hexdigest()


def read(key: str) -> dict[str, Any] | None:
    """The answer stored under a key; None on a miss, and when Redis cannot be asked."""
    if (client := get_redis()) is None:
        return None
    try:
        stored = client.get(key)
    except redis.RedisError as error:
        log.warning("cache_unavailable", operation="read", error=str(error))
        return None
    log.debug("cache_hit" if stored else "cache_miss", key=key)
    return json.loads(stored) if stored else None


def write(key: str, answer: Mapping[str, Any]) -> None:
    """Keep an answer for `CACHE_TTL_SECONDS`."""
    if (client := get_redis()) is None:
        return
    try:
        client.setex(key, get_settings().cache_ttl_seconds, json.dumps(dict(answer)))
    except redis.RedisError as error:
        log.warning("cache_unavailable", operation="write", error=str(error))
