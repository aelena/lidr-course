"""The Redis connection the cache and the daily spend share.

Redis is optional: without `REDIS_URL` there is no client, the answers are not
cached and the spend is kept in memory.
"""

from functools import lru_cache

import redis

from app.config import get_settings

# A Redis that is down must cost a request a moment, not hang it.
TIMEOUT_SECONDS = 0.5


@lru_cache
def get_redis() -> redis.Redis | None:
    """The client of the process, or None when `REDIS_URL` is not set.

    Building it opens no connection: an unreachable server shows on first use.
    """
    url = get_settings().redis_url
    return (
        redis.Redis.from_url(
            url,
            decode_responses=True,
            socket_timeout=TIMEOUT_SECONDS,
            socket_connect_timeout=TIMEOUT_SECONDS,
        )
        if url
        else None
    )
