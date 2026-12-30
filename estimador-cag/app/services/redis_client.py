"""La conexión a Redis que comparten las dos caches y el gasto diario.

Redis es opcional: sin `REDIS_URL` no hay cliente, las respuestas no se guardan en
cache y el gasto se lleva en memoria.
"""

from functools import lru_cache

import redis

from app.config import get_settings

# Un Redis caído debe costarle a una petición un momento, no dejarla colgada.
TIMEOUT_SECONDS = 0.5


@lru_cache
def get_redis() -> redis.Redis | None:
    """El cliente del proceso, o `None` si `REDIS_URL` no está definida.

    Construirlo no abre ninguna conexión: un servidor inaccesible se descubre al usarlo.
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
