"""Cache de las respuestas del modelo por coincidencia exacta, en Redis.

La clave es un hash de todo lo que se envía al modelo: el system prompt, la
conversación entera, el modelo y los parámetros de generación. Si cambia
cualquiera de ellos (otro ejemplo, un turno anterior, un token más de límite) es
otra pregunta, así que nunca hay que vaciar nada a mano.

La cache nunca rompe una petición: sin Redis, o con Redis caído, toda lectura es
un fallo de cache y toda escritura se descarta.

`cache_key` es pura; `read` y `write` hablan con Redis.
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
    """La clave de un intercambio: igual para preguntas iguales, en cualquier orden de `params`."""
    question = {"system": system, "messages": list(messages), "model": model, "params": params}
    canonical = json.dumps(question, sort_keys=True, ensure_ascii=False)
    return KEY_PREFIX + sha256(canonical.encode()).hexdigest()


def read(key: str) -> dict[str, Any] | None:
    """La respuesta guardada con una clave; `None` si no está o si no se puede preguntar a Redis."""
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
    """Guardar una respuesta durante `CACHE_TTL_SECONDS`; sin Redis disponible, no hace nada."""
    if (client := get_redis()) is None:
        return
    try:
        client.setex(key, get_settings().cache_ttl_seconds, json.dumps(dict(answer)))
    except redis.RedisError as error:
        log.warning("cache_unavailable", operation="write", error=str(error))
