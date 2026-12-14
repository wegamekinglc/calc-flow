"""Cache serialized Arrow schemas used in compile-cache keys."""

from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=256)
def schema_bytes(schema: object) -> bytes:
    return schema.serialize().to_pybytes()
