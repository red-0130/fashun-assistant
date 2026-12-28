from typing import Any

import numpy as np
from pgvector.sqlalchemy import Vector
from sqlalchemy import LargeBinary
from sqlalchemy.types import TypeDecorator

# shortcut: similarity search deferred to M4 (Buy/Not first uses cosine search)
EMBEDDING_DIM = 512


class Embedding(TypeDecorator[np.ndarray]):
    """512-d float32 embedding: pgvector VECTOR(512) on Postgres, BLOB on SQLite."""

    impl = LargeBinary
    cache_ok = True
    dim = EMBEDDING_DIM

    def load_dialect_impl(self, dialect: Any) -> Any:
        if dialect.name == "postgresql":
            return dialect.type_descriptor(Vector(self.dim))
        return dialect.type_descriptor(LargeBinary())

    def process_bind_param(self, value: Any, dialect: Any) -> Any:
        if value is None:
            return None
        arr = np.asarray(value, dtype=np.float32)
        if arr.shape != (self.dim,):
            raise ValueError(f"Expected ({self.dim},) embedding, got {arr.shape}")
        if dialect.name == "postgresql":
            return arr
        return arr.tobytes()

    def process_result_value(self, value: Any, dialect: Any) -> np.ndarray | None:
        if value is None:
            return None
        if dialect.name == "postgresql":
            return np.asarray(value, dtype=np.float32)
        return np.frombuffer(value, dtype=np.float32).copy()
