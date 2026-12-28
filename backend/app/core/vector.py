from typing import Any

import numpy as np
from pgvector.sqlalchemy import Vector
from sqlalchemy import LargeBinary
from sqlalchemy.types import TypeDecorator

EMBEDDING_DIM = 512


# shortcut: in-memory NumPy cosine over user's same-slot closet; switch to pgvector <=> ANN if slot > 5k items
def cosine_similarity(a: Any, b: Any) -> float:
    if a is None or b is None:
        return 0.0
    va = np.asarray(a, dtype=np.float32).reshape(-1)
    vb = np.asarray(b, dtype=np.float32).reshape(-1)
    if va.shape != vb.shape or va.size == 0:
        return 0.0
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 1e-8 or not np.isfinite(denom):
        return 0.0
    return float(np.dot(va, vb) / denom)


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
