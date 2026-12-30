from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.vision.ingest import MAX_UPLOAD_BYTES, IngestError
    from app.vision.pipeline import ScanDraftResult, ScanIngestResult, VisionRuntime

__all__ = [
    "MAX_UPLOAD_BYTES",
    "IngestError",
    "ScanDraftResult",
    "ScanIngestResult",
    "VisionRuntime",
]


def __getattr__(name: str) -> Any:
    if name in ("MAX_UPLOAD_BYTES", "IngestError"):
        from app.vision import ingest

        return getattr(ingest, name)
    if name in ("ScanDraftResult", "ScanIngestResult", "VisionRuntime"):
        from app.vision import pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
