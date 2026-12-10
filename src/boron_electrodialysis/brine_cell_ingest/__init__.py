"""Electrodialysis membrane-pair telemetry ingestion and causal window fencing."""

from .contracts import (
    BrineCellReading,
    CellRejection,
    IngestSummary,
    IngestWindowPolicy,
)
from .service import (
    BrineCellIngestService,
    build_canonical_key,
    compute_batch_fingerprint,
    compute_submission_fingerprint,
    reading_from_mapping,
)

__all__ = [
    "BrineCellIngestService",
    "BrineCellReading",
    "CellRejection",
    "IngestSummary",
    "IngestWindowPolicy",
    "build_canonical_key",
    "compute_batch_fingerprint",
    "compute_submission_fingerprint",
    "reading_from_mapping",
]
