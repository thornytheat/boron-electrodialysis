"""Multi-schedule numerical invariance suite and bounded-memory tracemalloc probe."""

from .contracts import (
    FaultReplayReport,
    LinearMemoryProbeReport,
    ParitySuiteReport,
    ScheduleOutcome,
)
from .service import (
    DesaltVerifierService,
    generate_synthetic_readings,
)

__all__ = [
    "DesaltVerifierService",
    "FaultReplayReport",
    "LinearMemoryProbeReport",
    "ParitySuiteReport",
    "ScheduleOutcome",
    "generate_synthetic_readings",
]
