"""Contracts for desalination schedule parity and bounded-memory verification."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ScheduleOutcome:
    """Numerical output captured under one execution/chunking schedule."""

    schedule_name: str
    cell_count: int
    mean_desalination_rate: float
    weighted_desalination_rate: float
    desalination_variance: float
    exact_signature: tuple[int, str, str, str, str, str, str]
    weights: tuple[float, float, float]

    def to_dict(self) -> dict[str, object]:
        """Serialize schedule result for diagnostic reports."""
        return {
            "schedule_name": self.schedule_name,
            "cell_count": self.cell_count,
            "mean_desalination_rate": self.mean_desalination_rate,
            "weighted_desalination_rate": self.weighted_desalination_rate,
            "desalination_variance": self.desalination_variance,
            "exact_signature": list(self.exact_signature),
            "weights": list(self.weights),
        }


@dataclass(frozen=True)
class ParitySuiteReport:
    """Cross-schedule bit-level invariance comparison report."""

    all_match: bool
    baseline_schedule: str
    mismatches: tuple[str, ...] = field(default_factory=tuple)
    outcomes: tuple[ScheduleOutcome, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        """Serialize parity report as structured JSON."""
        return {
            "all_match": self.all_match,
            "baseline_schedule": self.baseline_schedule,
            "mismatches": list(self.mismatches),
            "outcomes": [item.to_dict() for item in self.outcomes],
        }


@dataclass(frozen=True)
class LinearMemoryProbeReport:
    """Tracemalloc peak-memory scaling probe across two problem sizes."""

    small_n: int
    large_n: int
    small_peak_bytes: int
    large_peak_bytes: int
    size_ratio: float
    memory_ratio: float
    bytes_per_cell_large: float
    is_linear_bounded: bool

    def to_dict(self) -> dict[str, object]:
        """Serialize memory scaling probe diagnostics."""
        return {
            "small_n": self.small_n,
            "large_n": self.large_n,
            "small_peak_bytes": self.small_peak_bytes,
            "large_peak_bytes": self.large_peak_bytes,
            "size_ratio": self.size_ratio,
            "memory_ratio": self.memory_ratio,
            "bytes_per_cell_large": self.bytes_per_cell_large,
            "is_linear_bounded": self.is_linear_bounded,
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """Verification result for stale revisions, idempotency, retraction, and rollback."""

    parity_passed: bool
    stale_revision_blocked: bool
    idempotent_replay_verified: bool
    retraction_exact_parity: bool
    rollback_isolation_verified: bool
    content_conflict_verified: bool = False
    retraction_rebuild_consistency: bool = False
    details: dict[str, object] = field(default_factory=dict)

    @property
    def all_passed(self) -> bool:
        """Return True iff every fault-replay check succeeded."""
        return (
            self.parity_passed
            and self.stale_revision_blocked
            and self.idempotent_replay_verified
            and self.retraction_exact_parity
            and self.rollback_isolation_verified
            and self.content_conflict_verified
            and self.retraction_rebuild_consistency
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize fault-replay verification results."""
        return {
            "all_passed": self.all_passed,
            "parity_passed": self.parity_passed,
            "stale_revision_blocked": self.stale_revision_blocked,
            "idempotent_replay_verified": self.idempotent_replay_verified,
            "retraction_exact_parity": self.retraction_exact_parity,
            "rollback_isolation_verified": self.rollback_isolation_verified,
            "content_conflict_verified": self.content_conflict_verified,
            "retraction_rebuild_consistency": self.retraction_rebuild_consistency,
            "details": dict(self.details),
        }
