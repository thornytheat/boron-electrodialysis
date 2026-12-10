"""Contracts for membrane fouling detection, attenuation, and quarantine holds."""

from __future__ import annotations

from dataclasses import dataclass, field


class StaleRevisionError(RuntimeError):
    """Raised when an operation targets a superseded membrane revision."""


@dataclass(frozen=True)
class FoulingPolicy:
    """Thresholds for fouling attenuation, hard quarantine, and score scaling."""

    hard_resistance_ohm_cm2: float = 18.0
    attenuate_z_threshold: float = 2.5
    quarantine_z_threshold: float = 4.5
    min_conductivity_ms_cm: float = 45.0
    score_temperature: float = 10.0
    min_attenuation_factor: float = 0.15

    def __post_init__(self) -> None:
        if self.score_temperature <= 0.0:
            raise ValueError("score_temperature must be positive")
        if self.quarantine_z_threshold < self.attenuate_z_threshold:
            raise ValueError("quarantine_z_threshold must be >= attenuate_z_threshold")


@dataclass(frozen=True)
class QuarantineDecision:
    """Per-stack attenuation and quarantine verdict for one membrane revision."""

    stack_id: str
    membrane_revision: int
    status: str
    attenuation: float
    mean_resistance_ohm_cm2: float
    mean_conductivity_ms_cm: float
    robust_zscore: float
    conductivity_weight: float
    reason: str

    def to_dict(self) -> dict[str, object]:
        """Serialize quarantine decision for persistence and HTTP telemetry."""
        return {
            "stack_id": self.stack_id,
            "membrane_revision": self.membrane_revision,
            "status": self.status,
            "attenuation": self.attenuation,
            "mean_resistance_ohm_cm2": self.mean_resistance_ohm_cm2,
            "mean_conductivity_ms_cm": self.mean_conductivity_ms_cm,
            "robust_zscore": self.robust_zscore,
            "conductivity_weight": self.conductivity_weight,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class FoulingAssessment:
    """Revision-scoped fouling evaluation across all observed membrane stacks."""

    membrane_revision: int
    decisions: tuple[QuarantineDecision, ...] = field(default_factory=tuple)
    attenuations: dict[str, float] = field(default_factory=dict)
    quarantined_stacks: tuple[str, ...] = field(default_factory=tuple)
    attenuated_stacks: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        """Serialize cycle-level fouling evaluation."""
        return {
            "membrane_revision": self.membrane_revision,
            "quarantined_stacks": list(self.quarantined_stacks),
            "attenuated_stacks": list(self.attenuated_stacks),
            "attenuations": dict(self.attenuations),
            "decisions": [item.to_dict() for item in self.decisions],
        }
