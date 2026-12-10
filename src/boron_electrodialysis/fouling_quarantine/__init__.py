"""Membrane scaling/fouling outlier attenuation, quarantine, and revision gating."""

from .contracts import (
    FoulingAssessment,
    FoulingPolicy,
    QuarantineDecision,
    StaleRevisionError,
)
from .service import (
    FoulingQuarantineService,
    stabilized_conductivity_scores,
)

__all__ = [
    "FoulingAssessment",
    "FoulingPolicy",
    "FoulingQuarantineService",
    "QuarantineDecision",
    "StaleRevisionError",
    "stabilized_conductivity_scores",
]
