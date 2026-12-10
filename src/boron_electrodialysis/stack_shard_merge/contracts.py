"""Contracts for exact Fraction-quantized membrane shard merging and retraction."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction


@dataclass(frozen=True)
class ShardMergePolicy:
    """Quantization precision and weighting bounds for exact shard reductions."""

    quantize_scale: int = 1_000_000_000
    min_attenuation: float = 0.0
    max_attenuation: float = 1.0

    def __post_init__(self) -> None:
        if self.quantize_scale <= 0:
            raise ValueError("quantize_scale must be a positive integer")
        if self.min_attenuation < 0.0 or self.max_attenuation < self.min_attenuation:
            raise ValueError("invalid attenuation bounds")


@dataclass(frozen=True)
class QuantizedCellContribution:
    """Exact rational contribution of a single active membrane cell."""

    cell_id: str
    stack_id: str
    sample_ts_ms: int
    weight: Fraction
    desalination_ratio: Fraction
    boron_extraction_flux: Fraction
    current_efficiency: Fraction
    attenuation: Fraction = Fraction(1, 1)


@dataclass(frozen=True)
class ExactStackAccumulator:
    """Associative, commutative, invertible rational accumulator over membrane cells."""

    count: int = 0
    weight_sum: Fraction = Fraction(0, 1)
    desalt_sum: Fraction = Fraction(0, 1)
    desalt_sq_sum: Fraction = Fraction(0, 1)
    weighted_desalt_sum: Fraction = Fraction(0, 1)
    boron_flux_sum: Fraction = Fraction(0, 1)
    current_eff_sum: Fraction = Fraction(0, 1)
    stack_counts: tuple[tuple[str, int], ...] = field(default_factory=tuple)

    def exact_key(self) -> tuple[int, str, str, str, str, str, str]:
        """Return canonical exact rational signature for bit-level parity checks."""
        return (
            self.count,
            f"{self.weight_sum.numerator}/{self.weight_sum.denominator}",
            f"{self.desalt_sum.numerator}/{self.desalt_sum.denominator}",
            f"{self.desalt_sq_sum.numerator}/{self.desalt_sq_sum.denominator}",
            f"{self.weighted_desalt_sum.numerator}/{self.weighted_desalt_sum.denominator}",
            f"{self.boron_flux_sum.numerator}/{self.boron_flux_sum.denominator}",
            f"{self.current_eff_sum.numerator}/{self.current_eff_sum.denominator}",
        )


@dataclass(frozen=True)
class ReducedStackReport:
    """Canonicalized floating-point projection plus exact rational audit digest."""

    cell_count: int
    mean_desalination_rate: float
    weighted_desalination_rate: float
    desalination_variance: float
    mean_boron_extraction_flux: float
    mean_current_efficiency: float
    total_effective_weight: float
    exact_signature: tuple[int, str, str, str, str, str, str]
    per_stack_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        """Serialize reduced membrane-stack metrics for API and CLI output."""
        return {
            "cell_count": self.cell_count,
            "mean_desalination_rate": self.mean_desalination_rate,
            "weighted_desalination_rate": self.weighted_desalination_rate,
            "desalination_variance": self.desalination_variance,
            "mean_boron_extraction_flux": self.mean_boron_extraction_flux,
            "mean_current_efficiency": self.mean_current_efficiency,
            "total_effective_weight": self.total_effective_weight,
            "exact_signature": list(self.exact_signature),
            "per_stack_counts": dict(self.per_stack_counts),
        }
