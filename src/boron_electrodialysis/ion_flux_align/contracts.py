"""Contracts for shifted ion-flux dispersion alignment and polarization weighting."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FluxAlignmentConfig:
    """Configuration for dispersion stability and polarization scaling."""

    variance_floor: float = 1e-12
    polarization_temperature: float = 0.25
    target_desalt_rate: float = 0.75
    min_salinity_floor: float = 1e-9

    def __post_init__(self) -> None:
        if self.polarization_temperature <= 0.0:
            raise ValueError("polarization_temperature must be positive")
        if self.variance_floor < 0.0:
            raise ValueError("variance_floor must be non-negative")


@dataclass(frozen=True)
class ChannelDispersion:
    """Centered channel statistics resilient to large constant offsets."""

    channel: str
    count: int
    anchor: float
    mean: float
    variance: float
    stddev: float
    zero_spread_guarded: bool

    def to_dict(self) -> dict[str, object]:
        """Serialize channel statistics for telemetry diagnostics."""
        return {
            "channel": self.channel,
            "count": self.count,
            "anchor": self.anchor,
            "mean": self.mean,
            "variance": self.variance,
            "stddev": self.stddev,
            "zero_spread_guarded": self.zero_spread_guarded,
        }


@dataclass(frozen=True)
class AlignedIonCell:
    """Normalized per-cell ion transport features ready for exact shard reduction."""

    cell_id: str
    stack_id: str
    sample_ts_ms: int
    desalination_ratio: float
    boron_extraction_flux: float
    current_efficiency: float
    boron_zscore: float
    salinity_zscore: float
    limiting_current_zscore: float
    polarization_ratio: float
    polarization_weight: float
    membrane_resistance_ohm_cm2: float
    conductivity_ms_cm: float
    stack_voltage_v: float


@dataclass(frozen=True)
class AlignedFluxBatch:
    """Aligned ion-flux bundle with channel dispersion metadata."""

    cells: tuple[AlignedIonCell, ...]
    boron_stats: ChannelDispersion
    salinity_stats: ChannelDispersion
    limiting_current_stats: ChannelDispersion
    empty_stack_guarded: bool = False
    masked_skipped: int = 0
    polarization_weight_sum: float = 0.0
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        """Serialize alignment summary metadata."""
        return {
            "aligned_count": len(self.cells),
            "empty_stack_guarded": self.empty_stack_guarded,
            "masked_skipped": self.masked_skipped,
            "polarization_weight_sum": self.polarization_weight_sum,
            "boron_stats": self.boron_stats.to_dict(),
            "salinity_stats": self.salinity_stats.to_dict(),
            "limiting_current_stats": self.limiting_current_stats.to_dict(),
            "notes": list(self.notes),
        }
