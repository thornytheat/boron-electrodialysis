"""Contracts for membrane-pair brine telemetry ingestion and window fencing."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class BrineCellReading:
    """Single telemetry measurement from an electrodialysis membrane pair."""

    cell_id: str
    stack_id: str
    sample_ts_ms: int
    boron_mg_l: float
    feed_salinity_g_l: float
    diluate_salinity_g_l: float
    limiting_current_a_m2: float
    applied_current_a_m2: float
    stack_voltage_v: float
    conductivity_ms_cm: float
    membrane_resistance_ohm_cm2: float
    active_mask: bool = True
    acid_wash: bool = False
    is_padding: bool = False

    def to_dict(self) -> dict[str, object]:
        """Serialize reading to a JSON-compatible dictionary."""
        return {
            "cell_id": self.cell_id,
            "stack_id": self.stack_id,
            "sample_ts_ms": self.sample_ts_ms,
            "boron_mg_l": self.boron_mg_l,
            "feed_salinity_g_l": self.feed_salinity_g_l,
            "diluate_salinity_g_l": self.diluate_salinity_g_l,
            "limiting_current_a_m2": self.limiting_current_a_m2,
            "applied_current_a_m2": self.applied_current_a_m2,
            "stack_voltage_v": self.stack_voltage_v,
            "conductivity_ms_cm": self.conductivity_ms_cm,
            "membrane_resistance_ohm_cm2": self.membrane_resistance_ohm_cm2,
            "active_mask": self.active_mask,
            "acid_wash": self.acid_wash,
            "is_padding": self.is_padding,
        }


@dataclass(frozen=True)
class IngestWindowPolicy:
    """Causal cycle window and sentinel filtering thresholds."""

    window_start_ms: int
    window_cutoff_ms: int
    sentinel_floor: float = -900.0
    min_feed_salinity_g_l: float = 1e-6
    allow_deduplication: bool = True

    def __post_init__(self) -> None:
        if self.window_cutoff_ms < self.window_start_ms:
            raise ValueError("window_cutoff_ms must be >= window_start_ms")


@dataclass(frozen=True)
class CellRejection:
    """Audit record explaining why a telemetry row was excluded."""

    cell_id: str
    stack_id: str
    sample_ts_ms: int
    reason: str


@dataclass(frozen=True)
class IngestSummary:
    """Result of causal window fencing, mask filtering, and canonical sorting."""

    accepted: tuple[BrineCellReading, ...]
    rejections: tuple[CellRejection, ...] = field(default_factory=tuple)
    future_dropped: int = 0
    expired_dropped: int = 0
    masked_dropped: int = 0
    invalid_dropped: int = 0
    duplicate_dropped: int = 0
    fingerprint: str = ""

    def to_dict(self) -> dict[str, object]:
        """Serialize ingestion diagnostics without leaking raw mutable lists."""
        return {
            "accepted_count": len(self.accepted),
            "rejected_count": len(self.rejections),
            "future_dropped": self.future_dropped,
            "expired_dropped": self.expired_dropped,
            "masked_dropped": self.masked_dropped,
            "invalid_dropped": self.invalid_dropped,
            "duplicate_dropped": self.duplicate_dropped,
            "fingerprint": self.fingerprint,
        }
