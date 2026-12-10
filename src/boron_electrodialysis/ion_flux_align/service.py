"""Shift-invariant dispersion scaling and extreme-safe polarization weighting."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from boron_electrodialysis.brine_cell_ingest.contracts import BrineCellReading

from .contracts import (
    AlignedFluxBatch,
    AlignedIonCell,
    ChannelDispersion,
    FluxAlignmentConfig,
)


def compute_shifted_dispersion(
    channel: str,
    values: Sequence[float],
    variance_floor: float = 1e-12,
) -> ChannelDispersion:
    """Compute mean and population variance with an offset anchor to avoid cancellation."""
    n = len(values)
    if n == 0:
        return ChannelDispersion(channel, 0, 0.0, 0.0, 0.0, 0.0, True)

    ordered = sorted(values)
    anchor = ordered[0]
    shifted = [x - anchor for x in ordered]
    shifted_mean = math.fsum(shifted) / float(n)
    mean = anchor + shifted_mean
    centered = [d - shifted_mean for d in shifted]
    sq_sum = math.fsum(c * c for c in centered)
    corr = math.fsum(centered)
    variance = max(0.0, (sq_sum - (corr * corr) / float(n)) / float(n))
    zero_spread = variance <= variance_floor
    stddev = 0.0 if zero_spread else math.sqrt(variance)
    return ChannelDispersion(channel, n, anchor, mean, 0.0 if zero_spread else variance, stddev, zero_spread)


def stabilized_polarization_weights(
    raw_scores: Sequence[float],
    temperature: float = 0.25,
) -> tuple[float, ...]:
    """Normalize extreme polarization scores via max-shifted exponentials."""
    if not raw_scores:
        return ()
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    scaled = [score / temperature for score in raw_scores]
    peak = max(scaled)
    shifted_exp = [math.exp(max(-700.0, val - peak)) for val in scaled]
    denom = math.fsum(shifted_exp)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / float(len(raw_scores))
        return tuple(uniform for _ in raw_scores)
    return tuple(val / denom for val in shifted_exp)


class IonFluxAlignService:
    """Aligns membrane-pair ion channels with zero-spread and empty-stack guards."""

    def __init__(self, config: FluxAlignmentConfig | None = None) -> None:
        self._config = config or FluxAlignmentConfig()

    @property
    def config(self) -> FluxAlignmentConfig:
        """Expose immutable alignment settings."""
        return self._config

    def _is_eligible(self, reading: BrineCellReading) -> bool:
        if reading.is_padding or reading.acid_wash or not reading.active_mask:
            return False
        values = (
            reading.boron_mg_l,
            reading.feed_salinity_g_l,
            reading.diluate_salinity_g_l,
            reading.limiting_current_a_m2,
            reading.applied_current_a_m2,
            reading.stack_voltage_v,
            reading.conductivity_ms_cm,
            reading.membrane_resistance_ohm_cm2,
        )
        return all(math.isfinite(v) for v in values) and (
            reading.feed_salinity_g_l >= self._config.min_salinity_floor and reading.limiting_current_a_m2 > 0.0
        )

    def _safe_zscore(self, value: float, stats: ChannelDispersion) -> float:
        if stats.zero_spread_guarded or stats.stddev <= 0.0:
            return 0.0
        return ((value - stats.anchor) - (stats.mean - stats.anchor)) / stats.stddev

    def _compute_cell_metrics(self, reading: BrineCellReading) -> tuple[float, float, float, float]:
        desalt = max(0.0, min(1.0, (reading.feed_salinity_g_l - reading.diluate_salinity_g_l) / reading.feed_salinity_g_l))
        pol_ratio = reading.applied_current_a_m2 / reading.limiting_current_a_m2
        safe_v = max(1e-3, reading.stack_voltage_v)
        cur_eff = min(1.5, max(0.0, (desalt * reading.applied_current_a_m2) / (safe_v * 10.0)))
        boron_flux = reading.boron_mg_l * desalt * (1.0 / (1.0 + max(0.0, pol_ratio - 0.85)))
        return desalt, boron_flux, cur_eff, pol_ratio

    def align_cells(self, readings: Iterable[BrineCellReading]) -> AlignedFluxBatch:
        """Produce order-invariant normalized ion-flux cells for downstream merging."""
        eligible: list[BrineCellReading] = []
        masked_skipped = 0
        for reading in readings:
            if self._is_eligible(reading):
                eligible.append(reading)
            else:
                masked_skipped += 1
        eligible.sort(key=lambda r: (r.stack_id, r.cell_id, r.sample_ts_ms))

        vf = self._config.variance_floor
        if not eligible:
            return AlignedFluxBatch(
                cells=(),
                boron_stats=compute_shifted_dispersion("boron_mg_l", (), vf),
                salinity_stats=compute_shifted_dispersion("feed_salinity_g_l", (), vf),
                limiting_current_stats=compute_shifted_dispersion("limiting_current_a_m2", (), vf),
                empty_stack_guarded=True,
                masked_skipped=masked_skipped,
                polarization_weight_sum=0.0,
                notes=("empty_active_stack_guarded",),
            )

        boron_stats = compute_shifted_dispersion("boron_mg_l", [r.boron_mg_l for r in eligible], vf)
        salinity_stats = compute_shifted_dispersion("feed_salinity_g_l", [r.feed_salinity_g_l for r in eligible], vf)
        current_stats = compute_shifted_dispersion("limiting_current_a_m2", [r.limiting_current_a_m2 for r in eligible], vf)
        metrics = [self._compute_cell_metrics(r) for r in eligible]
        pol_weights = stabilized_polarization_weights([1.0 - item[3] for item in metrics], self._config.polarization_temperature)

        aligned_cells = tuple(
            AlignedIonCell(
                cell_id=r.cell_id,
                stack_id=r.stack_id,
                sample_ts_ms=r.sample_ts_ms,
                desalination_ratio=desalt,
                boron_extraction_flux=boron_flux,
                current_efficiency=cur_eff,
                boron_zscore=self._safe_zscore(r.boron_mg_l, boron_stats),
                salinity_zscore=self._safe_zscore(r.feed_salinity_g_l, salinity_stats),
                limiting_current_zscore=self._safe_zscore(r.limiting_current_a_m2, current_stats),
                polarization_ratio=pol_ratio,
                polarization_weight=weight,
                membrane_resistance_ohm_cm2=r.membrane_resistance_ohm_cm2,
                conductivity_ms_cm=r.conductivity_ms_cm,
                stack_voltage_v=r.stack_voltage_v,
            )
            for r, (desalt, boron_flux, cur_eff, pol_ratio), weight in zip(eligible, metrics, pol_weights)
        )
        notes = tuple(
            label
            for flag, label in (
                (boron_stats.zero_spread_guarded, "boron_zero_spread_guarded"),
                (salinity_stats.zero_spread_guarded, "salinity_zero_spread_guarded"),
                (current_stats.zero_spread_guarded, "limiting_current_zero_spread_guarded"),
            )
            if flag
        )
        return AlignedFluxBatch(
            cells=aligned_cells,
            boron_stats=boron_stats,
            salinity_stats=salinity_stats,
            limiting_current_stats=current_stats,
            empty_stack_guarded=False,
            masked_skipped=masked_skipped,
            polarization_weight_sum=math.fsum(pol_weights),
            notes=notes,
        )
