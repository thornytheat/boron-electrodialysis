"""Exact Fraction-backed shard reducer with invertible retraction and snapshots."""

from __future__ import annotations

from fractions import Fraction
import math
from typing import Iterable, Mapping

from boron_electrodialysis.brine_cell_ingest.contracts import BrineCellReading
from boron_electrodialysis.ion_flux_align.contracts import AlignedIonCell

from .contracts import (
    ExactStackAccumulator,
    QuantizedCellContribution,
    ReducedStackReport,
    ShardMergePolicy,
)


def quantize_fraction(value: float, scale: int = 1_000_000_000) -> Fraction:
    """Quantize a finite float onto an exact fixed-denominator rational lattice."""
    if not math.isfinite(value):
        raise ValueError(f"cannot quantize non-finite value: {value}")
    return Fraction(round(value * scale), scale)


def rational_to_float(value: Fraction) -> float:
    """Project an exact Fraction deterministically to IEEE-754 float."""
    return float(value)


def _merge_stack_counts(
    left: tuple[tuple[str, int], ...],
    right: tuple[tuple[str, int], ...],
    sign: int = 1,
) -> tuple[tuple[str, int], ...]:
    merged: dict[str, int] = dict(left)
    for stack_id, cnt in right:
        updated = merged.get(stack_id, 0) + (sign * cnt)
        if updated < 0:
            raise ValueError(f"retraction underflow for stack_id={stack_id}")
        if updated == 0:
            merged.pop(stack_id, None)
        else:
            merged[stack_id] = updated
    return tuple(sorted(merged.items()))


class StackShardMergeService:
    """Reduces membrane shards with exact rational arithmetic and version snapshots."""

    def __init__(self, policy: ShardMergePolicy | None = None) -> None:
        self._policy = policy or ShardMergePolicy()
        self._current_revision = 0
        self._accumulator = ExactStackAccumulator()
        self._revision_snapshots: dict[int, ExactStackAccumulator] = {0: ExactStackAccumulator()}

    @property
    def policy(self) -> ShardMergePolicy:
        """Return immutable merge quantization policy."""
        return self._policy

    @property
    def current_revision(self) -> int:
        """Return current committed membrane revision."""
        return self._current_revision

    @property
    def current_accumulator(self) -> ExactStackAccumulator:
        """Return current live exact rational accumulator."""
        return self._accumulator

    def _clamp_att(self, attenuation: float) -> float:
        return max(self._policy.min_attenuation, min(self._policy.max_attenuation, attenuation))

    def quantize_reading(
        self,
        reading: BrineCellReading,
        attenuation: float = 1.0,
    ) -> QuantizedCellContribution | None:
        """Convert one BrineCellReading into an exact quantized contribution."""
        if reading.is_padding or reading.acid_wash or not reading.active_mask:
            return None
        if reading.feed_salinity_g_l <= 0.0 or reading.limiting_current_a_m2 <= 0.0:
            return None
        desalt = max(0.0, min(1.0, (reading.feed_salinity_g_l - reading.diluate_salinity_g_l) / reading.feed_salinity_g_l))
        pol_ratio = reading.applied_current_a_m2 / reading.limiting_current_a_m2
        margin_weight = 1.0 / (1.0 + max(0.0, pol_ratio - 0.85))
        cur_eff = min(1.5, max(0.0, (desalt * reading.applied_current_a_m2) / (max(1e-3, reading.stack_voltage_v) * 10.0)))
        boron_flux = reading.boron_mg_l * desalt * margin_weight
        scale = self._policy.quantize_scale
        q_att = quantize_fraction(self._clamp_att(attenuation), scale)
        return QuantizedCellContribution(
            cell_id=reading.cell_id,
            stack_id=reading.stack_id,
            sample_ts_ms=reading.sample_ts_ms,
            weight=quantize_fraction(margin_weight, scale) * q_att,
            desalination_ratio=quantize_fraction(desalt, scale),
            boron_extraction_flux=quantize_fraction(boron_flux, scale),
            current_efficiency=quantize_fraction(cur_eff, scale),
            attenuation=q_att,
        )

    def quantize_aligned_cell(
        self,
        cell: AlignedIonCell,
        attenuation: float = 1.0,
    ) -> QuantizedCellContribution:
        """Convert an AlignedIonCell into an order-invariant quantized contribution."""
        margin_weight = 1.0 / (1.0 + max(0.0, cell.polarization_ratio - 0.85))
        scale = self._policy.quantize_scale
        q_att = quantize_fraction(self._clamp_att(attenuation), scale)
        return QuantizedCellContribution(
            cell_id=cell.cell_id,
            stack_id=cell.stack_id,
            sample_ts_ms=cell.sample_ts_ms,
            weight=quantize_fraction(margin_weight, scale) * q_att,
            desalination_ratio=quantize_fraction(cell.desalination_ratio, scale),
            boron_extraction_flux=quantize_fraction(cell.boron_extraction_flux, scale),
            current_efficiency=quantize_fraction(cell.current_efficiency, scale),
            attenuation=q_att,
        )

    def build_shard_from_readings(
        self,
        readings: Iterable[BrineCellReading],
        attenuations: Mapping[str, float] | None = None,
    ) -> ExactStackAccumulator:
        """Build an exact rational shard directly from raw membrane readings."""
        att_map = attenuations or {}
        contribs = [c for r in readings if (c := self.quantize_reading(r, att_map.get(r.stack_id, 1.0))) is not None]
        return self.reduce_contributions(contribs)

    def build_shard_from_aligned(
        self,
        cells: Iterable[AlignedIonCell],
        attenuations: Mapping[str, float] | None = None,
    ) -> ExactStackAccumulator:
        """Build an exact rational shard from aligned ion-flux cells."""
        att_map = attenuations or {}
        return self.reduce_contributions(
            self.quantize_aligned_cell(c, att_map.get(c.stack_id, 1.0)) for c in cells
        )

    def reduce_contributions(self, contributions: Iterable[QuantizedCellContribution]) -> ExactStackAccumulator:
        """Reduce quantized cell contributions via exact rational summation."""
        count = 0
        w_sum = d_sum = d_sq = wd_sum = b_sum = e_sum = Fraction(0, 1)
        stack_counts: dict[str, int] = {}
        for item in contributions:
            if item.attenuation == 0:
                continue
            count += 1
            w_sum += item.weight
            d_sum += item.desalination_ratio
            d_sq += item.desalination_ratio * item.desalination_ratio
            wd_sum += item.weight * item.desalination_ratio
            b_sum += item.boron_extraction_flux
            e_sum += item.current_efficiency
            stack_counts[item.stack_id] = stack_counts.get(item.stack_id, 0) + 1
        return ExactStackAccumulator(count, w_sum, d_sum, d_sq, wd_sum, b_sum, e_sum, tuple(sorted(stack_counts.items())))

    def merge_accumulators(self, accumulators: Iterable[ExactStackAccumulator]) -> ExactStackAccumulator:
        """Combine arbitrary shard accumulators with exact associative addition."""
        res = ExactStackAccumulator()
        for shard in accumulators:
            if shard.count == 0:
                continue
            res = ExactStackAccumulator(
                res.count + shard.count,
                res.weight_sum + shard.weight_sum,
                res.desalt_sum + shard.desalt_sum,
                res.desalt_sq_sum + shard.desalt_sq_sum,
                res.weighted_desalt_sum + shard.weighted_desalt_sum,
                res.boron_flux_sum + shard.boron_flux_sum,
                res.current_eff_sum + shard.current_eff_sum,
                _merge_stack_counts(res.stack_counts, shard.stack_counts, sign=1),
            )
        return res

    def subtract_accumulator(self, base: ExactStackAccumulator, retracted: ExactStackAccumulator) -> ExactStackAccumulator:
        """Invertibly subtract a retracted shard with zero floating-point drift."""
        if retracted.count == 0:
            return base
        if retracted.count > base.count:
            raise ValueError("cannot retract more cells than present in accumulator")
        return ExactStackAccumulator(
            base.count - retracted.count,
            base.weight_sum - retracted.weight_sum,
            base.desalt_sum - retracted.desalt_sum,
            base.desalt_sq_sum - retracted.desalt_sq_sum,
            base.weighted_desalt_sum - retracted.weighted_desalt_sum,
            base.boron_flux_sum - retracted.boron_flux_sum,
            base.current_eff_sum - retracted.current_eff_sum,
            _merge_stack_counts(base.stack_counts, retracted.stack_counts, sign=-1),
        )

    def commit_shard(self, shard: ExactStackAccumulator, revision: int) -> ReducedStackReport:
        """Commit a shard at a strictly advancing revision and snapshot state."""
        if revision <= self._current_revision:
            raise ValueError(f"stale revision {revision} <= current {self._current_revision}")
        self._accumulator = self.merge_accumulators((self._accumulator, shard))
        self._current_revision = revision
        self._revision_snapshots[revision] = self._accumulator
        return self.finalize_report(self._accumulator)

    def apply_retraction(self, retracted_shard: ExactStackAccumulator, new_revision: int) -> ReducedStackReport:
        """Retract a previously committed shard at a new monotonic revision."""
        if new_revision <= self._current_revision:
            raise ValueError(f"stale retraction revision {new_revision} <= current {self._current_revision}")
        self._accumulator = self.subtract_accumulator(self._accumulator, retracted_shard)
        self._current_revision = new_revision
        self._revision_snapshots[new_revision] = self._accumulator
        return self.finalize_report(self._accumulator)

    def rebuild_from_entries(
        self,
        entries: Iterable[tuple[int, ExactStackAccumulator]],
        terminal_revision: int,
    ) -> ReducedStackReport:
        """Rebuild the exact reducer by replaying surviving committed shards.

        Used after a batch retraction when later healthy batches remain: unlike
        subtracting only the retracted shard from the live accumulator, this
        reconstructs every revision snapshot of the corrected timeline so later
        rollbacks restore the same exact state. The replay touches only the
        pre-aggregated rational shards (O(number of batches)), never the raw
        cell stream, so accuracy is restored without a full raw recompute.
        ``entries`` must be ordered by strictly ascending original revision.
        """
        self._accumulator = ExactStackAccumulator()
        self._current_revision = 0
        self._revision_snapshots = {0: ExactStackAccumulator()}
        last_revision = 0
        for revision, shard in entries:
            revision = int(revision)
            if revision <= self._current_revision:
                raise ValueError(f"replay revisions must be strictly ascending, got {revision} after {self._current_revision}")
            self._accumulator = self.merge_accumulators((self._accumulator, shard))
            self._current_revision = revision
            last_revision = revision
            self._revision_snapshots[revision] = self._accumulator
        terminal_revision = int(terminal_revision)
        if terminal_revision < last_revision:
            raise ValueError(
                f"terminal retraction revision {terminal_revision} precedes last replayed revision {last_revision}"
            )
        if terminal_revision > self._current_revision:
            self._current_revision = terminal_revision
        self._revision_snapshots[terminal_revision] = self._accumulator
        return self.finalize_report(self._accumulator)

    def rollback_to_revision(self, target_revision: int) -> ReducedStackReport:
        """Restore exact accumulator snapshot at target_revision and purge newer ones."""
        if target_revision not in self._revision_snapshots:
            raise KeyError(f"unknown membrane revision snapshot: {target_revision}")
        self._accumulator = self._revision_snapshots[target_revision]
        self._current_revision = target_revision
        for rev in [r for r in self._revision_snapshots if r > target_revision]:
            del self._revision_snapshots[rev]
        return self.finalize_report(self._accumulator)

    def finalize_report(self, accumulator: ExactStackAccumulator | None = None) -> ReducedStackReport:
        """Project an exact rational accumulator into deterministic summary metrics."""
        acc = self._accumulator if accumulator is None else accumulator
        if acc.count == 0:
            return ReducedStackReport(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, acc.exact_key(), {})
        n = Fraction(acc.count, 1)
        mean_d = acc.desalt_sum / n
        raw_v = (acc.desalt_sq_sum / n) - (mean_d * mean_d)
        w_desalt = acc.weighted_desalt_sum / acc.weight_sum if acc.weight_sum > 0 else mean_d
        return ReducedStackReport(
            cell_count=acc.count,
            mean_desalination_rate=rational_to_float(mean_d),
            weighted_desalination_rate=rational_to_float(w_desalt),
            desalination_variance=rational_to_float(raw_v if raw_v > 0 else Fraction(0, 1)),
            mean_boron_extraction_flux=rational_to_float(acc.boron_flux_sum / n),
            mean_current_efficiency=rational_to_float(acc.current_eff_sum / n),
            total_effective_weight=rational_to_float(acc.weight_sum),
            exact_signature=acc.exact_key(),
            per_stack_counts=dict(acc.stack_counts),
        )
