"""Microbatch gradient accumulator with L2 clipping, polarity decay, and rollback."""

from __future__ import annotations

from fractions import Fraction
import math
from typing import Iterable, Sequence

from boron_electrodialysis.fouling_quarantine.contracts import StaleRevisionError
from boron_electrodialysis.stack_shard_merge.contracts import (
    ExactStackAccumulator,
    ReducedStackReport,
)

from .contracts import (
    AccumulatedStepResult,
    VoltageAccumConfig,
    VoltageWeightState,
)


def compute_l2_norm(vector: Sequence[float]) -> float:
    """Compute overflow-safe Euclidean norm of a finite numeric vector."""
    if not vector:
        return 0.0
    max_abs = max(abs(x) for x in vector)
    if max_abs == 0.0:
        return 0.0
    scaled_sq = math.fsum((x / max_abs) ** 2 for x in vector)
    return max_abs * math.sqrt(scaled_sq)


def clip_l2_gradient(
    gradient: tuple[float, float, float],
    max_norm: float,
) -> tuple[tuple[float, float, float], float, float, bool]:
    """Clip a 3D gradient vector to max_norm along its Euclidean direction."""
    if max_norm <= 0.0:
        raise ValueError("max_norm must be positive")
    raw_norm = compute_l2_norm(gradient)
    if raw_norm <= max_norm or raw_norm == 0.0:
        return gradient, raw_norm, raw_norm, False
    scale = max_norm / raw_norm
    clipped = (
        gradient[0] * scale,
        gradient[1] * scale,
        gradient[2] * scale,
    )
    return clipped, raw_norm, compute_l2_norm(clipped), True


class VoltageAccumService:
    """Accumulates microbatch desalination gradients with strict revision fencing."""

    def __init__(
        self,
        config: VoltageAccumConfig | None = None,
        initial_weights: tuple[float, float, float] = (0.50, 0.30, 0.20),
    ) -> None:
        self._config = config or VoltageAccumConfig()
        self._initial_weights = tuple(initial_weights)
        self._weights = self._initial_weights
        self._active_revision = 0
        self._reversal_count = 0
        self._staged_cells = 0
        self._staged_grad: list[Fraction] = [
            Fraction(0, 1),
            Fraction(0, 1),
            Fraction(0, 1),
        ]
        self._snapshots: dict[int, VoltageWeightState] = {
            0: self.snapshot_state()
        }

    @property
    def config(self) -> VoltageAccumConfig:
        """Return immutable accumulator configuration."""
        return self._config

    @property
    def active_revision(self) -> int:
        """Return current committed membrane revision."""
        return self._active_revision

    @property
    def weights(self) -> tuple[float, float, float]:
        """Return current calibrated desalination weights."""
        return self._weights

    def _effective_lr(self, reversal_count: int) -> float:
        return self._config.base_learning_rate * (
            self._config.polarity_decay_factor ** reversal_count
        )

    def snapshot_state(self) -> VoltageWeightState:
        """Capture immutable state snapshot of current accumulator."""
        return VoltageWeightState(
            membrane_revision=self._active_revision,
            weights=self._weights,
            reversal_count=self._reversal_count,
            effective_lr=self._effective_lr(self._reversal_count),
            staged_cell_count=self._staged_cells,
        )

    def _guard_revision(self, membrane_revision: int) -> None:
        if membrane_revision < self._active_revision:
            raise StaleRevisionError(
                f"stale accumulator revision {membrane_revision} < active {self._active_revision}"
            )

    def _quantize(self, value: float) -> Fraction:
        return Fraction(
            round(value * self._config.quantize_scale),
            self._config.quantize_scale,
        )

    def _shard_exact_grad_sum(
        self,
        shard: ExactStackAccumulator,
    ) -> tuple[Fraction, Fraction, Fraction]:
        """Compute exact additive per-cell gradient sum for a reduced shard.

        Because each term is strictly linear in the shard's exact sums and count,
        summing gradients across microbatches of any size equals computing the
        gradient directly over the merged full batch.
        """
        if shard.count == 0:
            return Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)

        target_q = self._quantize(self._config.target_desalination_rate)
        count_q = Fraction(shard.count, 1)
        # Residual desalination error summed over cells in shard
        desalt_err_sum = shard.desalt_sum - (target_q * count_q)
        # Boron transport sensitivity relative to nominal 300 mg/L*desalt baseline
        boron_scale = Fraction(1, 300)
        g0 = (shard.boron_flux_sum * boron_scale) - (target_q * count_q)
        # Weighted vs unweighted desalination imbalance
        g1 = desalt_err_sum + (shard.weighted_desalt_sum - shard.desalt_sum)
        # Current efficiency deviation relative to 0.70 nominal efficiency
        eff_target = Fraction(7, 10)
        g2 = shard.current_eff_sum - (eff_target * count_q)
        return g0, g1, g2

    def stage_microbatch_shard(
        self,
        shard: ExactStackAccumulator,
        membrane_revision: int,
    ) -> int:
        """Stage one microbatch shard into the exact rational gradient buffer."""
        self._guard_revision(membrane_revision)
        if shard.count == 0:
            return self._staged_cells
        g0, g1, g2 = self._shard_exact_grad_sum(shard)
        self._staged_grad[0] += g0
        self._staged_grad[1] += g1
        self._staged_grad[2] += g2
        self._staged_cells += shard.count
        return self._staged_cells

    def clear_staged(self) -> None:
        """Discard uncommitted microbatch gradients without altering weights."""
        self._staged_cells = 0
        self._staged_grad = [Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)]

    def commit_step(
        self,
        membrane_revision: int,
        polarity_reversed: bool = False,
    ) -> AccumulatedStepResult:
        """Apply L2 clipping and polarity-reversal decay to staged gradients."""
        if membrane_revision <= self._active_revision:
            raise StaleRevisionError(
                f"commit revision {membrane_revision} must exceed active {self._active_revision}"
            )

        next_reversals = self._reversal_count + (1 if polarity_reversed else 0)
        eff_lr = self._effective_lr(next_reversals)

        if self._staged_cells == 0:
            self._reversal_count = next_reversals
            self._active_revision = membrane_revision
            self._snapshots[membrane_revision] = self.snapshot_state()
            return AccumulatedStepResult(
                membrane_revision=membrane_revision,
                total_cells=0,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                polarity_reversed=polarity_reversed,
                effective_lr=eff_lr,
                gradient=(0.0, 0.0, 0.0),
                updated_weights=self._weights,
            )

        denom = Fraction(self._staged_cells, 1)
        mean_grad = (
            float(self._staged_grad[0] / denom),
            float(self._staged_grad[1] / denom),
            float(self._staged_grad[2] / denom),
        )
        clipped_grad, raw_norm, clipped_norm, was_clipped = clip_l2_gradient(
            mean_grad,
            max_norm=self._config.max_grad_norm,
        )

        decay_mult = 1.0 - (self._config.weight_decay * eff_lr)
        updated = (
            (self._weights[0] * decay_mult) - (eff_lr * clipped_grad[0]),
            (self._weights[1] * decay_mult) - (eff_lr * clipped_grad[1]),
            (self._weights[2] * decay_mult) - (eff_lr * clipped_grad[2]),
        )

        total_cells = self._staged_cells
        self._weights = updated
        self._reversal_count = next_reversals
        self._active_revision = membrane_revision
        self.clear_staged()
        self._snapshots[membrane_revision] = self.snapshot_state()

        return AccumulatedStepResult(
            membrane_revision=membrane_revision,
            total_cells=total_cells,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            polarity_reversed=polarity_reversed,
            effective_lr=eff_lr,
            gradient=clipped_grad,
            updated_weights=updated,
        )

    def step_from_shards(
        self,
        shards: Iterable[ExactStackAccumulator],
        membrane_revision: int,
        polarity_reversed: bool = False,
    ) -> AccumulatedStepResult:
        """Stage a sequence of microbatch shards and commit one calibrated step."""
        self._guard_revision(membrane_revision)
        for shard in shards:
            self.stage_microbatch_shard(shard, membrane_revision=membrane_revision)
        return self.commit_step(
            membrane_revision=membrane_revision,
            polarity_reversed=polarity_reversed,
        )

    def rebuild_from_entries(
        self,
        entries: Iterable[tuple[int, ExactStackAccumulator, bool]],
        terminal_revision: int,
    ) -> VoltageWeightState:
        """Replay surviving committed batches to reconstruct post-retraction weights.

        A retraction removes a batch that may have flipped electrode polarity and
        therefore changed the learning-rate decay rhythm of every later step.
        Keeping the stale incremental weights would carry the bad batch's
        gradient *and* its reversal rhythm; a full raw recompute would re-run
        ingestion/alignment over the entire stream. Replaying the persisted exact
        per-batch shards through the same microbatch-equal gradient step with the
        persisted ``polarity_reversed`` flags reproduces the corrected timeline
        exactly in O(number of batches) aggregate work, and re-registers every
        revision snapshot so rollback stays coherent. The terminal retraction
        revision is stamped as a gradient-free marker (a retraction itself is
        not a polarity reversal).
        """
        self._weights = self._initial_weights
        self._reversal_count = 0
        self._active_revision = 0
        self.clear_staged()
        self._snapshots = {0: self.snapshot_state()}

        last_revision = 0
        for revision, shard, polarity_reversed in entries:
            revision = int(revision)
            if revision <= self._active_revision:
                raise StaleRevisionError(
                    f"replay revisions must be strictly ascending, got {revision} after {self._active_revision}"
                )
            self.step_from_shards(
                (shard,),
                membrane_revision=revision,
                polarity_reversed=bool(polarity_reversed),
            )
            last_revision = revision

        terminal_revision = int(terminal_revision)
        if terminal_revision < last_revision:
            raise StaleRevisionError(
                f"terminal retraction revision {terminal_revision} precedes last replayed revision {last_revision}"
            )
        if terminal_revision > self._active_revision:
            # Gradient-free marker step at the retraction revision; preserves
            # the rebuilt weights and reversal count while fencing the version.
            self.commit_step(membrane_revision=terminal_revision, polarity_reversed=False)
        else:
            self._snapshots[terminal_revision] = self.snapshot_state()
        return self.snapshot_state()

    def predict_desalination_score(self, report: ReducedStackReport) -> float:
        """Predict calibrated desalination efficiency score from a reduced report."""
        w0, w1, w2 = self._weights
        return (
            (w0 * (report.mean_boron_extraction_flux / 300.0))
            + (w1 * report.weighted_desalination_rate)
            + (w2 * report.mean_current_efficiency)
        )

    def rollback_to_revision(self, target_revision: int) -> VoltageWeightState:
        """Restore weights at target_revision and purge staged/newer state."""
        if target_revision not in self._snapshots:
            raise KeyError(f"unknown voltage accumulator revision: {target_revision}")
        snap = self._snapshots[target_revision]
        self._weights = snap.weights
        self._reversal_count = snap.reversal_count
        self._active_revision = target_revision
        self.clear_staged()
        for rev in list(self._snapshots.keys()):
            if rev > target_revision:
                del self._snapshots[rev]
        return self.snapshot_state()
