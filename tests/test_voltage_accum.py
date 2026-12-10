"""Unit tests for voltage_accum microbatch gradient staging, clipping, and rollback."""

from __future__ import annotations

import unittest

from boron_electrodialysis.brine_cell_ingest.contracts import BrineCellReading
from boron_electrodialysis.fouling_quarantine.contracts import StaleRevisionError
from boron_electrodialysis.stack_shard_merge import StackShardMergeService
from boron_electrodialysis.voltage_accum import (
    VoltageAccumConfig,
    VoltageAccumService,
    clip_l2_gradient,
    compute_l2_norm,
)


def _readings(count: int = 6) -> list[BrineCellReading]:
    return [
        BrineCellReading(
            cell_id=f"CELL-V{idx:02d}",
            stack_id=f"STACK-{(idx % 2) + 1}",
            sample_ts_ms=20_000 + idx * 50,
            boron_mg_l=412.0 + idx * 3.0,
            feed_salinity_g_l=183.0 + idx,
            diluate_salinity_g_l=44.0 + idx * 0.4,
            limiting_current_a_m2=350.0,
            applied_current_a_m2=295.0 + idx,
            stack_voltage_v=28.5,
            conductivity_ms_cm=165.0,
            membrane_resistance_ohm_cm2=4.25,
        )
        for idx in range(count)
    ]


class TestVoltageAccum(unittest.TestCase):
    """Tests for microbatch invariance, L2 clipping, polarity decay, and fencing."""

    def test_microbatch_staging_exact_parity_with_full_batch(self) -> None:
        merger = StackShardMergeService()
        rows = _readings(6)
        full_shard = merger.build_shard_from_readings(rows)
        micro_shards = [
            merger.build_shard_from_readings(rows[i : i + 2])
            for i in range(0, len(rows), 2)
        ]

        svc_full = VoltageAccumService()
        svc_micro = VoltageAccumService()
        r_full = svc_full.step_from_shards([full_shard], membrane_revision=1)
        r_micro = svc_micro.step_from_shards(micro_shards, membrane_revision=1)

        self.assertEqual(r_full.gradient, r_micro.gradient)
        self.assertEqual(r_full.updated_weights, r_micro.updated_weights)
        self.assertEqual(r_full.total_cells, r_micro.total_cells)

    def test_l2_gradient_clipping_caps_norm_preserving_direction(self) -> None:
        clipped, raw_norm, clipped_norm, was_clipped = clip_l2_gradient(
            (3.0, 4.0, 0.0), max_norm=0.5
        )
        self.assertTrue(was_clipped)
        self.assertAlmostEqual(raw_norm, 5.0, places=12)
        self.assertAlmostEqual(clipped_norm, 0.5, places=12)
        self.assertAlmostEqual(clipped[0], 0.3, places=12)
        self.assertAlmostEqual(clipped[1], 0.4, places=12)
        self.assertAlmostEqual(compute_l2_norm(clipped), 0.5, places=12)

    def test_polarity_reversal_decays_effective_learning_rate(self) -> None:
        merger = StackShardMergeService()
        shard = merger.build_shard_from_readings(_readings(4))
        cfg = VoltageAccumConfig(base_learning_rate=0.10, polarity_decay_factor=0.80)
        svc = VoltageAccumService(config=cfg)

        step1 = svc.step_from_shards([shard], membrane_revision=1, polarity_reversed=False)
        step2 = svc.step_from_shards([shard], membrane_revision=2, polarity_reversed=True)
        step3 = svc.step_from_shards([shard], membrane_revision=3, polarity_reversed=True)

        self.assertAlmostEqual(step1.effective_lr, 0.10, places=12)
        self.assertAlmostEqual(step2.effective_lr, 0.08, places=12)
        self.assertAlmostEqual(step3.effective_lr, 0.064, places=12)

    def test_stale_revision_staging_and_commit_rejected(self) -> None:
        merger = StackShardMergeService()
        shard = merger.build_shard_from_readings(_readings(3))
        svc = VoltageAccumService()
        svc.step_from_shards([shard], membrane_revision=2)

        with self.assertRaises(StaleRevisionError):
            svc.stage_microbatch_shard(shard, membrane_revision=1)
        with self.assertRaises(StaleRevisionError):
            svc.commit_step(membrane_revision=2)

    def test_rollback_isolates_weights_and_clears_staged_gradients(self) -> None:
        merger = StackShardMergeService()
        rows = _readings(6)
        shard_1 = merger.build_shard_from_readings(rows[:3])
        shard_2 = merger.build_shard_from_readings(rows[3:])
        svc = VoltageAccumService()

        step1 = svc.step_from_shards([shard_1], membrane_revision=1)
        svc.step_from_shards([shard_2], membrane_revision=2, polarity_reversed=True)
        # Stage uncommitted microbatch that must be wiped on rollback.
        svc.stage_microbatch_shard(shard_2, membrane_revision=3)
        self.assertEqual(svc.snapshot_state().staged_cell_count, 3)

        restored = svc.rollback_to_revision(1)
        self.assertEqual(restored.weights, step1.updated_weights)
        self.assertEqual(restored.reversal_count, 0)
        self.assertEqual(restored.staged_cell_count, 0)
        self.assertEqual(svc.active_revision, 1)

    def test_empty_step_advances_revision_safely(self) -> None:
        svc = VoltageAccumService()
        before = svc.weights
        step = svc.commit_step(membrane_revision=1, polarity_reversed=False)
        self.assertEqual(step.total_cells, 0)
        self.assertEqual(step.updated_weights, before)
        self.assertEqual(svc.active_revision, 1)


if __name__ == "__main__":
    unittest.main()
