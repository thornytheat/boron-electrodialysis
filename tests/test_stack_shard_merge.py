"""Unit tests for stack_shard_merge exact Fraction reduction and retraction."""

from __future__ import annotations

import random
import unittest

from boron_electrodialysis.brine_cell_ingest.contracts import BrineCellReading
from boron_electrodialysis.stack_shard_merge import StackShardMergeService


def _sample_readings() -> list[BrineCellReading]:
    return [
        BrineCellReading(
            cell_id=f"CELL-{idx:02d}",
            stack_id=f"STACK-{(idx % 3) + 1}",
            sample_ts_ms=10_000 + idx * 100,
            boron_mg_l=405.0 + idx * 2.3,
            feed_salinity_g_l=180.0 + idx * 0.7,
            diluate_salinity_g_l=45.0 + idx * 0.25,
            limiting_current_a_m2=345.0 + idx * 1.4,
            applied_current_a_m2=285.0 + idx * 2.1,
            stack_voltage_v=28.0 + idx * 0.15,
            conductivity_ms_cm=164.0 + idx * 0.5,
            membrane_resistance_ohm_cm2=4.2 + idx * 0.03,
        )
        for idx in range(9)
    ]


class TestStackShardMerge(unittest.TestCase):
    """Tests proving bit-level invariance and invertible exact rational retraction."""

    def test_single_micro_full_shuffled_sharded_bit_identical(self) -> None:
        svc = StackShardMergeService()
        rows = _sample_readings()
        full = svc.finalize_report(svc.build_shard_from_readings(rows))

        single_shards = [svc.build_shard_from_readings([r]) for r in rows]
        single = svc.finalize_report(svc.merge_accumulators(single_shards))

        micro_shards = [
            svc.build_shard_from_readings(rows[i : i + 2])
            for i in range(0, len(rows), 2)
        ]
        micro = svc.finalize_report(svc.merge_accumulators(micro_shards))

        shuffled = list(rows)
        random.Random(42).shuffle(shuffled)
        shuf_shards = [
            svc.build_shard_from_readings(shuffled[i : i + 3])
            for i in range(0, len(shuffled), 3)
        ]
        shuf_rep = svc.finalize_report(svc.merge_accumulators(shuf_shards))

        for candidate in (single, micro, shuf_rep):
            self.assertEqual(candidate.exact_signature, full.exact_signature)
            self.assertEqual(candidate.mean_desalination_rate, full.mean_desalination_rate)
            self.assertEqual(candidate.weighted_desalination_rate, full.weighted_desalination_rate)
            self.assertEqual(candidate.desalination_variance, full.desalination_variance)

    def test_padded_and_acid_wash_cells_zero_contribution(self) -> None:
        svc = StackShardMergeService()
        rows = _sample_readings()
        pad = BrineCellReading(
            cell_id="PAD-1",
            stack_id="STACK-PAD",
            sample_ts_ms=15_000,
            boron_mg_l=0.0,
            feed_salinity_g_l=180.0,
            diluate_salinity_g_l=180.0,
            limiting_current_a_m2=100.0,
            applied_current_a_m2=0.0,
            stack_voltage_v=1.0,
            conductivity_ms_cm=1.0,
            membrane_resistance_ohm_cm2=5.0,
            is_padding=True,
        )
        wash = BrineCellReading(
            cell_id="WASH-1",
            stack_id="STACK-WASH",
            sample_ts_ms=15_001,
            boron_mg_l=10.0,
            feed_salinity_g_l=50.0,
            diluate_salinity_g_l=49.0,
            limiting_current_a_m2=50.0,
            applied_current_a_m2=5.0,
            stack_voltage_v=2.0,
            conductivity_ms_cm=15.0,
            membrane_resistance_ohm_cm2=9.0,
            acid_wash=True,
        )
        rep_clean = svc.finalize_report(svc.build_shard_from_readings(rows))
        rep_noisy = svc.finalize_report(svc.build_shard_from_readings(rows + [pad, wash]))
        self.assertEqual(rep_clean.exact_signature, rep_noisy.exact_signature)

    def test_exact_rational_retraction_zero_residual_drift(self) -> None:
        svc = StackShardMergeService()
        rows = _sample_readings()
        shard_a = svc.build_shard_from_readings(rows[:5])
        shard_b = svc.build_shard_from_readings(rows[5:])
        rep_a = svc.commit_shard(shard_a, revision=1)
        svc.commit_shard(shard_b, revision=2)
        rep_after_retract = svc.apply_retraction(shard_b, new_revision=3)
        self.assertEqual(rep_after_retract.exact_signature, rep_a.exact_signature)
        self.assertEqual(rep_after_retract.desalination_variance, rep_a.desalination_variance)

    def test_attenuation_zero_excludes_quarantined_stack(self) -> None:
        svc = StackShardMergeService()
        rows = _sample_readings()
        filtered = [r for r in rows if r.stack_id != "STACK-2"]
        rep_excl = svc.finalize_report(svc.build_shard_from_readings(filtered))
        rep_att = svc.finalize_report(
            svc.build_shard_from_readings(rows, attenuations={"STACK-2": 0.0})
        )
        self.assertEqual(rep_excl.exact_signature, rep_att.exact_signature)

    def test_revision_rollback_restores_exact_signature(self) -> None:
        svc = StackShardMergeService()
        rows = _sample_readings()
        rep_1 = svc.commit_shard(svc.build_shard_from_readings(rows[:4]), revision=1)
        svc.commit_shard(svc.build_shard_from_readings(rows[4:]), revision=2)
        restored = svc.rollback_to_revision(1)
        self.assertEqual(restored.exact_signature, rep_1.exact_signature)
        self.assertEqual(svc.current_revision, 1)

    def test_stale_revision_commit_rejected(self) -> None:
        svc = StackShardMergeService()
        shard = svc.build_shard_from_readings(_sample_readings()[:2])
        svc.commit_shard(shard, revision=2)
        with self.assertRaises(ValueError):
            svc.commit_shard(shard, revision=1)

    def test_empty_accumulator_report_guarded(self) -> None:
        svc = StackShardMergeService()
        rep = svc.finalize_report()
        self.assertEqual(rep.cell_count, 0)
        self.assertEqual(rep.mean_desalination_rate, 0.0)
        self.assertEqual(rep.desalination_variance, 0.0)


if __name__ == "__main__":
    unittest.main()
