"""Unit tests for membrane_wal_store SQLite WAL concurrency, idempotency, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from boron_electrodialysis.brine_cell_ingest.contracts import BrineCellReading
from boron_electrodialysis.fouling_quarantine.contracts import QuarantineDecision
from boron_electrodialysis.membrane_wal_store import (
    MembraneWalStoreService,
    RevisionConflictError,
    StoreError,
    deserialize_accumulator,
    serialize_accumulator,
)
from boron_electrodialysis.stack_shard_merge import StackShardMergeService
from boron_electrodialysis.voltage_accum.contracts import VoltageWeightState


def _make_shard(offset: int = 0):
    merger = StackShardMergeService()
    rows = [
        BrineCellReading(
            cell_id=f"CELL-W{offset}-{i}",
            stack_id=f"STACK-{i + 1}",
            sample_ts_ms=30_000 + offset * 100 + i,
            boron_mg_l=410.0 + i,
            feed_salinity_g_l=182.0 + i,
            diluate_salinity_g_l=45.0,
            limiting_current_a_m2=350.0,
            applied_current_a_m2=292.0,
            stack_voltage_v=28.4,
            conductivity_ms_cm=165.0,
            membrane_resistance_ohm_cm2=4.2,
        )
        for i in range(3)
    ]
    shard = merger.build_shard_from_readings(rows)
    report = merger.finalize_report(shard)
    return shard, report


class TestMembraneWalStore(unittest.TestCase):
    """Tests for WAL persistence, optimistic locking, idempotency, and rollback."""

    def test_begin_immediate_commit_and_wal_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "ledger.sqlite3")
            store = MembraneWalStoreService(db_file)
            try:
                shard, report = _make_shard(1)
                wstate = VoltageWeightState(1, (0.48, 0.31, 0.21), 0, 0.08)
                receipt = store.commit_batch(
                    batch_key="key-wal-01",
                    expected_revision=0,
                    allocated_revision=1,
                    shard=shard,
                    report=report,
                    weight_state=wstate,
                    decisions=(),
                )
                self.assertFalse(receipt.idempotent_replay)
                self.assertEqual(receipt.revision, 1)
                self.assertEqual(store.get_active_revision(), 1)
            finally:
                store.close()

            reopened = MembraneWalStoreService(db_file)
            try:
                self.assertEqual(reopened.get_active_revision(), 1)
                found = reopened.find_committed_batch("key-wal-01")
                self.assertIsNotNone(found)
                self.assertEqual(found.revision, 1)
            finally:
                reopened.close()

    def test_optimistic_concurrency_rejects_stale_expected_revision(self) -> None:
        store = MembraneWalStoreService(":memory:")
        try:
            shard1, rep1 = _make_shard(1)
            shard2, rep2 = _make_shard(2)
            w1 = VoltageWeightState(1, (0.49, 0.31, 0.20), 0, 0.08)
            store.commit_batch("key-occ-1", 0, 1, shard1, rep1, w1, ())

            with self.assertRaises(RevisionConflictError):
                store.commit_batch("key-occ-2", 0, 2, shard2, rep2, w1, ())
            self.assertEqual(store.get_active_revision(), 1)
        finally:
            store.close()

    def test_idempotent_batch_key_replay_no_double_count(self) -> None:
        store = MembraneWalStoreService(":memory:")
        try:
            shard, rep = _make_shard(1)
            w1 = VoltageWeightState(1, (0.49, 0.31, 0.20), 0, 0.08)
            first = store.commit_batch("key-idem-1", 0, 1, shard, rep, w1, ())
            replay = store.commit_batch("key-idem-1", 0, 1, shard, rep, w1, ())
            self.assertFalse(first.idempotent_replay)
            self.assertTrue(replay.idempotent_replay)
            self.assertEqual(replay.revision, first.revision)
            self.assertEqual(store.snapshot_ledger().total_active_commits, 1)
        finally:
            store.close()

    def test_late_shard_retraction_returns_exact_accumulator(self) -> None:
        store = MembraneWalStoreService(":memory:")
        try:
            shard, rep = _make_shard(1)
            w1 = VoltageWeightState(1, (0.49, 0.31, 0.20), 0, 0.08)
            store.commit_batch("key-retract-1", 0, 1, shard, rep, w1, ())

            loaded = store.load_committed_shard("key-retract-1")
            self.assertEqual(loaded.exact_key(), shard.exact_key())
            receipt = store.retract_commit("key-retract-1", reason="late_sensor_fault")
            self.assertEqual(receipt.retracted_shard.exact_key(), shard.exact_key())
            self.assertEqual(receipt.retraction_revision, 2)
            self.assertEqual(store.snapshot_ledger().total_active_commits, 0)
        finally:
            store.close()

    def test_revision_rollback_isolates_commits_and_fouling_holds(self) -> None:
        store = MembraneWalStoreService(":memory:")
        try:
            shard1, rep1 = _make_shard(1)
            shard2, rep2 = _make_shard(2)
            w1 = VoltageWeightState(1, (0.49, 0.31, 0.20), 0, 0.08)
            w2 = VoltageWeightState(2, (0.45, 0.33, 0.22), 1, 0.068)
            hold = QuarantineDecision(
                stack_id="STACK-BAD",
                membrane_revision=2,
                status="quarantined",
                attenuation=0.0,
                mean_resistance_ohm_cm2=29.0,
                mean_conductivity_ms_cm=55.0,
                robust_zscore=8.5,
                conductivity_weight=0.01,
                reason="severe_membrane_fouling_outlier",
            )
            store.commit_batch("key-rb-1", 0, 1, shard1, rep1, w1, ())
            store.commit_batch("key-rb-2", 1, 2, shard2, rep2, w2, (hold,))
            self.assertEqual(len(store.snapshot_ledger().active_holds), 1)

            rb = store.rollback_to_revision(1)
            self.assertEqual(rb.target_revision, 1)
            self.assertEqual(rb.isolated_commits, 1)
            self.assertEqual(rb.isolated_holds, 1)
            self.assertEqual(rb.restored_weights, w1.weights)
            snap = store.snapshot_ledger()
            self.assertEqual(snap.active_revision, 1)
            self.assertEqual(len(snap.active_holds), 0)
        finally:
            store.close()

    def test_double_retraction_rejected(self) -> None:
        store = MembraneWalStoreService(":memory:")
        try:
            shard, rep = _make_shard(1)
            w1 = VoltageWeightState(1, (0.49, 0.31, 0.20), 0, 0.08)
            store.commit_batch("key-dup-ret", 0, 1, shard, rep, w1, ())
            store.retract_commit("key-dup-ret")
            with self.assertRaises(StoreError):
                store.retract_commit("key-dup-ret")
        finally:
            store.close()

    def test_accumulator_json_roundtrip_lossless(self) -> None:
        shard, _ = _make_shard(3)
        encoded = serialize_accumulator(shard)
        decoded = deserialize_accumulator(encoded)
        self.assertEqual(decoded.exact_key(), shard.exact_key())
        self.assertEqual(decoded.stack_counts, shard.stack_counts)


if __name__ == "__main__":
    unittest.main()
