"""Regression tests for original-batch re-upload conflicts and retraction consistency.

Covers the incident described by the station operation report:

* corrected brine data re-uploaded under the original ``batch_key`` must raise
  a conflict (HTTP 409) instead of being silently served as an idempotent
  replay;
* byte/content-identical retries must replay the original receipt without
  double accounting;
* after retracting an anomalous batch the desalination report, calibrated
  weights (including the polarity-reversal decay rhythm), and quarantine
  isolation orders must rebuild together and return to the clean baseline;
* the efficient exact-shard replay must stay linear and keep the WAL ledger
  and in-memory modules at one coherent revision.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

from boron_electrodialysis.http_api import ElectrodialysisRouter
from boron_electrodialysis.membrane_wal_store import (
    BatchContentConflictError,
    MembraneWalStoreService,
    RevisionConflictError,
)
from boron_electrodialysis.pipeline import ElectrodialysisPipeline


T0 = 1_733_700_000_000
T1 = T0 + 600_000


def _cell(cell_id, stack, ts, *, boron=410.0, feed=180.0, dil=50.0, lim=350.0,
          app=295.0, volt=28.5, cond=165.0, res=4.2):
    return {
        "cell_id": cell_id,
        "stack_id": stack,
        "sample_ts_ms": ts,
        "boron_mg_l": boron,
        "feed_salinity_g_l": feed,
        "diluate_salinity_g_l": dil,
        "limiting_current_a_m2": lim,
        "applied_current_a_m2": app,
        "stack_voltage_v": volt,
        "conductivity_ms_cm": cond,
        "membrane_resistance_ohm_cm2": res,
    }


def clean_a():
    """Known-good cycle across two healthy stacks."""
    return [
        _cell("CA-1", "STACK-A1", T0 + 1_000, boron=400.0, res=4.10),
        _cell("CA-2", "STACK-A2", T0 + 2_000, boron=415.0, res=4.30),
        _cell("CA-3", "STACK-A1", T0 + 3_000, boron=405.0, res=4.20),
        _cell("CA-4", "STACK-A2", T0 + 4_000, boron=420.0, res=4.25),
    ]


def fouled_a():
    """Clean timeline batch that itself isolates a genuinely fouled stack."""
    return [
        _cell("FA-1", "STACK-N1", T0 + 1_000, res=4.10),
        _cell("FA-2", "STACK-N2", T0 + 2_000, res=4.25),
        _cell("FA-3", "STACK-N3", T0 + 3_000, res=4.30),
        _cell("FA-4", "STACK-FOUL-A", T0 + 4_000, boron=430.0, cond=52.0, res=29.0),
    ]


def bad_batch():
    """Corrupted anomalous cycle: false severe fouling + wrong brine values.

    It also carries a polarity reversal, which perturbs the learning-rate decay
    rhythm of the calibrated weights.
    """
    return [
        _cell("BB-1", "STACK-BAD", T0 + 10_000, boron=900.0, feed=260.0, dil=20.0,
              cond=52.0, res=29.0),
        _cell("BB-2", "STACK-BAD", T0 + 11_000, boron=950.0, feed=265.0, dil=18.0,
              cond=48.0, res=31.0),
        _cell("BB-3", "STACK-GOOD", T0 + 12_000, boron=410.0, res=4.20),
    ]


def corrected_batch():
    """Operator correction for the same original batch number."""
    return [
        _cell("BB-1", "STACK-BAD", T0 + 10_000, boron=412.0, feed=182.0, dil=46.0,
              cond=164.0, res=4.20),
        _cell("BB-2", "STACK-BAD", T0 + 11_000, boron=418.0, feed=183.0, dil=45.0,
              cond=166.0, res=4.25),
        _cell("BB-3", "STACK-GOOD", T0 + 12_000, boron=410.0, res=4.20),
    ]


def later_c():
    """Healthy cycle committed after the anomalous batch."""
    return [
        _cell("CC-1", "STACK-C1", T0 + 20_000, boron=408.0, res=4.15),
        _cell("CC-2", "STACK-C2", T0 + 21_000, boron=417.0, res=4.35),
    ]


class TestSameBatchKeyContentConflict(unittest.TestCase):
    """Original batch number reused with changed values must conflict."""

    def setUp(self) -> None:
        self.pipeline = ElectrodialysisPipeline(":memory:")

    def tearDown(self) -> None:
        self.pipeline.close()

    def _commit_clean_and_bad(self) -> None:
        self.pipeline.commit_stack_batch(
            "BATCH-CLEAN-A", clean_a(), T0, T1, expected_revision=0,
            polarity_reversed=False,
        )
        self.bad = self.pipeline.commit_stack_batch(
            "BATCH-ORIG-77", bad_batch(), T0, T1, expected_revision=1,
            polarity_reversed=True,
        )
        self.assertEqual(self.bad["receipt"]["revision"], 2)
        self.assertIn("STACK-BAD", self.bad["fouling"]["quarantined_stacks"])

    def test_changed_values_same_key_raise_conflict_without_state_change(self) -> None:
        self._commit_clean_and_bad()
        active_before = self.pipeline.store.get_active_revision()
        commits_before = self.pipeline.store.snapshot_ledger().total_active_commits
        original = self.pipeline.store.find_committed_batch("BATCH-ORIG-77")
        self.assertIsNotNone(original)
        original_fp = original.payload_fingerprint
        self.assertIsNotNone(original_fp)

        with self.assertRaises(BatchContentConflictError) as ctx:
            self.pipeline.commit_stack_batch(
                "BATCH-ORIG-77", corrected_batch(), T0, T1,
                expected_revision=2, polarity_reversed=True,
            )
        # The content conflict is a revision/ledger conflict family member so
        # the HTTP layer maps it to 409 through the existing handler.
        self.assertIsInstance(ctx.exception, RevisionConflictError)
        self.assertEqual(ctx.exception.batch_key, "BATCH-ORIG-77")
        self.assertNotEqual(ctx.exception.stored_fingerprint, ctx.exception.submitted_fingerprint)

        self.assertEqual(self.pipeline.store.get_active_revision(), active_before)
        self.assertEqual(self.pipeline.store.snapshot_ledger().total_active_commits, commits_before)
        again = self.pipeline.store.find_committed_batch("BATCH-ORIG-77")
        self.assertEqual(again.revision, original.revision)
        self.assertEqual(again.payload_fingerprint, original_fp)

    def test_identical_content_retry_replays_without_double_accounting(self) -> None:
        self._commit_clean_and_bad()
        active_before = self.pipeline.store.get_active_revision()
        sig_before = self.pipeline.merger.finalize_report().exact_signature
        weights_before = self.pipeline.accum.snapshot_state().weights

        # The retry carries a stale expected_revision, exactly like a safe
        # client retry after a lost response; idempotency must win.
        replay = self.pipeline.commit_stack_batch(
            "BATCH-ORIG-77", copy.deepcopy(bad_batch()), T0, T1,
            expected_revision=0, polarity_reversed=True,
        )
        self.assertTrue(replay["idempotent_replay"])
        self.assertEqual(replay["receipt"]["revision"], 2)
        self.assertEqual(replay["receipt"]["payload_fingerprint"],
                         self.pipeline.store.find_committed_batch("BATCH-ORIG-77").payload_fingerprint)
        self.assertEqual(self.pipeline.store.get_active_revision(), active_before)
        self.assertEqual(self.pipeline.store.snapshot_ledger().total_active_commits, 2)
        self.assertEqual(self.pipeline.merger.finalize_report().exact_signature, sig_before)
        self.assertEqual(self.pipeline.accum.snapshot_state().weights, weights_before)

    def test_router_changed_reupload_409_and_identical_200(self) -> None:
        router = ElectrodialysisRouter(self.pipeline)
        bad_body = json.dumps({
            "batch_key": "HTTP-KEY", "window_start_ms": T0, "window_cutoff_ms": T1,
            "polarity_reversed": True, "records": bad_batch(),
        }).encode("utf-8")
        code, first = router.dispatch("POST", "/api/v1/stacks/commit", bad_body)
        self.assertEqual(code, 201)
        self.assertFalse(first["idempotent_replay"])

        fixed_body = json.dumps({
            "batch_key": "HTTP-KEY", "window_start_ms": T0, "window_cutoff_ms": T1,
            "polarity_reversed": True, "records": corrected_batch(),
        }).encode("utf-8")
        code_conflict, conflict = router.dispatch("POST", "/api/v1/stacks/commit", fixed_body)
        self.assertEqual(code_conflict, 409)
        self.assertIn("error", conflict)

        code_replay, replay = router.dispatch("POST", "/api/v1/stacks/commit", bad_body)
        self.assertEqual(code_replay, 200)
        self.assertTrue(replay["idempotent_replay"])
        self.assertEqual(self.pipeline.store.get_active_revision(), 1)


class TestRetractionRebuildConsistency(unittest.TestCase):
    """After retraction all three downstream views must return to clean baseline."""

    def test_retract_latest_bad_batch_restores_report_weights_and_holds(self) -> None:
        reference = ElectrodialysisPipeline(":memory:")
        try:
            ref_a = reference.commit_stack_batch(
                "BATCH-CLEAN-A", clean_a(), T0, T1, expected_revision=0,
                polarity_reversed=False,
            )
            base_sig = ref_a["report"]["exact_signature"]
            base_weights = list(ref_a["voltage_step"]["updated_weights"])
            base_reversal = ref_a["voltage_step"]["effective_lr"]
            self.assertEqual(reference.quarantine.get_active_holds(), {})
        finally:
            reference.close()

        pipeline = ElectrodialysisPipeline(":memory:")
        try:
            pipeline.commit_stack_batch(
                "BATCH-CLEAN-A", clean_a(), T0, T1, expected_revision=0,
                polarity_reversed=False,
            )
            pipeline.commit_stack_batch(
                "BATCH-ORIG-77", bad_batch(), T0, T1, expected_revision=1,
                polarity_reversed=True,
            )
            self.assertIn("STACK-BAD", pipeline.quarantine.get_active_holds())
            contaminated = pipeline.accum.snapshot_state()
            self.assertEqual(contaminated.reversal_count, 1)
            self.assertNotEqual(list(contaminated.weights), base_weights)

            result = pipeline.retract_stack_batch("BATCH-ORIG-77", reason="corrupted_reupload")

            # 1) Desalination statistics return to the exact clean baseline.
            self.assertEqual(result["report"]["exact_signature"], base_sig)
            self.assertEqual(result["report"]["cell_count"], ref_a["report"]["cell_count"])

            # 2) Calibrated weights are rebuilt along the corrected polarity rhythm.
            self.assertEqual(result["weights"]["weights"], base_weights)
            self.assertEqual(result["weights"]["reversal_count"], 0)
            self.assertAlmostEqual(result["weights"]["effective_lr"], base_reversal, places=15)
            self.assertEqual(pipeline.accum.snapshot_state().weights, tuple(base_weights))

            # 3) Quarantine isolation orders lose the bad-batch hold everywhere.
            self.assertEqual(result["active_holds"], [])
            self.assertEqual(pipeline.quarantine.get_active_holds(), {})
            ledger = pipeline.get_revisions_state()["ledger"]
            self.assertEqual(ledger["active_holds"], [])

            # 4) Receipt, ledger marker revision, and live services agree.
            marker_rev = result["retraction"]["retraction_revision"]
            self.assertEqual(pipeline.store.get_active_revision(), marker_rev)
            self.assertEqual(result["weights"]["membrane_revision"], marker_rev)
            marker_rows = [r for r in ledger["revisions"] if r["revision"] == marker_rev]
            self.assertEqual(len(marker_rows), 1)
            self.assertEqual(marker_rows[0]["weights"], base_weights)
            self.assertEqual(marker_rows[0]["reversal_count"], 0)
            self.assertEqual(result["rebuild"]["strategy"], "exact_shard_replay")
            self.assertEqual(result["rebuild"]["replayed_batches"], 1)
        finally:
            pipeline.close()

    def test_retract_middle_batch_replays_later_healthy_rhythm(self) -> None:
        reference = ElectrodialysisPipeline(":memory:")
        try:
            reference.commit_stack_batch("A", clean_a(), T0, T1, expected_revision=0,
                                         polarity_reversed=False)
            ref_c = reference.commit_stack_batch("C", later_c(), T0, T1, expected_revision=1,
                                                 polarity_reversed=False)
            ref_sig = reference.merger.finalize_report().exact_signature
            ref_weights = list(ref_c["voltage_step"]["updated_weights"])
        finally:
            reference.close()

        pipeline = ElectrodialysisPipeline(":memory:")
        try:
            r_a = pipeline.commit_stack_batch("A", clean_a(), T0, T1, expected_revision=0,
                                              polarity_reversed=False)
            pipeline.commit_stack_batch("B", bad_batch(), T0, T1, expected_revision=1,
                                        polarity_reversed=True)
            pipeline.commit_stack_batch("C", later_c(), T0, T1, expected_revision=2,
                                        polarity_reversed=False)
            self.assertEqual(pipeline.accum.snapshot_state().reversal_count, 1)

            result = pipeline.retract_stack_batch("B")
            self.assertEqual(tuple(result["report"]["exact_signature"]), tuple(ref_sig))
            self.assertEqual(result["weights"]["weights"], ref_weights)
            # The bad reversal is removed from the rhythm; both surviving cycles
            # were non-reversing.
            self.assertEqual(result["weights"]["reversal_count"], 0)
            self.assertEqual(result["active_holds"], [])
            self.assertEqual(pipeline.quarantine.get_active_holds(), {})
            self.assertEqual(
                [h["stack_id"] for h in pipeline.get_revisions_state()["ledger"]["active_holds"]],
                [],
            )

            # Rollback to the clean A checkpoint still restores exactly A.
            rb = pipeline.rollback_revision(1)
            self.assertEqual(rb["weights"]["weights"],
                             list(r_a["voltage_step"]["updated_weights"]))
            self.assertEqual(rb["report"]["exact_signature"], r_a["report"]["exact_signature"])
            self.assertEqual(rb["active_holds"], [])
        finally:
            pipeline.close()

    def test_surviving_quarantine_hold_is_rebuilt_while_bad_hold_cleared(self) -> None:
        pipeline = ElectrodialysisPipeline(":memory:")
        try:
            pipeline.commit_stack_batch(
                "CLEAN-FOULED-A", fouled_a(), T0, T1, expected_revision=0,
                polarity_reversed=False,
            )
            bad = pipeline.commit_stack_batch(
                "BAD-B", bad_batch(), T0, T1, expected_revision=1,
                polarity_reversed=False,
            )
            self.assertEqual(bad["fouling"]["quarantined_stacks"], ["STACK-BAD"])
            self.assertIn("STACK-FOUL-A", pipeline.quarantine.get_active_holds())

            result = pipeline.retract_stack_batch("BAD-B")
            self.assertEqual(result["active_holds"], ["STACK-FOUL-A"])
            self.assertIn("STACK-FOUL-A", pipeline.quarantine.get_active_holds())
            self.assertNotIn("STACK-BAD", pipeline.quarantine.get_active_holds())
            ledger_holds = pipeline.get_revisions_state()["ledger"]["active_holds"]
            self.assertEqual([h["stack_id"] for h in ledger_holds], ["STACK-FOUL-A"])
            self.assertTrue(all(h["revision"] == 1 for h in ledger_holds))
        finally:
            pipeline.close()

    def test_rollback_to_clean_baseline_after_retract_matches_step_weights(self) -> None:
        pipeline = ElectrodialysisPipeline(":memory:")
        try:
            r1 = pipeline.commit_stack_batch(
                "A", clean_a(), T0, T1, expected_revision=0, polarity_reversed=False,
            )
            pipeline.commit_stack_batch(
                "B", bad_batch(), T0, T1, expected_revision=1, polarity_reversed=True,
            )
            pipeline.retract_stack_batch("B")
            rb = pipeline.rollback_revision(1)
            self.assertEqual(rb["rollback"]["target_revision"], 1)
            self.assertEqual(rb["weights"]["weights"],
                             list(r1["voltage_step"]["updated_weights"]))
            self.assertEqual(rb["report"]["exact_signature"], r1["report"]["exact_signature"])
            self.assertEqual(rb["active_holds"], [])
            self.assertEqual(pipeline.store.get_active_revision(), 1)
        finally:
            pipeline.close()

    def test_full_loop_retract_then_corrected_same_key_commits_clean_state(self) -> None:
        reference = ElectrodialysisPipeline(":memory:")
        try:
            reference.commit_stack_batch("A", clean_a(), T0, T1, expected_revision=0,
                                         polarity_reversed=False)
            ref_fixed = reference.commit_stack_batch(
                "K", corrected_batch(), T0, T1, expected_revision=1,
                polarity_reversed=False, micro_chunk_size=2,
            )
            ref_sig = reference.merger.finalize_report().exact_signature
            ref_weights = list(ref_fixed["voltage_step"]["updated_weights"])
        finally:
            reference.close()

        pipeline = ElectrodialysisPipeline(":memory:")
        try:
            pipeline.commit_stack_batch("A", clean_a(), T0, T1, expected_revision=0,
                                        polarity_reversed=False)
            pipeline.commit_stack_batch("K", bad_batch(), T0, T1, expected_revision=1,
                                        polarity_reversed=True)
            with self.assertRaises(BatchContentConflictError):
                pipeline.commit_stack_batch("K", corrected_batch(), T0, T1,
                                             expected_revision=2, polarity_reversed=True)

            pipeline.retract_stack_batch("K")
            # After retraction the original key is free for the corrected cycle.
            fixed = pipeline.commit_stack_batch(
                "K", corrected_batch(), T0, T1, expected_revision=3,
                polarity_reversed=False, micro_chunk_size=2,
            )
            self.assertFalse(fixed["idempotent_replay"])
            self.assertEqual(fixed["receipt"]["revision"], 4)
            retry = pipeline.commit_stack_batch(
                "K", copy.deepcopy(corrected_batch()), T0, T1, expected_revision=4,
                polarity_reversed=False, micro_chunk_size=2,
            )
            self.assertTrue(retry["idempotent_replay"])
            self.assertEqual(retry["receipt"]["revision"], 4)

            self.assertEqual(tuple(pipeline.merger.finalize_report().exact_signature),
                             tuple(ref_sig))
            self.assertEqual(list(pipeline.accum.snapshot_state().weights), ref_weights)
            self.assertEqual(pipeline.quarantine.get_active_holds(), {})
        finally:
            pipeline.close()


class TestFingerprintPersistence(unittest.TestCase):
    """Content fingerprints survive WAL reopen and are enforced at the ledger."""

    def test_file_db_persists_fingerprint_and_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "ledger.sqlite3")
            pipeline = ElectrodialysisPipeline(db_file)
            try:
                committed = pipeline.commit_stack_batch(
                    "file-key", clean_a(), T0, T1, expected_revision=0,
                    polarity_reversed=False,
                )
                fp = pipeline.store.find_committed_batch("file-key").payload_fingerprint
                self.assertIsNotNone(fp)
                expected_sig = committed["report"]["exact_signature"]
                expected_weights = list(committed["voltage_step"]["updated_weights"])
            finally:
                pipeline.close()

            store = MembraneWalStoreService(db_file)
            try:
                reopened = store.find_committed_batch("file-key")
                self.assertIsNotNone(reopened)
                self.assertEqual(reopened.payload_fingerprint, fp)

                entries = store.list_commit_replay_entries()
                self.assertEqual(len(entries), 1)
                self.assertEqual(entries[0].polarity_reversed, False)
            finally:
                store.close()

            # A fresh pipeline over the same ledger hydrates report/weights from
            # the committed timeline and still rejects changed content for the
            # original key via the persisted fingerprint.
            pipeline2 = ElectrodialysisPipeline(db_file)
            try:
                self.assertEqual(pipeline2.get_revisions_state()["report"]["exact_signature"],
                                 expected_sig)
                self.assertEqual(pipeline2.accum.snapshot_state().weights,
                                 tuple(expected_weights))
                with self.assertRaises(BatchContentConflictError):
                    pipeline2.commit_stack_batch(
                        "file-key", later_c(), T0, T1, expected_revision=1,
                        polarity_reversed=False,
                    )
            finally:
                pipeline2.close()


if __name__ == "__main__":
    unittest.main()
