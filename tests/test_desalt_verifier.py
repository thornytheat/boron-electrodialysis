"""Unit tests for desalt_verifier multi-schedule parity and linear memory probe."""

from __future__ import annotations

import unittest

from boron_electrodialysis.brine_cell_ingest.contracts import IngestWindowPolicy
from boron_electrodialysis.desalt_verifier import (
    DesaltVerifierService,
    generate_synthetic_readings,
)


class TestDesaltVerifier(unittest.TestCase):
    """Tests for schedule parity suite, fault replay, and tracemalloc O(N) probe."""

    def setUp(self) -> None:
        self.svc = DesaltVerifierService(seed=9804)
        self.base_ts = 1_733_700_000_000
        self.policy = IngestWindowPolicy(
            window_start_ms=self.base_ts,
            window_cutoff_ms=self.base_ts + 50_000,
        )

    def test_parity_suite_all_eight_schedules_bit_identical(self) -> None:
        rows = generate_synthetic_readings(15, base_ts_ms=self.base_ts, seed=9804)
        report = self.svc.run_parity_suite(rows, self.policy)
        self.assertTrue(report.all_match)
        self.assertEqual(report.mismatches, ())
        self.assertEqual(len(report.outcomes), 8)

    def test_parity_suite_with_polarity_reversal(self) -> None:
        rows = generate_synthetic_readings(11, base_ts_ms=self.base_ts, seed=9805)
        report = self.svc.run_parity_suite(rows, self.policy, polarity_reversed=True)
        self.assertTrue(report.all_match)
        self.assertEqual(report.mismatches, ())

    def test_linear_memory_probe_bounded_o_n(self) -> None:
        probe = self.svc.probe_linear_memory(small_n=80, large_n=320)
        self.assertTrue(probe.is_linear_bounded)
        self.assertGreater(probe.large_peak_bytes, 0)
        self.assertLessEqual(probe.memory_ratio, probe.size_ratio * 2.2)

    def test_fault_replay_suite_all_checks_pass(self) -> None:
        report = self.svc.run_fault_replay_suite()
        self.assertTrue(report.all_passed)
        self.assertTrue(report.parity_passed)
        self.assertTrue(report.stale_revision_blocked)
        self.assertTrue(report.idempotent_replay_verified)
        self.assertTrue(report.retraction_exact_parity)
        self.assertTrue(report.rollback_isolation_verified)

    def test_synthetic_generator_deterministic_across_runs(self) -> None:
        run_a = generate_synthetic_readings(10, base_ts_ms=self.base_ts, seed=77)
        run_b = generate_synthetic_readings(10, base_ts_ms=self.base_ts, seed=77)
        self.assertEqual(run_a, run_b)

    def test_invalid_memory_probe_bounds_raise(self) -> None:
        with self.assertRaises(ValueError):
            self.svc.probe_linear_memory(small_n=200, large_n=100)


if __name__ == "__main__":
    unittest.main()
