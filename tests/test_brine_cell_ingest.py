"""Unit tests for brine_cell_ingest causal window fencing and mask isolation."""

from __future__ import annotations

import math
import unittest

from boron_electrodialysis.brine_cell_ingest import (
    BrineCellIngestService,
    BrineCellReading,
    IngestWindowPolicy,
)


def _make_reading(
    cell_id: str = "CELL-01",
    stack_id: str = "STACK-A",
    sample_ts_ms: int = 10_000,
    boron_mg_l: float = 410.0,
    feed_salinity_g_l: float = 182.0,
    diluate_salinity_g_l: float = 45.0,
    active_mask: bool = True,
    acid_wash: bool = False,
    is_padding: bool = False,
) -> BrineCellReading:
    return BrineCellReading(
        cell_id=cell_id,
        stack_id=stack_id,
        sample_ts_ms=sample_ts_ms,
        boron_mg_l=boron_mg_l,
        feed_salinity_g_l=feed_salinity_g_l,
        diluate_salinity_g_l=diluate_salinity_g_l,
        limiting_current_a_m2=350.0,
        applied_current_a_m2=290.0,
        stack_voltage_v=28.5,
        conductivity_ms_cm=165.0,
        membrane_resistance_ohm_cm2=4.25,
        active_mask=active_mask,
        acid_wash=acid_wash,
        is_padding=is_padding,
    )


class TestBrineCellIngest(unittest.TestCase):
    """Tests covering causal window cutoff, masks, sentinels, and canonical sort."""

    def setUp(self) -> None:
        self.svc = BrineCellIngestService()
        self.policy = IngestWindowPolicy(window_start_ms=5_000, window_cutoff_ms=20_000)

    def test_causal_window_rejects_future_and_expired_timestamps(self) -> None:
        rows = [
            _make_reading("C1", sample_ts_ms=4_999),
            _make_reading("C2", sample_ts_ms=10_000),
            _make_reading("C3", sample_ts_ms=20_000),
            _make_reading("C4", sample_ts_ms=20_001),
        ]
        summary = self.svc.ingest_window(rows, self.policy)
        self.assertEqual([r.cell_id for r in summary.accepted], ["C2", "C3"])
        self.assertEqual(summary.expired_dropped, 1)
        self.assertEqual(summary.future_dropped, 1)

    def test_acid_wash_padding_and_inactive_masks_zero_contribution(self) -> None:
        clean = [_make_reading("C1", sample_ts_ms=10_000)]
        masked = clean + [
            _make_reading("C2", sample_ts_ms=11_000, acid_wash=True),
            _make_reading("C3", sample_ts_ms=12_000, is_padding=True),
            _make_reading("C4", sample_ts_ms=13_000, active_mask=False),
        ]
        s_clean = self.svc.ingest_window(clean, self.policy)
        s_masked = self.svc.ingest_window(masked, self.policy)
        self.assertEqual(s_clean.accepted, s_masked.accepted)
        self.assertEqual(s_clean.fingerprint, s_masked.fingerprint)
        self.assertEqual(s_masked.masked_dropped, 3)

    def test_canonical_sorting_and_order_invariant_fingerprint(self) -> None:
        r1 = _make_reading("C2", stack_id="STACK-B", sample_ts_ms=12_000)
        r2 = _make_reading("C1", stack_id="STACK-A", sample_ts_ms=15_000)
        r3 = _make_reading("C1", stack_id="STACK-A", sample_ts_ms=10_000)
        s_fwd = self.svc.ingest_window([r1, r2, r3], self.policy)
        s_rev = self.svc.ingest_window([r3, r1, r2], self.policy)
        self.assertEqual(s_fwd.accepted, s_rev.accepted)
        self.assertEqual(s_fwd.fingerprint, s_rev.fingerprint)
        self.assertEqual(
            [(r.stack_id, r.cell_id, r.sample_ts_ms) for r in s_fwd.accepted],
            [("STACK-A", "C1", 10_000), ("STACK-A", "C1", 15_000), ("STACK-B", "C2", 12_000)],
        )

    def test_sentinel_and_non_finite_values_dropped(self) -> None:
        rows = [
            _make_reading("C1", boron_mg_l=410.0),
            _make_reading("C2", boron_mg_l=-999.0),
            _make_reading("C3", boron_mg_l=math.nan),
            _make_reading("C4", feed_salinity_g_l=0.0),
        ]
        summary = self.svc.ingest_window(rows, self.policy)
        self.assertEqual([r.cell_id for r in summary.accepted], ["C1"])
        self.assertEqual(summary.invalid_dropped, 3)

    def test_duplicate_canonical_keys_deduplicated(self) -> None:
        r1 = _make_reading("C1", stack_id="STACK-A", sample_ts_ms=10_000)
        r2 = _make_reading("C1", stack_id="STACK-A", sample_ts_ms=10_000)
        summary = self.svc.ingest_window([r1, r2], self.policy)
        self.assertEqual(len(summary.accepted), 1)
        self.assertEqual(summary.duplicate_dropped, 1)

    def test_partition_by_stack_deterministic_order(self) -> None:
        rows = [
            _make_reading("C2", stack_id="STACK-Z", sample_ts_ms=12_000),
            _make_reading("C1", stack_id="STACK-A", sample_ts_ms=10_000),
        ]
        grouped = self.svc.partition_by_stack(rows)
        self.assertEqual(list(grouped.keys()), ["STACK-A", "STACK-Z"])

    def test_invalid_window_policy_raises(self) -> None:
        with self.assertRaises(ValueError):
            IngestWindowPolicy(window_start_ms=20_000, window_cutoff_ms=10_000)


if __name__ == "__main__":
    unittest.main()
