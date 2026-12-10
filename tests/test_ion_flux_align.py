"""Unit tests for ion_flux_align shifted dispersion and extreme polarization weights."""

from __future__ import annotations

import math
import unittest

from boron_electrodialysis.brine_cell_ingest.contracts import BrineCellReading
from boron_electrodialysis.ion_flux_align import (
    FluxAlignmentConfig,
    IonFluxAlignService,
    compute_shifted_dispersion,
    stabilized_polarization_weights,
)


def _cell(
    cell_id: str,
    boron: float = 410.0,
    salinity: float = 180.0,
    diluate: float = 45.0,
    lim_cur: float = 350.0,
    app_cur: float = 290.0,
    acid_wash: bool = False,
    is_padding: bool = False,
) -> BrineCellReading:
    return BrineCellReading(
        cell_id=cell_id,
        stack_id="STACK-E01",
        sample_ts_ms=10_000,
        boron_mg_l=boron,
        feed_salinity_g_l=salinity,
        diluate_salinity_g_l=diluate,
        limiting_current_a_m2=lim_cur,
        applied_current_a_m2=app_cur,
        stack_voltage_v=28.0,
        conductivity_ms_cm=165.0,
        membrane_resistance_ohm_cm2=4.2,
        active_mask=True,
        acid_wash=acid_wash,
        is_padding=is_padding,
    )


class TestIonFluxAlign(unittest.TestCase):
    """Tests for cancellation-safe moments, zero-spread, empty stack, and scaling."""

    def test_shifted_dispersion_resists_large_offset_cancellation(self) -> None:
        base = 1e9
        vals = [base + 1.0, base + 2.0, base + 3.0, base + 4.0]
        stats = compute_shifted_dispersion("feed_salinity_g_l", vals)
        self.assertAlmostEqual(stats.mean, base + 2.5, places=6)
        self.assertAlmostEqual(stats.variance, 1.25, places=12)
        self.assertAlmostEqual(stats.stddev, math.sqrt(1.25), places=12)
        self.assertFalse(stats.zero_spread_guarded)

    def test_zero_spread_channel_guarded_without_nan(self) -> None:
        svc = IonFluxAlignService()
        cells = [_cell("C1", boron=415.0), _cell("C2", boron=415.0)]
        aligned = svc.align_cells(cells)
        self.assertTrue(aligned.boron_stats.zero_spread_guarded)
        self.assertEqual(aligned.boron_stats.stddev, 0.0)
        for item in aligned.cells:
            self.assertEqual(item.boron_zscore, 0.0)
            self.assertTrue(math.isfinite(item.boron_zscore))

    def test_empty_stack_guarded_cleanly(self) -> None:
        svc = IonFluxAlignService()
        aligned = svc.align_cells([])
        self.assertTrue(aligned.empty_stack_guarded)
        self.assertEqual(aligned.cells, ())
        self.assertEqual(aligned.boron_stats.count, 0)
        self.assertEqual(aligned.polarization_weight_sum, 0.0)

    def test_extreme_polarization_scores_no_overflow_or_underflow(self) -> None:
        high = stabilized_polarization_weights([1500.0, 1499.5, 1498.0], temperature=0.25)
        low = stabilized_polarization_weights([-1500.0, -1500.5, -1502.0], temperature=0.25)
        self.assertTrue(all(math.isfinite(w) and w >= 0.0 for w in high))
        self.assertTrue(all(math.isfinite(w) and w >= 0.0 for w in low))
        self.assertAlmostEqual(sum(high), 1.0, places=12)
        self.assertAlmostEqual(sum(low), 1.0, places=12)
        self.assertAlmostEqual(high[0], low[0], places=12)

    def test_masked_and_padding_readings_ignored_directly(self) -> None:
        svc = IonFluxAlignService()
        clean = [_cell("C1", boron=400.0), _cell("C2", boron=420.0)]
        padded = clean + [
            _cell("C3", boron=9999.0, acid_wash=True),
            _cell("C4", boron=0.0, is_padding=True),
        ]
        a_clean = svc.align_cells(clean)
        a_padded = svc.align_cells(padded)
        self.assertEqual(a_clean.cells, a_padded.cells)
        self.assertEqual(a_padded.masked_skipped, 2)

    def test_alignment_order_invariant_under_shuffled_input(self) -> None:
        svc = IonFluxAlignService()
        rows = [
            _cell("C1", boron=405.0, salinity=181.0, app_cur=280.0),
            _cell("C2", boron=415.0, salinity=183.0, app_cur=295.0),
            _cell("C3", boron=425.0, salinity=186.0, app_cur=310.0),
        ]
        a_fwd = svc.align_cells(rows)
        a_rev = svc.align_cells(list(reversed(rows)))
        self.assertEqual(a_fwd.cells, a_rev.cells)
        self.assertEqual(a_fwd.boron_stats, a_rev.boron_stats)

    def test_invalid_alignment_config_raises(self) -> None:
        with self.assertRaises(ValueError):
            FluxAlignmentConfig(polarization_temperature=0.0)


if __name__ == "__main__":
    unittest.main()
