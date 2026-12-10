"""Unit tests for fouling_quarantine outlier isolation and score stability."""

from __future__ import annotations

import math
import unittest

from boron_electrodialysis.brine_cell_ingest.contracts import BrineCellReading
from boron_electrodialysis.fouling_quarantine import (
    FoulingQuarantineService,
    StaleRevisionError,
    stabilized_conductivity_scores,
)


def _stack_cell(
    stack_id: str,
    resistance: float,
    conductivity: float = 165.0,
) -> BrineCellReading:
    return BrineCellReading(
        cell_id=f"CELL-{stack_id}",
        stack_id=stack_id,
        sample_ts_ms=10_000,
        boron_mg_l=415.0,
        feed_salinity_g_l=184.0,
        diluate_salinity_g_l=45.0,
        limiting_current_a_m2=350.0,
        applied_current_a_m2=295.0,
        stack_voltage_v=28.5,
        conductivity_ms_cm=conductivity,
        membrane_resistance_ohm_cm2=resistance,
    )


class TestFoulingQuarantine(unittest.TestCase):
    """Tests for fouling outlier quarantine, attenuation, scaling, and revisions."""

    def test_severe_fouling_stack_quarantined_with_zero_attenuation(self) -> None:
        svc = FoulingQuarantineService()
        rows = [
            _stack_cell("STACK-1", 4.20),
            _stack_cell("STACK-2", 4.25),
            _stack_cell("STACK-3", 4.30),
            _stack_cell("STACK-FOUL", 28.5, conductivity=65.0),
        ]
        res = svc.evaluate_readings(rows, membrane_revision=1)
        self.assertIn("STACK-FOUL", res.quarantined_stacks)
        self.assertEqual(res.attenuations["STACK-FOUL"], 0.0)
        self.assertEqual(res.attenuations["STACK-1"], 1.0)

    def test_moderate_scaling_stack_smoothly_attenuated(self) -> None:
        svc = FoulingQuarantineService()
        rows = [
            _stack_cell("STACK-1", 4.0),
            _stack_cell("STACK-2", 4.2),
            _stack_cell("STACK-3", 4.4),
            _stack_cell("STACK-4", 4.6),
            _stack_cell("STACK-5", 4.8),
            _stack_cell("STACK-MOD", 5.9, conductivity=150.0),
        ]
        res = svc.evaluate_readings(rows, membrane_revision=1)
        self.assertIn("STACK-MOD", res.attenuated_stacks)
        att = res.attenuations["STACK-MOD"]
        self.assertGreater(att, 0.0)
        self.assertLess(att, 1.0)

    def test_extreme_conductivity_scores_no_overflow_or_underflow(self) -> None:
        high = stabilized_conductivity_scores({"A": 12000.0, "B": 11990.0}, temperature=10.0)
        low = stabilized_conductivity_scores({"A": -12000.0, "B": -12010.0}, temperature=10.0)
        self.assertTrue(all(math.isfinite(v) for v in high.values()))
        self.assertTrue(all(math.isfinite(v) for v in low.values()))
        self.assertAlmostEqual(sum(high.values()), 1.0, places=12)
        self.assertAlmostEqual(high["A"], low["A"], places=12)

    def test_stale_membrane_revision_rejected(self) -> None:
        svc = FoulingQuarantineService()
        svc.evaluate_readings([_stack_cell("STACK-1", 4.2)], membrane_revision=3)
        with self.assertRaises(StaleRevisionError):
            svc.evaluate_readings([_stack_cell("STACK-1", 4.2)], membrane_revision=2)

    def test_rollback_clears_superseded_quarantine_holds(self) -> None:
        svc = FoulingQuarantineService()
        svc.evaluate_readings([_stack_cell("STACK-1", 4.2)], membrane_revision=1)
        svc.evaluate_readings(
            [_stack_cell("STACK-1", 4.2), _stack_cell("STACK-BAD", 30.0, conductivity=40.0)],
            membrane_revision=2,
        )
        self.assertIn("STACK-BAD", svc.get_active_holds())
        restored = svc.rollback_to_revision(1)
        self.assertEqual(restored, {})
        self.assertEqual(svc.active_revision, 1)

    def test_uniform_healthy_stacks_receive_full_attenuation(self) -> None:
        svc = FoulingQuarantineService()
        rows = [_stack_cell("STACK-1", 4.2), _stack_cell("STACK-2", 4.2)]
        res = svc.evaluate_readings(rows, membrane_revision=1)
        self.assertEqual(res.quarantined_stacks, ())
        self.assertEqual(res.attenuations, {"STACK-1": 1.0, "STACK-2": 1.0})


if __name__ == "__main__":
    unittest.main()
