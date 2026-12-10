"""Schedule parity verification, fault replay, and tracemalloc memory probing."""

from __future__ import annotations

import gc
import random
import tracemalloc
from typing import Sequence

from boron_electrodialysis.brine_cell_ingest import (
    BrineCellIngestService,
    BrineCellReading,
    IngestWindowPolicy,
)
from boron_electrodialysis.fouling_quarantine import (
    FoulingQuarantineService,
    StaleRevisionError,
)
from boron_electrodialysis.ion_flux_align import IonFluxAlignService
from boron_electrodialysis.membrane_wal_store import (
    MembraneWalStoreService,
    RevisionConflictError,
)
from boron_electrodialysis.stack_shard_merge import StackShardMergeService
from boron_electrodialysis.voltage_accum import VoltageAccumService

from .contracts import (
    FaultReplayReport,
    LinearMemoryProbeReport,
    ParitySuiteReport,
    ScheduleOutcome,
)


def generate_synthetic_readings(
    count: int,
    base_ts_ms: int = 1_733_700_000_000,
    stack_count: int = 4,
    seed: int = 9804,
) -> tuple[BrineCellReading, ...]:
    """Generate deterministic high-salinity brine membrane-pair telemetry."""
    rng = random.Random(seed)
    items: list[BrineCellReading] = []
    for idx in range(count):
        stack_idx = (idx % max(1, stack_count)) + 1
        feed = 180.0 + rng.uniform(-3.0, 4.5)
        desalt = 0.72 + rng.uniform(-0.04, 0.05)
        lim_cur = 345.0 + rng.uniform(-8.0, 12.0)
        items.append(
            BrineCellReading(
                cell_id=f"CELL-SYN-{idx:04d}",
                stack_id=f"STACK-SYN-{stack_idx:02d}",
                sample_ts_ms=base_ts_ms + (idx * 1000),
                boron_mg_l=410.0 + rng.uniform(-6.0, 8.0),
                feed_salinity_g_l=feed,
                diluate_salinity_g_l=feed * (1.0 - desalt),
                limiting_current_a_m2=lim_cur,
                applied_current_a_m2=lim_cur * rng.uniform(0.78, 0.90),
                stack_voltage_v=28.0 + rng.uniform(-0.6, 0.9),
                conductivity_ms_cm=164.0 + rng.uniform(-2.5, 3.0),
                membrane_resistance_ohm_cm2=4.2 + rng.uniform(-0.15, 0.20),
            )
        )
    return tuple(items)


class DesaltVerifierService:
    """Runs invariance suites, fault replays, and linear-memory probes."""

    def __init__(self, seed: int = 9804) -> None:
        self._seed = seed

    def _run_chunked_schedule(
        self,
        schedule_name: str,
        readings: Sequence[BrineCellReading],
        policy: IngestWindowPolicy,
        chunk_size: int | None,
        by_stack: bool = False,
        polarity_reversed: bool = False,
    ) -> ScheduleOutcome:
        ingest = BrineCellIngestService()
        merger = StackShardMergeService()
        accum = VoltageAccumService()
        active = ingest.ingest_window(readings, policy).accepted

        if by_stack:
            grouped = ingest.partition_by_stack(active)
            chunks = [grouped[sid] for sid in reversed(sorted(grouped.keys()))]
        elif chunk_size is None or chunk_size <= 0 or chunk_size >= len(active):
            chunks = [active] if active else []
        else:
            chunks = [active[i : i + chunk_size] for i in range(0, len(active), chunk_size)]

        shards = [merger.build_shard_from_readings(chunk) for chunk in chunks]
        report = merger.finalize_report(merger.merge_accumulators(shards))
        step = accum.step_from_shards(shards, membrane_revision=1, polarity_reversed=polarity_reversed)
        return ScheduleOutcome(
            schedule_name=schedule_name,
            cell_count=report.cell_count,
            mean_desalination_rate=report.mean_desalination_rate,
            weighted_desalination_rate=report.weighted_desalination_rate,
            desalination_variance=report.desalination_variance,
            exact_signature=report.exact_signature,
            weights=step.updated_weights,
        )

    def _inject_noise_rows(
        self,
        readings: Sequence[BrineCellReading],
        policy: IngestWindowPolicy,
    ) -> list[BrineCellReading]:
        ts_mid = (policy.window_start_ms + policy.window_cutoff_ms) // 2
        pad = BrineCellReading("CELL-PAD-999", "STACK-NOISE", ts_mid, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, False, True)
        wash = BrineCellReading("CELL-WASH-999", "STACK-NOISE", ts_mid + 1, 5.0, 8.0, 7.8, 15.0, 0.0, 0.4, 9.0, 11.0, True, True, False)
        future = BrineCellReading("CELL-FUTURE-999", "STACK-NOISE", policy.window_cutoff_ms + 50_000, 999.0, 300.0, 10.0, 500.0, 450.0, 40.0, 220.0, 3.5)
        return [*readings, pad, wash, future]

    def run_parity_suite(
        self,
        readings: Sequence[BrineCellReading],
        policy: IngestWindowPolicy,
        polarity_reversed: bool = False,
    ) -> ParitySuiteReport:
        """Compare single, micro, full, shuffled, reversed, sharded, and padded schedules."""
        shuffled = list(readings)
        random.Random(self._seed).shuffle(shuffled)
        noisy = self._inject_noise_rows(shuffled, policy)
        schedules = (
            ("full", readings, None, False),
            ("single", readings, 1, False),
            ("micro_2", readings, 2, False),
            ("micro_3", readings, 3, False),
            ("shuffled", shuffled, 2, False),
            ("reversed", list(reversed(readings)), 3, False),
            ("sharded_by_stack", shuffled, None, True),
            ("padded_and_future", noisy, 2, False),
        )
        outcomes = tuple(
            self._run_chunked_schedule(name, rows, policy, csize, by_stack, polarity_reversed)
            for name, rows, csize, by_stack in schedules
        )
        base = outcomes[0]
        mismatches = tuple(
            c.schedule_name
            for c in outcomes[1:]
            if (c.exact_signature, c.mean_desalination_rate, c.weighted_desalination_rate, c.desalination_variance, c.weights)
            != (base.exact_signature, base.mean_desalination_rate, base.weighted_desalination_rate, base.desalination_variance, base.weights)
        )
        return ParitySuiteReport(len(mismatches) == 0, base.schedule_name, mismatches, outcomes)

    def probe_linear_memory(self, small_n: int = 120, large_n: int = 600) -> LinearMemoryProbeReport:
        """Measure peak tracemalloc allocation at two scales to verify O(N) bounds."""
        if small_n <= 0 or large_n <= small_n:
            raise ValueError("require 0 < small_n < large_n")

        def _measure_peak(n: int) -> int:
            gc.collect()
            was_tracing = tracemalloc.is_tracing()
            if not was_tracing:
                tracemalloc.start()
            tracemalloc.reset_peak()
            base_ts = 1_733_700_000_000
            policy = IngestWindowPolicy(base_ts, base_ts + (n * 1000) + 1000)
            rows = generate_synthetic_readings(n, base_ts_ms=base_ts, seed=self._seed)
            summary = BrineCellIngestService().ingest_window(rows, policy)
            aligned = IonFluxAlignService().align_cells(summary.accepted)
            merger = StackShardMergeService()
            _ = merger.finalize_report(merger.build_shard_from_aligned(aligned.cells))
            _, peak = tracemalloc.get_traced_memory()
            if not was_tracing:
                tracemalloc.stop()
            return int(peak)

        small_peak = max(1, _measure_peak(small_n))
        large_peak = max(1, _measure_peak(large_n))
        size_ratio = float(large_n) / float(small_n)
        memory_ratio = float(large_peak) / float(small_peak)
        bytes_per_cell = float(large_peak) / float(large_n)
        is_bounded = (memory_ratio <= size_ratio * 2.2) and (bytes_per_cell <= 16_384.0)
        return LinearMemoryProbeReport(small_n, large_n, small_peak, large_peak, size_ratio, memory_ratio, bytes_per_cell, is_bounded)

    def _run_reupload_retraction_scenario(
        self,
        rows: Sequence[BrineCellReading],
        base_ts: int,
    ) -> tuple[bool, bool, dict[str, object]]:
        """Verify same-key content conflict, safe replay, and rhythm-correct rebuild."""
        # Lazy import avoids the pipeline <-> verifier module cycle at import time.
        from boron_electrodialysis.membrane_wal_store import BatchContentConflictError
        from boron_electrodialysis.pipeline import ElectrodialysisPipeline

        records_a = [item.to_dict() for item in rows[:6]]
        records_b = [item.to_dict() for item in rows[6:12]]
        corrected_b = [dict(item) for item in records_b]
        corrected_b[0]["boron_mg_l"] = float(corrected_b[0]["boron_mg_l"]) + 120.0
        window_cutoff = base_ts + 100_000

        pipeline = ElectrodialysisPipeline(":memory:")
        try:
            a_res = pipeline.commit_stack_batch(
                "fr-reupload-a", records_a, base_ts, window_cutoff,
                expected_revision=0, polarity_reversed=False, micro_chunk_size=2,
            )
            b_res = pipeline.commit_stack_batch(
                "fr-reupload-b", records_b, base_ts, window_cutoff,
                expected_revision=1, polarity_reversed=True, micro_chunk_size=2,
            )
            conflict_blocked = False
            try:
                pipeline.commit_stack_batch(
                    "fr-reupload-b", corrected_b, base_ts, window_cutoff,
                    expected_revision=2, polarity_reversed=True, micro_chunk_size=2,
                )
            except BatchContentConflictError:
                conflict_blocked = True

            replay = pipeline.commit_stack_batch(
                "fr-reupload-b", [dict(item) for item in records_b], base_ts, window_cutoff,
                expected_revision=0, polarity_reversed=True, micro_chunk_size=2,
            )
            replay_idempotent = bool(
                replay.get("idempotent_replay")
                and replay["receipt"]["revision"] == b_res["receipt"]["revision"]
            )
            revision_after_replay = pipeline.store.get_active_revision()

            ret = pipeline.retract_stack_batch(
                "fr-reupload-b", reason="fault_replay_corrected_reupload"
            )
            report_matches = ret["report"]["exact_signature"] == a_res["report"]["exact_signature"]
            weights_match = ret["weights"]["weights"] == list(
                a_res["voltage_step"]["updated_weights"]
            )
            revision_coherent = (
                pipeline.store.get_active_revision()
                == ret["retraction"]["retraction_revision"]
                == ret["weights"]["membrane_revision"]
            )
            rebuild_ok = bool(
                conflict_blocked
                and replay_idempotent
                and revision_after_replay == 2
                and report_matches
                and weights_match
                and ret["weights"]["reversal_count"] == 0
                and revision_coherent
            )
            details: dict[str, object] = {
                "content_conflict_blocked": conflict_blocked,
                "same_content_replay_idempotent": replay_idempotent,
                "replay_revision_unchanged": revision_after_replay == 2,
                "retraction_report_matches_clean_a": report_matches,
                "retraction_weights_match_clean_a_rhythm": weights_match,
                "retraction_reversal_count": ret["weights"]["reversal_count"],
                "retraction_revision_coherent": revision_coherent,
                "rebuild_strategy": ret["rebuild"]["strategy"],
            }
            return conflict_blocked, rebuild_ok, details
        finally:
            pipeline.close()

    def run_fault_replay_suite(self) -> FaultReplayReport:
        """Exercise schedule parity, stale fencing, idempotency, retraction, and rollback."""
        base_ts = 1_733_700_000_000
        policy = IngestWindowPolicy(base_ts, base_ts + 100_000)
        rows = generate_synthetic_readings(12, base_ts_ms=base_ts, seed=self._seed)
        parity = self.run_parity_suite(rows, policy)

        store = MembraneWalStoreService(":memory:")
        merger, quarantine, accum = StackShardMergeService(), FoulingQuarantineService(), VoltageAccumService()
        try:
            shard_a = merger.build_shard_from_readings(rows[:6])
            shard_b = merger.build_shard_from_readings(rows[6:])
            eval_1 = quarantine.evaluate_readings(rows[:6], membrane_revision=1)
            rep_1 = merger.commit_shard(shard_a, revision=1)
            accum.step_from_shards((shard_a,), membrane_revision=1)
            receipt_1 = store.commit_batch("fault-replay-key-a", 0, 1, shard_a, rep_1, accum.snapshot_state(), eval_1.decisions)
            replay = store.commit_batch("fault-replay-key-a", 0, 1, shard_a, rep_1, accum.snapshot_state(), eval_1.decisions)
            idempotent_ok = replay.idempotent_replay and replay.revision == receipt_1.revision

            stale_blocked = False
            try:
                quarantine.evaluate_readings(rows[:6], membrane_revision=0)
            except StaleRevisionError:
                stale_blocked = True

            conflict_blocked = False
            try:
                store.commit_batch("fault-replay-conflict", 0, 2, shard_b, rep_1, accum.snapshot_state(), ())
            except RevisionConflictError:
                conflict_blocked = True

            eval_2 = quarantine.evaluate_readings(rows[6:], membrane_revision=2)
            rep_2 = merger.commit_shard(shard_b, revision=2)
            accum.step_from_shards((shard_b,), membrane_revision=2)
            store.commit_batch("fault-replay-key-b", 1, 2, shard_b, rep_2, accum.snapshot_state(), eval_2.decisions)

            retracted_shard = store.load_committed_shard("fault-replay-key-b")
            rep_retract = merger.apply_retraction(retracted_shard, new_revision=3)
            store.retract_commit("fault-replay-key-b", "fault_replay_late_retraction", rep_retract, accum.snapshot_state())
            retraction_exact = rep_retract.exact_signature == rep_1.exact_signature

            rb = store.rollback_to_revision(1)
            rb_merge = merger.rollback_to_revision(1)
            quarantine.rollback_to_revision(1)
            rb_accum = accum.rollback_to_revision(1)
            rollback_ok = (
                rb.target_revision == 1
                and rb_merge.exact_signature == rep_1.exact_signature
                and rb_accum.weights == receipt_1.weights
                and quarantine.active_revision == 1
            )
        finally:
            store.close()

        content_conflict_verified, rebuild_consistency, reupload_details = (
            self._run_reupload_retraction_scenario(rows, base_ts)
        )

        return FaultReplayReport(
            parity_passed=parity.all_match,
            stale_revision_blocked=stale_blocked and conflict_blocked,
            idempotent_replay_verified=idempotent_ok,
            retraction_exact_parity=retraction_exact,
            rollback_isolation_verified=rollback_ok,
            content_conflict_verified=content_conflict_verified,
            retraction_rebuild_consistency=rebuild_consistency,
            details={
                "schedules_verified": len(parity.outcomes),
                "retraction_signature_match": retraction_exact,
                "rollback_target_revision": 1,
                **reupload_details,
            },
        )
