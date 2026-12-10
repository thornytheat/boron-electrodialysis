"""End-to-end electrodialysis calibration pipeline wiring all seven subsystems."""

from __future__ import annotations

import threading
from typing import Mapping, Sequence

from boron_electrodialysis.brine_cell_ingest import BrineCellIngestService, IngestWindowPolicy
from boron_electrodialysis.desalt_verifier import DesaltVerifierService
from boron_electrodialysis.fouling_quarantine import FoulingPolicy, FoulingQuarantineService
from boron_electrodialysis.ion_flux_align import FluxAlignmentConfig, IonFluxAlignService
from boron_electrodialysis.membrane_wal_store import MembraneWalStoreService, RevisionConflictError
from boron_electrodialysis.stack_shard_merge import ShardMergePolicy, StackShardMergeService
from boron_electrodialysis.voltage_accum import VoltageAccumConfig, VoltageAccumService


class ElectrodialysisPipeline:
    """Thread-safe coordinator across ingestion, alignment, reduction, and WAL ledger."""

    def __init__(
        self,
        db_path: str = ":memory:",
        flux_config: FluxAlignmentConfig | None = None,
        merge_policy: ShardMergePolicy | None = None,
        fouling_policy: FoulingPolicy | None = None,
        accum_config: VoltageAccumConfig | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.ingest = BrineCellIngestService()
        self.align = IonFluxAlignService(flux_config)
        self.merger = StackShardMergeService(merge_policy)
        self.quarantine = FoulingQuarantineService(fouling_policy)
        self.accum = VoltageAccumService(accum_config)
        self.store = MembraneWalStoreService(db_path)
        self.verifier = DesaltVerifierService()

    def close(self) -> None:
        """Close persistent WAL ledger resources."""
        with self._lock:
            self.store.close()

    def _rollback_memory(self, target_revision: int) -> None:
        self.merger.rollback_to_revision(target_revision)
        self.quarantine.rollback_to_revision(target_revision)
        self.accum.rollback_to_revision(target_revision)

    def commit_stack_batch(
        self,
        batch_key: str,
        raw_records: Sequence[Mapping[str, object]],
        window_start_ms: int,
        window_cutoff_ms: int,
        expected_revision: int | None = None,
        polarity_reversed: bool = False,
        micro_chunk_size: int | None = None,
    ) -> dict[str, object]:
        """Ingest, align, quarantine, merge, accumulate, and commit one stack payload."""
        with self._lock:
            cached = self.store.find_committed_batch(batch_key)
            if cached is not None:
                return {
                    "receipt": cached.to_dict(),
                    "idempotent_replay": True,
                    "report": self.merger.finalize_report().to_dict(),
                    "weights": self.accum.snapshot_state().to_dict(),
                }

            active_rev = self.store.get_active_revision()
            exp_rev = active_rev if expected_revision is None else int(expected_revision)
            if exp_rev != active_rev:
                raise RevisionConflictError(f"expected revision {exp_rev} != active {active_rev}")

            next_rev = self.store.peek_next_revision()
            policy = IngestWindowPolicy(int(window_start_ms), int(window_cutoff_ms))
            ingest_summary = self.ingest.ingest_mappings(raw_records, policy)
            aligned_batch = self.align.align_cells(ingest_summary.accepted)

            try:
                fouling = self.quarantine.evaluate_aligned_cells(aligned_batch.cells, membrane_revision=next_rev)
                cells = aligned_batch.cells
                if micro_chunk_size is not None and 0 < micro_chunk_size < len(cells):
                    chunks = [cells[i : i + micro_chunk_size] for i in range(0, len(cells), micro_chunk_size)]
                else:
                    chunks = [cells] if cells else []

                micro_shards = [self.merger.build_shard_from_aligned(ch, fouling.attenuations) for ch in chunks]
                combined_shard = self.merger.merge_accumulators(micro_shards)
                report = self.merger.commit_shard(combined_shard, revision=next_rev)
                step_result = self.accum.step_from_shards(micro_shards, next_rev, polarity_reversed)
                receipt = self.store.commit_batch(
                    batch_key, exp_rev, next_rev, combined_shard, report, self.accum.snapshot_state(), fouling.decisions
                )
            except Exception:
                self._rollback_memory(active_rev)
                raise

            return {
                "receipt": receipt.to_dict(),
                "idempotent_replay": False,
                "ingest": ingest_summary.to_dict(),
                "alignment": aligned_batch.to_dict(),
                "fouling": fouling.to_dict(),
                "report": report.to_dict(),
                "voltage_step": step_result.to_dict(),
                "predicted_score": self.accum.predict_desalination_score(report),
            }

    def retract_stack_batch(self, batch_key: str, reason: str = "late_shard_retraction") -> dict[str, object]:
        """Retract a previously committed stack batch via exact rational subtraction."""
        with self._lock:
            active_rev = self.store.get_active_revision()
            next_rev = self.store.peek_next_revision()
            retracted_shard = self.store.load_committed_shard(batch_key)
            try:
                updated_report = self.merger.apply_retraction(retracted_shard, new_revision=next_rev)
                self.quarantine.evaluate_aligned_cells((), membrane_revision=next_rev)
                self.accum.commit_step(membrane_revision=next_rev, polarity_reversed=False)
                receipt = self.store.retract_commit(batch_key, reason, updated_report, self.accum.snapshot_state())
            except Exception:
                self._rollback_memory(active_rev)
                raise
            return {
                "retraction": receipt.to_dict(),
                "report": updated_report.to_dict(),
                "weights": self.accum.snapshot_state().to_dict(),
            }

    def rollback_revision(self, target_revision: int) -> dict[str, object]:
        """Atomically roll back WAL ledger and isolate all downstream accumulators."""
        with self._lock:
            rb_receipt = self.store.rollback_to_revision(target_revision)
            restored_report = self.merger.rollback_to_revision(target_revision)
            restored_holds = self.quarantine.rollback_to_revision(target_revision)
            restored_weights = self.accum.rollback_to_revision(target_revision)
            return {
                "rollback": rb_receipt.to_dict(),
                "report": restored_report.to_dict(),
                "weights": restored_weights.to_dict(),
                "active_holds": sorted(restored_holds.keys()),
            }

    def get_revisions_state(self) -> dict[str, object]:
        """Return consistent snapshot of WAL ledger, reduced report, and weights."""
        with self._lock:
            return {
                "ledger": self.store.snapshot_ledger().to_dict(),
                "report": self.merger.finalize_report().to_dict(),
                "weights": self.accum.snapshot_state().to_dict(),
            }
