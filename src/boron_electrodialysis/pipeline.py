"""End-to-end electrodialysis calibration pipeline wiring all seven subsystems."""

from __future__ import annotations

import threading
from typing import Mapping, Sequence

from boron_electrodialysis.brine_cell_ingest import (
    BrineCellIngestService,
    IngestWindowPolicy,
    compute_submission_fingerprint,
)
from boron_electrodialysis.desalt_verifier import DesaltVerifierService
from boron_electrodialysis.fouling_quarantine import FoulingPolicy, FoulingQuarantineService
from boron_electrodialysis.ion_flux_align import FluxAlignmentConfig, IonFluxAlignService
from boron_electrodialysis.membrane_wal_store import (
    BatchContentConflictError,
    MembraneWalStoreService,
    RevisionConflictError,
)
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
        # Cold-start hydration: reconstruct the exact reducer, weight rhythm, and
        # quarantine holds from the active committed WAL timeline so a reopened
        # file ledger starts from the same consistent state as the writer.
        self._hydrate_from_ledger()

    def _hydrate_from_ledger(self) -> None:
        """Rebuild in-memory state from the ledger's active committed timeline."""
        active_rev = self.store.get_active_revision()
        self._rebuild_memory_from_ledger(terminal_revision=active_rev)

    def close(self) -> None:
        """Close persistent WAL ledger resources."""
        with self._lock:
            self.store.close()

    def _rollback_memory(self, target_revision: int) -> None:
        self.merger.rollback_to_revision(target_revision)
        self.quarantine.rollback_to_revision(target_revision)
        self.accum.rollback_to_revision(target_revision)

    def _rebuild_memory_from_ledger(self, terminal_revision: int) -> None:
        """Reconstruct all three stateful modules from the committed WAL timeline."""
        entries = self.store.list_commit_replay_entries()
        timeline_revisions = [entry.revision for entry in entries]
        hold_rows = self.store.list_fouling_rows_for_revisions(timeline_revisions)
        self.merger.rebuild_from_entries(
            [(entry.revision, entry.shard) for entry in entries],
            terminal_revision=terminal_revision,
        )
        self.accum.rebuild_from_entries(
            [(entry.revision, entry.shard, entry.polarity_reversed) for entry in entries],
            terminal_revision=terminal_revision,
        )
        self.quarantine.rebuild_from_decision_rows(hold_rows, timeline_revisions, terminal_revision)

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
        """Ingest, align, quarantine, merge, accumulate, and commit one stack payload.

        A committed ``batch_key`` is an identity bound to its canonical payload
        fingerprint: identical retries replay the original receipt without any
        double accounting, while a corrected payload re-uploaded under the same
        original key raises :class:`BatchContentConflictError` (HTTP 409) instead
        of being silently dropped as an idempotent replay.
        """
        with self._lock:
            policy = IngestWindowPolicy(int(window_start_ms), int(window_cutoff_ms))
            ingest_summary = self.ingest.ingest_mappings(raw_records, policy)
            request_fingerprint = compute_submission_fingerprint(
                ingest_summary.fingerprint,
                policy.window_start_ms,
                policy.window_cutoff_ms,
                bool(polarity_reversed),
            )

            cached = self.store.find_committed_batch(batch_key)
            if cached is not None:
                if (
                    cached.payload_fingerprint is not None
                    and cached.payload_fingerprint != request_fingerprint
                ):
                    raise BatchContentConflictError(
                        f"batch_key {batch_key!r} is already committed with different brine "
                        "data; a corrected re-upload under the original batch number must not "
                        "replace it. Retract the anomalous batch first, then submit the "
                        "corrected cycle.",
                        batch_key=batch_key,
                        stored_fingerprint=cached.payload_fingerprint,
                        submitted_fingerprint=request_fingerprint,
                    )
                return {
                    "receipt": cached.to_dict(),
                    "idempotent_replay": True,
                    "content_fingerprint": request_fingerprint,
                    "report": self.merger.finalize_report().to_dict(),
                    "weights": self.accum.snapshot_state().to_dict(),
                }

            active_rev = self.store.get_active_revision()
            exp_rev = active_rev if expected_revision is None else int(expected_revision)
            if exp_rev != active_rev:
                raise RevisionConflictError(f"expected revision {exp_rev} != active {active_rev}")

            next_rev = self.store.peek_next_revision()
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
                    batch_key, exp_rev, next_rev, combined_shard, report, self.accum.snapshot_state(), fouling.decisions,
                    payload_fingerprint=request_fingerprint,
                    polarity_reversed=bool(polarity_reversed),
                )
            except Exception:
                self._rollback_memory(active_rev)
                raise

            return {
                "receipt": receipt.to_dict(),
                "idempotent_replay": False,
                "content_fingerprint": request_fingerprint,
                "ingest": ingest_summary.to_dict(),
                "alignment": aligned_batch.to_dict(),
                "fouling": fouling.to_dict(),
                "report": report.to_dict(),
                "voltage_step": step_result.to_dict(),
                "predicted_score": self.accum.predict_desalination_score(report),
            }

    def retract_stack_batch(self, batch_key: str, reason: str = "late_shard_retraction") -> dict[str, object]:
        """Retract a committed batch and rebuild stats, weights, and holds together.

        Exact rational subtraction alone fixes the reduced statistics, but the
        calibration weights carry the retracted batch's gradient and — critically
        — its polarity-reversal decay rhythm, while the in-memory quarantine map
        can retain the bad batch's isolation orders. The chosen adjudication
        between accuracy and batch latency is an **exact aggregate replay**:
        replay every surviving committed shard in revision order through the
        same reducer/gradient steps using the persisted polarity flags, and
        rebuild the quarantine hold map from the surviving ledger decision rows.
        This is exact (same rational sums and same step math as the original
        microbatch path), costs O(committed batches) aggregate work rather than
        a raw per-cell recompute, and leaves ledger receipt, report, weights,
        and isolation orders at one coherent revision.
        """
        with self._lock:
            active_rev = self.store.get_active_revision()
            next_rev = self.store.peek_next_revision()
            # Validates the key is currently committed; raises StoreError -> 409.
            retracted_shard = self.store.load_committed_shard(batch_key)
            del retracted_shard  # the ledger receipt carries the exact delta

            entries = self.store.list_commit_replay_entries(exclude_batch_key=batch_key)
            timeline_revisions = [entry.revision for entry in entries]
            hold_rows = self.store.list_fouling_rows_for_revisions(timeline_revisions)

            try:
                updated_report = self.merger.rebuild_from_entries(
                    [(entry.revision, entry.shard) for entry in entries],
                    terminal_revision=next_rev,
                )
                rebuilt_weights = self.accum.rebuild_from_entries(
                    [(entry.revision, entry.shard, entry.polarity_reversed) for entry in entries],
                    terminal_revision=next_rev,
                )
                active_holds = self.quarantine.rebuild_from_decision_rows(
                    hold_rows, timeline_revisions, next_rev
                )
                receipt = self.store.retract_commit(
                    batch_key,
                    reason,
                    updated_report,
                    rebuilt_weights,
                    allocated_revision=next_rev,
                )
            except Exception:
                # The ledger transition rolls its transaction back on failure;
                # reconstruct all in-memory modules from the intact timeline so
                # no subsystem is left half-rebuilt.
                self._rebuild_memory_from_ledger(active_rev)
                raise

            return {
                "retraction": receipt.to_dict(),
                "report": updated_report.to_dict(),
                "weights": self.accum.snapshot_state().to_dict(),
                "active_holds": sorted(active_holds.keys()),
                "rebuild": {
                    "strategy": "exact_shard_replay",
                    "replayed_batches": len(entries),
                    "replayed_cells": sum(entry.shard.count for entry in entries),
                    "terminal_revision": next_rev,
                },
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
