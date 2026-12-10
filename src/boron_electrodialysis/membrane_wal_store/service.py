"""SQLite WAL ledger with BEGIN IMMEDIATE optimistic concurrency and rollback."""

from __future__ import annotations

from fractions import Fraction
import json
import sqlite3
import threading
import time
from typing import Sequence

from boron_electrodialysis.fouling_quarantine.contracts import QuarantineDecision
from boron_electrodialysis.stack_shard_merge.contracts import (
    ExactStackAccumulator,
    ReducedStackReport,
)
from boron_electrodialysis.voltage_accum.contracts import VoltageWeightState

from .contracts import (
    BatchContentConflictError,
    CommitReceipt,
    CommitReplayEntry,
    LedgerStateSnapshot,
    RetractionReceipt,
    RevisionConflictError,
    RollbackReceipt,
    StoreError,
)


def _pair(val: Fraction) -> list[int]:
    return [val.numerator, val.denominator]


def _parse_sig(raw_json: str) -> tuple[int, str, str, str, str, str, str]:
    s = json.loads(raw_json)
    return (int(s[0]), str(s[1]), str(s[2]), str(s[3]), str(s[4]), str(s[5]), str(s[6]))


def _parse_weights(raw_json: str) -> tuple[float, float, float]:
    w = json.loads(raw_json)
    return (float(w[0]), float(w[1]), float(w[2]))


def serialize_accumulator(acc: ExactStackAccumulator) -> str:
    """Encode an ExactStackAccumulator losslessly as JSON rational pairs."""
    payload = {
        "count": acc.count,
        "weight_sum": _pair(acc.weight_sum),
        "desalt_sum": _pair(acc.desalt_sum),
        "desalt_sq_sum": _pair(acc.desalt_sq_sum),
        "weighted_desalt_sum": _pair(acc.weighted_desalt_sum),
        "boron_flux_sum": _pair(acc.boron_flux_sum),
        "current_eff_sum": _pair(acc.current_eff_sum),
        "stack_counts": [[sid, cnt] for sid, cnt in acc.stack_counts],
    }
    return json.dumps(payload, separators=(",", ":"))


def deserialize_accumulator(raw: str) -> ExactStackAccumulator:
    """Decode lossless JSON back into an ExactStackAccumulator."""
    d = json.loads(raw)
    return ExactStackAccumulator(
        count=int(d["count"]),
        weight_sum=Fraction(d["weight_sum"][0], d["weight_sum"][1]),
        desalt_sum=Fraction(d["desalt_sum"][0], d["desalt_sum"][1]),
        desalt_sq_sum=Fraction(d["desalt_sq_sum"][0], d["desalt_sq_sum"][1]),
        weighted_desalt_sum=Fraction(d["weighted_desalt_sum"][0], d["weighted_desalt_sum"][1]),
        boron_flux_sum=Fraction(d["boron_flux_sum"][0], d["boron_flux_sum"][1]),
        current_eff_sum=Fraction(d["current_eff_sum"][0], d["current_eff_sum"][1]),
        stack_counts=tuple((str(p[0]), int(p[1])) for p in d["stack_counts"]),
    )


class MembraneWalStoreService:
    """Persistent SQLite WAL store for electrodialysis calibration checkpoints."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, timeout=5.0, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        """Close the underlying SQLite connection safely."""
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            if self._db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "CREATE TABLE IF NOT EXISTS membrane_revisions ("
                    "revision INTEGER PRIMARY KEY, batch_key TEXT NOT NULL, status TEXT NOT NULL, "
                    "cell_count INTEGER NOT NULL, exact_signature_json TEXT NOT NULL, "
                    "weights_json TEXT NOT NULL, reversal_count INTEGER NOT NULL, "
                    "polarity_reversed INTEGER NOT NULL DEFAULT 0, created_ts_ms INTEGER NOT NULL)"
                )
                self._conn.execute(
                    "CREATE TABLE IF NOT EXISTS stack_commits ("
                    "batch_key TEXT PRIMARY KEY, revision INTEGER NOT NULL, status TEXT NOT NULL, "
                    "shard_json TEXT NOT NULL, report_json TEXT NOT NULL, created_ts_ms INTEGER NOT NULL, "
                    "payload_fingerprint TEXT)"
                )
                self._conn.execute(
                    "CREATE TABLE IF NOT EXISTS fouling_holds ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, revision INTEGER NOT NULL, stack_id TEXT NOT NULL, "
                    "status TEXT NOT NULL, attenuation REAL NOT NULL, reason TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1)"
                )
                # Forward migration for ledgers created by earlier snapshots.
                rev_cols = {str(r["name"]) for r in self._conn.execute("PRAGMA table_info(membrane_revisions)")}
                if "polarity_reversed" not in rev_cols:
                    self._conn.execute(
                        "ALTER TABLE membrane_revisions ADD COLUMN polarity_reversed INTEGER NOT NULL DEFAULT 0"
                    )
                commit_cols = {str(r["name"]) for r in self._conn.execute("PRAGMA table_info(stack_commits)")}
                if "payload_fingerprint" not in commit_cols:
                    self._conn.execute(
                        "ALTER TABLE stack_commits ADD COLUMN payload_fingerprint TEXT"
                    )
                cnt = int(self._conn.execute("SELECT COUNT(*) FROM membrane_revisions WHERE revision = 0").fetchone()[0])
                if cnt == 0:
                    self._conn.execute(
                        "INSERT INTO membrane_revisions "
                        "(revision, batch_key, status, cell_count, exact_signature_json, weights_json, "
                        "reversal_count, polarity_reversed, created_ts_ms) "
                        "VALUES (0, '__genesis__', 'active', 0, ?, ?, 0, 0, ?)",
                        (json.dumps(list(ExactStackAccumulator().exact_key())), json.dumps([0.50, 0.30, 0.20]), int(time.time() * 1000)),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _active_rev(self) -> int:
        row = self._conn.execute("SELECT COALESCE(MAX(revision), 0) FROM membrane_revisions WHERE status = 'active'").fetchone()
        return int(row[0])

    def _next_rev(self) -> int:
        row = self._conn.execute("SELECT COALESCE(MAX(revision), 0) FROM membrane_revisions").fetchone()
        return int(row[0]) + 1

    def _quarantined_for_rev(self, revision: int) -> tuple[str, ...]:
        rows = self._conn.execute(
            "SELECT stack_id FROM fouling_holds WHERE revision = ? AND status = 'quarantined' AND active = 1 ORDER BY stack_id",
            (revision,),
        ).fetchall()
        return tuple(str(r["stack_id"]) for r in rows)

    def _receipt_from_row(self, batch_key: str, row: sqlite3.Row, replay: bool) -> CommitReceipt:
        rev = int(row["revision"])
        try:
            fingerprint = None if row["payload_fingerprint"] is None else str(row["payload_fingerprint"])
        except (IndexError, KeyError):
            fingerprint = None
        return CommitReceipt(
            batch_key=batch_key,
            revision=rev,
            idempotent_replay=replay,
            cell_count=int(row["cell_count"]),
            exact_signature=_parse_sig(str(row["exact_signature_json"])),
            weights=_parse_weights(str(row["weights_json"])),
            quarantined_stacks=self._quarantined_for_rev(rev),
            payload_fingerprint=fingerprint,
        )

    def get_active_revision(self) -> int:
        """Return the latest active membrane revision."""
        with self._lock:
            return self._active_rev()

    def peek_next_revision(self) -> int:
        """Return the next monotonic revision id to be allocated on commit."""
        with self._lock:
            return self._next_rev()

    def find_committed_batch(self, batch_key: str) -> CommitReceipt | None:
        """Lookup an already committed batch key for idempotent replay."""
        with self._lock:
            row = self._conn.execute(
                "SELECT sc.revision, mr.weights_json, mr.exact_signature_json, mr.cell_count, "
                "sc.payload_fingerprint "
                "FROM stack_commits sc JOIN membrane_revisions mr ON mr.revision = sc.revision "
                "WHERE sc.batch_key = ? AND sc.status = 'committed'",
                (batch_key,),
            ).fetchone()
            return None if row is None else self._receipt_from_row(batch_key, row, replay=True)

    def commit_batch(
        self,
        batch_key: str,
        expected_revision: int,
        allocated_revision: int,
        shard: ExactStackAccumulator,
        report: ReducedStackReport,
        weight_state: VoltageWeightState,
        decisions: Sequence[QuarantineDecision],
        payload_fingerprint: str | None = None,
        polarity_reversed: bool = False,
    ) -> CommitReceipt:
        """Atomically persist revision, stack shard, and fouling holds via BEGIN IMMEDIATE."""
        if not batch_key.strip():
            raise StoreError("batch_key must be non-empty")
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT sc.revision, sc.status, sc.payload_fingerprint, "
                    "mr.weights_json, mr.exact_signature_json, mr.cell_count "
                    "FROM stack_commits sc JOIN membrane_revisions mr ON mr.revision = sc.revision WHERE sc.batch_key = ?",
                    (batch_key,),
                ).fetchone()
                if existing is not None and existing["status"] == "committed":
                    stored_fp = existing["payload_fingerprint"]
                    if (
                        payload_fingerprint is not None
                        and stored_fp is not None
                        and str(stored_fp) != str(payload_fingerprint)
                    ):
                        raise BatchContentConflictError(
                            f"batch_key {batch_key!r} is already committed with different payload content",
                            batch_key=batch_key,
                            stored_fingerprint=str(stored_fp),
                            submitted_fingerprint=str(payload_fingerprint),
                        )
                    receipt = self._receipt_from_row(batch_key, existing, replay=True)
                    self._conn.execute("COMMIT")
                    return receipt

                active_rev = self._active_rev()
                if expected_revision != active_rev:
                    raise RevisionConflictError(f"expected revision {expected_revision} != active {active_rev}")
                expected_next = self._next_rev()
                if allocated_revision != expected_next:
                    raise RevisionConflictError(f"allocated revision {allocated_revision} != next {expected_next}")

                now_ms = int(time.time() * 1000)
                self._conn.execute(
                    "INSERT INTO membrane_revisions "
                    "(revision, batch_key, status, cell_count, exact_signature_json, weights_json, "
                    "reversal_count, polarity_reversed, created_ts_ms) "
                    "VALUES (?, ?, 'active', ?, ?, ?, ?, ?, ?)",
                    (allocated_revision, batch_key, report.cell_count, json.dumps(list(report.exact_signature)),
                     json.dumps(list(weight_state.weights)), weight_state.reversal_count,
                     1 if polarity_reversed else 0, now_ms),
                )
                self._conn.execute(
                    "INSERT OR REPLACE INTO stack_commits "
                    "(batch_key, revision, status, shard_json, report_json, created_ts_ms, payload_fingerprint) "
                    "VALUES (?, ?, 'committed', ?, ?, ?, ?)",
                    (batch_key, allocated_revision, serialize_accumulator(shard), json.dumps(report.to_dict()),
                     now_ms, payload_fingerprint),
                )
                quarantined: list[str] = []
                for dec in decisions:
                    if dec.status in ("quarantined", "attenuated"):
                        self._conn.execute(
                            "INSERT INTO fouling_holds (revision, stack_id, status, attenuation, reason, active) VALUES (?, ?, ?, ?, ?, 1)",
                            (allocated_revision, dec.stack_id, dec.status, dec.attenuation, dec.reason),
                        )
                        if dec.status == "quarantined":
                            quarantined.append(dec.stack_id)
                self._conn.execute("COMMIT")
                return CommitReceipt(
                    batch_key=batch_key,
                    revision=allocated_revision,
                    idempotent_replay=False,
                    cell_count=report.cell_count,
                    exact_signature=report.exact_signature,
                    weights=weight_state.weights,
                    quarantined_stacks=tuple(sorted(quarantined)),
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def load_committed_shard(self, batch_key: str) -> ExactStackAccumulator:
        """Load the stored exact rational shard for an active committed batch key."""
        with self._lock:
            row = self._conn.execute(
                "SELECT status, shard_json FROM stack_commits WHERE batch_key = ?", (batch_key,)
            ).fetchone()
            if row is None or row["status"] != "committed":
                raise StoreError(f"no active committed shard for batch_key={batch_key}")
            return deserialize_accumulator(str(row["shard_json"]))

    def retract_commit(
        self,
        batch_key: str,
        reason: str = "late_shard_retraction",
        updated_report: ReducedStackReport | None = None,
        weight_state: VoltageWeightState | None = None,
        allocated_revision: int | None = None,
    ) -> RetractionReceipt:
        """Mark an active batch commit retracted and return its exact shard delta."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT revision, status, shard_json FROM stack_commits WHERE batch_key = ?", (batch_key,)
                ).fetchone()
                if row is None or row["status"] != "committed":
                    raise StoreError(f"batch_key {batch_key} cannot be retracted")
                retracted_shard = deserialize_accumulator(str(row["shard_json"]))
                orig_rev = int(row["revision"])
                retract_rev = self._next_rev()
                if allocated_revision is not None and int(allocated_revision) != retract_rev:
                    raise RevisionConflictError(
                        f"allocated retraction revision {allocated_revision} != next {retract_rev}"
                    )
                self._conn.execute("UPDATE stack_commits SET status = 'retracted' WHERE batch_key = ?", (batch_key,))
                self._conn.execute("UPDATE fouling_holds SET active = 0 WHERE revision = ?", (orig_rev,))
                sig = list(updated_report.exact_signature if updated_report else ExactStackAccumulator().exact_key())
                wts = list(weight_state.weights if weight_state else (0.5, 0.3, 0.2))
                rev_cnt = weight_state.reversal_count if weight_state else 0
                cell_cnt = updated_report.cell_count if updated_report else 0
                self._conn.execute(
                    "INSERT INTO membrane_revisions "
                    "(revision, batch_key, status, cell_count, exact_signature_json, weights_json, "
                    "reversal_count, polarity_reversed, created_ts_ms) "
                    "VALUES (?, ?, 'active', ?, ?, ?, ?, 0, ?)",
                    (retract_rev, f"retract:{batch_key}", cell_cnt, json.dumps(sig), json.dumps(wts),
                     rev_cnt, int(time.time() * 1000)),
                )
                self._conn.execute("COMMIT")
                return RetractionReceipt(batch_key, orig_rev, retract_rev, retracted_shard, reason)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def list_commit_replay_entries(
        self,
        exclude_batch_key: str | None = None,
    ) -> tuple[CommitReplayEntry, ...]:
        """List still-committed batches in revision order for exact state replay.

        Each entry carries the losslessly serialized per-batch rational shard and
        the persisted polarity flag so a retraction can rebuild statistics,
        gradients, and the reversal decay rhythm without re-ingesting raw cells.
        """
        with self._lock:
            if exclude_batch_key is None:
                rows = self._conn.execute(
                    "SELECT sc.batch_key, sc.revision, sc.shard_json, "
                    "COALESCE(mr.polarity_reversed, 0) AS polarity_reversed "
                    "FROM stack_commits sc JOIN membrane_revisions mr ON mr.revision = sc.revision "
                    "WHERE sc.status = 'committed' ORDER BY sc.revision"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT sc.batch_key, sc.revision, sc.shard_json, "
                    "COALESCE(mr.polarity_reversed, 0) AS polarity_reversed "
                    "FROM stack_commits sc JOIN membrane_revisions mr ON mr.revision = sc.revision "
                    "WHERE sc.status = 'committed' AND sc.batch_key <> ? ORDER BY sc.revision",
                    (exclude_batch_key,),
                ).fetchall()
            return tuple(
                CommitReplayEntry(
                    batch_key=str(r["batch_key"]),
                    revision=int(r["revision"]),
                    shard=deserialize_accumulator(str(r["shard_json"])),
                    polarity_reversed=int(r["polarity_reversed"]) == 1,
                )
                for r in rows
            )

    def list_fouling_rows_for_revisions(
        self,
        revisions: Sequence[int],
    ) -> tuple[dict[str, object], ...]:
        """Return persisted fouling decision rows for the given timeline revisions."""
        rev_list = [int(r) for r in revisions]
        if not rev_list:
            return ()
        placeholders = ",".join("?" for _ in rev_list)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT revision, stack_id, status, attenuation, reason, active "
                f"FROM fouling_holds WHERE revision IN ({placeholders}) ORDER BY revision, id",
                rev_list,
            ).fetchall()
            return tuple(
                {
                    "revision": int(r["revision"]),
                    "stack_id": str(r["stack_id"]),
                    "status": str(r["status"]),
                    "attenuation": float(r["attenuation"]),
                    "reason": str(r["reason"]),
                    "active": int(r["active"]),
                }
                for r in rows
            )

    def rollback_to_revision(self, target_revision: int) -> RollbackReceipt:
        """Roll back ledger to target_revision and deactivate superseded commits/holds."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                target = self._conn.execute(
                    "SELECT weights_json FROM membrane_revisions WHERE revision = ? AND status = 'active'",
                    (target_revision,),
                ).fetchone()
                if target is None:
                    raise StoreError(f"cannot rollback to unknown/inactive revision {target_revision}")
                prev_rev = self._active_rev()
                if target_revision > prev_rev:
                    raise StoreError(f"target revision {target_revision} exceeds active {prev_rev}")
                iso_commits = int(self._conn.execute(
                    "UPDATE stack_commits SET status = 'rolled_back' WHERE revision > ? AND status = 'committed'",
                    (target_revision,),
                ).rowcount)
                iso_holds = int(self._conn.execute(
                    "UPDATE fouling_holds SET active = 0 WHERE revision > ? AND active = 1",
                    (target_revision,),
                ).rowcount)
                self._conn.execute(
                    "UPDATE membrane_revisions SET status = 'rolled_back' WHERE revision > ? AND status = 'active'",
                    (target_revision,),
                )
                self._conn.execute("COMMIT")
                return RollbackReceipt(prev_rev, target_revision, iso_commits, iso_holds, _parse_weights(str(target["weights_json"])))
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def snapshot_ledger(self) -> LedgerStateSnapshot:
        """Read consistent view of active revisions, commits, and fouling holds."""
        with self._lock:
            active_rev = self._active_rev()
            commit_cnt = int(self._conn.execute("SELECT COUNT(*) FROM stack_commits WHERE status = 'committed'").fetchone()[0])
            holds = self._conn.execute(
                "SELECT revision, stack_id, status, attenuation, reason FROM fouling_holds WHERE active = 1 ORDER BY revision, stack_id"
            ).fetchall()
            revs = self._conn.execute(
                "SELECT revision, batch_key, status, cell_count, weights_json, reversal_count FROM membrane_revisions ORDER BY revision"
            ).fetchall()
            return LedgerStateSnapshot(
                active_revision=active_rev,
                total_active_commits=commit_cnt,
                active_holds=tuple(dict(r) for r in holds),
                revisions=tuple(
                    {
                        "revision": int(r["revision"]),
                        "batch_key": str(r["batch_key"]),
                        "status": str(r["status"]),
                        "cell_count": int(r["cell_count"]),
                        "weights": json.loads(r["weights_json"]),
                        "reversal_count": int(r["reversal_count"]),
                    }
                    for r in revs
                ),
            )
