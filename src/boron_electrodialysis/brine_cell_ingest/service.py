"""Causal window fencing, mask exclusion, and canonical sorting for brine cells."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, Mapping

from .contracts import (
    BrineCellReading,
    CellRejection,
    IngestSummary,
    IngestWindowPolicy,
)

_NUMERIC_FIELDS = (
    "boron_mg_l",
    "feed_salinity_g_l",
    "diluate_salinity_g_l",
    "limiting_current_a_m2",
    "applied_current_a_m2",
    "stack_voltage_v",
    "conductivity_ms_cm",
    "membrane_resistance_ohm_cm2",
)


def build_canonical_key(reading: BrineCellReading) -> tuple[str, str, int]:
    """Return canonical ordering key across membrane stacks and cells."""
    return (reading.stack_id, reading.cell_id, reading.sample_ts_ms)


def reading_from_mapping(payload: Mapping[str, object]) -> BrineCellReading:
    """Construct a strongly typed BrineCellReading from raw telemetry JSON."""
    return BrineCellReading(
        cell_id=str(payload["cell_id"]),
        stack_id=str(payload["stack_id"]),
        sample_ts_ms=int(payload["sample_ts_ms"]),
        boron_mg_l=float(payload["boron_mg_l"]),
        feed_salinity_g_l=float(payload["feed_salinity_g_l"]),
        diluate_salinity_g_l=float(payload["diluate_salinity_g_l"]),
        limiting_current_a_m2=float(payload["limiting_current_a_m2"]),
        applied_current_a_m2=float(payload["applied_current_a_m2"]),
        stack_voltage_v=float(payload["stack_voltage_v"]),
        conductivity_ms_cm=float(payload["conductivity_ms_cm"]),
        membrane_resistance_ohm_cm2=float(payload["membrane_resistance_ohm_cm2"]),
        active_mask=bool(payload.get("active_mask", True)),
        acid_wash=bool(payload.get("acid_wash", False)),
        is_padding=bool(payload.get("is_padding", False)),
    )


def compute_batch_fingerprint(records: Iterable[BrineCellReading]) -> str:
    """Compute order-independent SHA-256 digest over canonical active readings."""
    digest = hashlib.sha256()
    for item in sorted(records, key=build_canonical_key):
        row = [
            item.stack_id,
            item.cell_id,
            item.sample_ts_ms,
            round(item.boron_mg_l, 9),
            round(item.feed_salinity_g_l, 9),
            round(item.diluate_salinity_g_l, 9),
            round(item.limiting_current_a_m2, 9),
            round(item.applied_current_a_m2, 9),
            round(item.stack_voltage_v, 9),
            round(item.conductivity_ms_cm, 9),
            round(item.membrane_resistance_ohm_cm2, 9),
        ]
        digest.update(json.dumps(row, separators=(",", ":")).encode("utf-8") + b"\n")
    return digest.hexdigest()


def compute_submission_fingerprint(
    records_fingerprint: str,
    window_start_ms: int,
    window_cutoff_ms: int,
    polarity_reversed: bool,
) -> str:
    """Bind a canonical accepted-records digest to cycle window and polarity rhythm.

    The digest is independent of JSON key order, record ordering, and the
    ``expected_revision``/``micro_chunk_size`` scheduling controls: retries of
    the same corrected payload compare equal, while any changed brine value or
    cycle window produces a different fingerprint and must be rejected as a
    batch-key content conflict.
    """
    envelope = json.dumps(
        {
            "window_start_ms": int(window_start_ms),
            "window_cutoff_ms": int(window_cutoff_ms),
            "polarity_reversed": bool(polarity_reversed),
            "records_sha256": str(records_fingerprint),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(envelope.encode("utf-8")).hexdigest()


class BrineCellIngestService:
    """Filters, fences, deduplicates, and canonically orders membrane-pair rows."""

    def __init__(self, strict_positive_resistance: bool = True) -> None:
        self._strict_positive_resistance = strict_positive_resistance

    def _is_masked_out(self, reading: BrineCellReading) -> str | None:
        if reading.is_padding:
            return "padding_slot"
        if reading.acid_wash:
            return "acid_wash_cycle"
        if not reading.active_mask:
            return "inactive_mask"
        return None

    def _validate_numerics(self, reading: BrineCellReading, policy: IngestWindowPolicy) -> str | None:
        for field_name in _NUMERIC_FIELDS:
            value = getattr(reading, field_name)
            if not math.isfinite(value):
                return f"non_finite_{field_name}"
            if value <= policy.sentinel_floor:
                return f"sentinel_{field_name}"
        if reading.feed_salinity_g_l < policy.min_feed_salinity_g_l:
            return "non_positive_feed_salinity"
        if reading.diluate_salinity_g_l < 0.0:
            return "negative_diluate_salinity"
        if reading.limiting_current_a_m2 <= 0.0:
            return "non_positive_limiting_current"
        if self._strict_positive_resistance and reading.membrane_resistance_ohm_cm2 <= 0.0:
            return "non_positive_resistance"
        if reading.boron_mg_l < 0.0:
            return "negative_boron"
        return None

    def ingest_mappings(
        self,
        raw_records: Iterable[Mapping[str, object]],
        policy: IngestWindowPolicy,
    ) -> IngestSummary:
        """Parse dictionary payloads and apply causal and mask filtering."""
        return self.ingest_window([reading_from_mapping(item) for item in raw_records], policy)

    def ingest_window(
        self,
        readings: Iterable[BrineCellReading],
        policy: IngestWindowPolicy,
    ) -> IngestSummary:
        """Fence causal cycle window, exclude masked cells, and canonically sort."""
        rejections: list[CellRejection] = []
        accepted_map: dict[tuple[str, str, int], BrineCellReading] = {}
        accepted_list: list[BrineCellReading] = []
        future_dropped = expired_dropped = masked_dropped = invalid_dropped = duplicate_dropped = 0

        for reading in readings:
            mask_reason = self._is_masked_out(reading)
            if mask_reason is not None:
                masked_dropped += 1
                rejections.append(CellRejection(reading.cell_id, reading.stack_id, reading.sample_ts_ms, mask_reason))
                continue
            if reading.sample_ts_ms > policy.window_cutoff_ms:
                future_dropped += 1
                rejections.append(CellRejection(reading.cell_id, reading.stack_id, reading.sample_ts_ms, "future_timestamp_leak"))
                continue
            if reading.sample_ts_ms < policy.window_start_ms:
                expired_dropped += 1
                rejections.append(CellRejection(reading.cell_id, reading.stack_id, reading.sample_ts_ms, "expired_before_window"))
                continue
            numeric_error = self._validate_numerics(reading, policy)
            if numeric_error is not None:
                invalid_dropped += 1
                rejections.append(CellRejection(reading.cell_id, reading.stack_id, reading.sample_ts_ms, numeric_error))
                continue
            key = build_canonical_key(reading)
            if policy.allow_deduplication:
                if key in accepted_map:
                    duplicate_dropped += 1
                    rejections.append(CellRejection(reading.cell_id, reading.stack_id, reading.sample_ts_ms, "duplicate_canonical_key"))
                    continue
                accepted_map[key] = reading
            else:
                accepted_list.append(reading)

        ordered = (
            tuple(accepted_map[key] for key in sorted(accepted_map.keys()))
            if policy.allow_deduplication
            else tuple(sorted(accepted_list, key=build_canonical_key))
        )
        ordered_rej = tuple(sorted(rejections, key=lambda r: (r.stack_id, r.cell_id, r.sample_ts_ms, r.reason)))
        return IngestSummary(
            accepted=ordered,
            rejections=ordered_rej,
            future_dropped=future_dropped,
            expired_dropped=expired_dropped,
            masked_dropped=masked_dropped,
            invalid_dropped=invalid_dropped,
            duplicate_dropped=duplicate_dropped,
            fingerprint=compute_batch_fingerprint(ordered),
        )

    def partition_by_stack(self, readings: Iterable[BrineCellReading]) -> dict[str, tuple[BrineCellReading, ...]]:
        """Group canonical readings deterministically by membrane stack_id."""
        buckets: dict[str, list[BrineCellReading]] = {}
        for reading in readings:
            buckets.setdefault(reading.stack_id, []).append(reading)
        return {sid: tuple(sorted(items, key=build_canonical_key)) for sid, items in sorted(buckets.items())}
