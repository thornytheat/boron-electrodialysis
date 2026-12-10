# API, Data Contracts, and Storage Specification

## 1. Telemetry Input Record Contract

Each element of `records` submitted to `POST /api/v1/stacks/commit` or `BrineCellIngestService.ingest_mappings` must provide:

| Field | Type | Description |
| --- | --- | --- |
| `cell_id` | `string` | Unique membrane-pair cell identifier |
| `stack_id` | `string` | Electrodialysis membrane stack identifier |
| `sample_ts_ms` | `integer` | Measurement epoch timestamp in milliseconds |
| `boron_mg_l` | `float` | Brine boron concentration (mg/L, >= 0) |
| `feed_salinity_g_l` | `float` | Feed brine salinity (g/L, > 0) |
| `diluate_salinity_g_l` | `float` | Diluate outlet salinity (g/L, >= 0) |
| `limiting_current_a_m2` | `float` | Limiting current density (A/m^2, > 0) |
| `applied_current_a_m2` | `float` | Applied operating current density (A/m^2) |
| `stack_voltage_v` | `float` | Measured membrane stack voltage (V) |
| `conductivity_ms_cm` | `float` | Brine electrical conductivity (mS/cm) |
| `membrane_resistance_ohm_cm2` | `float` | Effective membrane area resistance (Ohm*cm^2, > 0) |
| `active_mask` | `bool` | Optional (default `true`); `false` excludes cell |
| `acid_wash` | `bool` | Optional (default `false`); `true` excludes wash cycle |
| `is_padding` | `bool` | Optional (default `false`); `true` excludes padding slot |

## 2. HTTP Endpoints

### `GET /healthz`
Returns `200 OK` with `{"status": "ok", "active_revision": <int>}`.

### `GET /routes`
Returns `200 OK` with the catalog of registered HTTP endpoints.

### `GET /api/v1/stacks/revisions`
Returns `200 OK` with:
- `ledger`: active revision, active commit count, active fouling holds, and revision log.
- `report`: current reduced exact rational signature and desalination/boron metrics.
- `weights`: current calibrated 3-element weight vector and effective learning rate.

### `POST /api/v1/stacks/commit`
Request JSON:
```json
{
  "batch_key": "cycle-2026-001",
  "window_start_ms": 1733700000000,
  "window_cutoff_ms": 1733700600000,
  "expected_revision": 0,
  "polarity_reversed": false,
  "micro_chunk_size": 2,
  "records": []
}
```
Responses:
- `201 Created` on fresh commit with `receipt`, `ingest`, `alignment`, `fouling`, `report`, `voltage_step`, and `predicted_score`.
- `200 OK` with `idempotent_replay: true` if `batch_key` was already committed **and the canonical payload fingerprint matches**. The original receipt (including its revision and stored fingerprint) is returned and no revision, shard, gradient, or hold is written again.
- `400 Bad Request` for malformed JSON or missing required fields.
- `409 Conflict` for optimistic concurrency mismatch or stale membrane revision.
- `409 Conflict` with an `error` message starting `batch_key ... is already committed with different brine data` when the same `batch_key` is reused with changed record values/window/polarity (a corrected re-upload under the original batch number). The failed request leaves the ledger revision, active commits, report, weights, and holds untouched. The operator must first call `/api/v1/stacks/retract` for the anomalous key and then submit the corrected cycle (the same key may be reused after retraction).

The submission fingerprint is an order-independent SHA-256 envelope over the canonical accepted-readings digest produced by `BrineCellIngestService.compute_batch_fingerprint`, the cycle window bounds, and `polarity_reversed`. `expected_revision` and `micro_chunk_size` are scheduling controls and are intentionally excluded: a retry carrying a stale `expected_revision` or a different chunk size still replays the identical content safely.

### `POST /api/v1/stacks/retract`
Request JSON: `{"batch_key": "cycle-2026-001", "reason": "late_sensor_fault"}`.
Returns `200 OK` with `retraction`, rebuilt `report`, rebuilt `weights`, `active_holds` (stack ids remaining after the correction), and a `rebuild` diagnostics block (`strategy: "exact_shard_replay"`, `replayed_batches`, `replayed_cells`, `terminal_revision`), or `409 Conflict` if the key is missing or already retracted.

Retraction is a synchronized correction across all stateful views: the WAL marks the key `retracted` and deactivates that revision's `fouling_holds`; the shard reducer, calibration weight accumulator (including the polarity-reversal learning-rate rhythm), and quarantine hold map are rebuilt by replaying the surviving committed exact shards in revision order with their persisted `polarity_reversed` flags. The retraction marker revision therefore carries the same corrected signature and weights as the live report/weights, and the system returns to the clean baseline of the surviving cycles.

### `POST /api/v1/stacks/rollback`
Request JSON: `{"target_revision": 1}`.
Returns `200 OK` with `rollback`, restored `report`, restored `weights`, and `active_holds`, or `409 Conflict` if `target_revision` is unknown or inactive.

## 3. SQLite WAL Schema

- `membrane_revisions(revision PK, batch_key, status, cell_count, exact_signature_json, weights_json, reversal_count, polarity_reversed, created_ts_ms)` — `polarity_reversed` records the per-cycle electrode reversal flag used to reconstruct the decay rhythm during retraction replay.
- `stack_commits(batch_key PK, revision, status, shard_json, report_json, created_ts_ms, payload_fingerprint)` — `payload_fingerprint` binds the key to its canonical submission content so same-key changed-value re-uploads conflict while identical retries idempotently replay.
- `fouling_holds(id PK, revision, stack_id, status, attenuation, reason, active)`

Databases created by earlier snapshots are migrated in place with `ALTER TABLE ... ADD COLUMN` on open.

All write transitions execute inside explicit `BEGIN IMMEDIATE ... COMMIT` transactions with WAL journaling enabled for file-backed databases.

## 4. Future Schema Extensions

- Optional `brine_temperature_c` column on telemetry records for seasonal viscosity compensation.
- Compact binary shard digest export endpoint for cross-plant checkpoint reconciliation.
