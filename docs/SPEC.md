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
- `200 OK` with `idempotent_replay: true` if `batch_key` was already committed.
- `400 Bad Request` for malformed JSON or missing required fields.
- `409 Conflict` for optimistic concurrency mismatch or stale membrane revision.

### `POST /api/v1/stacks/retract`
Request JSON: `{"batch_key": "cycle-2026-001", "reason": "late_sensor_fault"}`.
Returns `200 OK` with `retraction`, updated `report`, and `weights`, or `409 Conflict` if the key is missing or already retracted.

### `POST /api/v1/stacks/rollback`
Request JSON: `{"target_revision": 1}`.
Returns `200 OK` with `rollback`, restored `report`, restored `weights`, and `active_holds`, or `409 Conflict` if `target_revision` is unknown or inactive.

## 3. SQLite WAL Schema

- `membrane_revisions(revision PK, batch_key, status, cell_count, exact_signature_json, weights_json, reversal_count, created_ts_ms)`
- `stack_commits(batch_key PK, revision, status, shard_json, report_json, created_ts_ms)`
- `fouling_holds(id PK, revision, stack_id, status, attenuation, reason, active)`

All write transitions execute inside explicit `BEGIN IMMEDIATE ... COMMIT` transactions with WAL journaling enabled for file-backed databases.

## 4. Future Schema Extensions

- Optional `brine_temperature_c` column on telemetry records for seasonal viscosity compensation.
- Compact binary shard digest export endpoint for cross-plant checkpoint reconciliation.
