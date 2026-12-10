# Operations & Verification Guide

## 1. CLI Diagnostics

The `boron_electrodialysis.cli` entry point exposes four subcommands:

- `demo`: Loads `sample_data/brine_stack_east.json` and `sample_data/brine_stack_west.json`, commits both cycles with microbatch splitting, quarantines the fouled west stack (`STACK-W03`), drops future/wash/padded cells, and emits structured JSON.
- `bench --items N --batches B`: Benchmarks end-to-end ingestion, alignment, quarantine, exact rational reduction, gradient updates, and SQLite WAL commits, reporting `throughput_cells_per_sec`, `p95_ms`, and `peak_memory_kb`.
- `fault-replay`: Executes eight permutation/chunking/sharding/padding schedules, verifies stale revision blocking, idempotent replay, exact retraction parity, multi-module rollback isolation, and runs the `tracemalloc` linear-memory probe.
- `serve --host 0.0.0.0 --port 8080 --db /path/to/ledger.sqlite3`: Starts the standard-library `ThreadingHTTPServer`.

## 2. Numerical Guarantees Checklist

- **Causal window isolation**: Readings with `sample_ts_ms > window_cutoff_ms` or `sample_ts_ms < window_start_ms` never enter alignment or shard reduction.
- **Mask isolation**: Readings with `acid_wash=true`, `is_padding=true`, or `active_mask=false` contribute zero weight and zero count.
- **Offset stability**: Centered variance anchors on the sorted minimum value so large baseline salinity offsets preserve full precision.
- **Exact rational merge and retraction**: Fixed-lattice `Fraction` quantization guarantees identical rational signatures under any batch size, shard topology, or ordering, and exact zero-drift recovery after retraction.
- **Revision fencing**: Optimistic concurrency via `expected_revision` and monotonic revision checks prevent stale updates from mutating weights or quarantine holds.

## 3. Troubleshooting Common Faults

- **409 Conflict on commit**: Fetch `GET /api/v1/stacks/revisions`, read `ledger.active_revision`, and retry with updated `expected_revision` (or reuse the same `batch_key` for safe idempotent retries).
- **409 "already committed with different brine data" on re-upload with the original batch number**: the key is bound to a canonical payload fingerprint. A corrected value re-upload under the same key is deliberately rejected (it was previously silently dropped and produced contradictory receipts). Confirm the correction, then call `POST /api/v1/stacks/retract` for the original key and re-submit the corrected cycle; an identical retry of the original payload still returns `200 idempotent_replay: true` and never double-posts.
- **Quarantined stack false positive**: Inspect `fouling.decisions` in the commit response to compare `mean_resistance_ohm_cm2` and `robust_zscore` against `FoulingPolicy` thresholds.
- **Recovery after bad cycle**: Invoke `POST /api/v1/stacks/retract` to remove one isolated faulty batch key, or `POST /api/v1/stacks/rollback` to restore an earlier known-good revision across all accumulators. Retraction rebuilds the desalination report, calibrated weights (replaying the correct polarity-reversal rhythm), and quarantine hold orders from the surviving exact shards; the retract response's `rebuild` block reports how many batches/cells were replayed and `active_holds` lists the isolation orders remaining. After retraction, `GET /api/v1/stacks/revisions` shows one coherent active revision across `ledger`, `report`, and `weights`.
- **Retraction latency at scale**: the correction path replays per-batch rational shard aggregates rather than raw cells, so cost grows with the number of committed cycles, not the number of telemetry rows; the `bench` subcommand confirms commit throughput/P95/peak memory remain at the clean baseline.
