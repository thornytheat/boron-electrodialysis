# Electrodialysis Boron Extraction & Desalination Calibration Design

## 1. Problem Context

In high-salinity salt-lake brine electrodialysis, dozens of ion-exchange membrane stacks report per-cell boron concentration, feed/diluate salinity, limiting current density, applied current, stack voltage, conductivity, and membrane resistance across asynchronous telemetry collectors. Downstream calibration of desalination efficiency weights faces five recurring numerical and state-consistency hazards:

- Future telemetry timestamps arriving early across collector clocks and leaking into an active cycle window.
- Acid-wash flush rows, disabled membrane slots, and zero-padded fixed-width records distorting cell counts, dispersion statistics, or weight updates.
- Large baseline salinity offsets causing floating-point cancellation when computing centered variance, or constant-reading cycles dividing by zero.
- Floating-point non-associativity causing single-item, microbatch, full-batch, reversed, shuffled, and sharded runs to diverge, and causing floating-point residual drift after late-shard retraction.
- Stale concurrent writers or rolled-back revisions leaving residual gradients or fouling holds inside downstream accumulators.

## 2. Layered DAG Architecture

All seven business modules live under `src/boron_electrodialysis/` with strict acyclic dependencies and public facade boundaries (`__init__.py`, `contracts.py`, `service.py`):

- Layer 0: `brine_cell_ingest` — causal cycle-window fencing (`window_start_ms <= sample_ts_ms <= window_cutoff_ms`), mask/padding/acid-wash exclusion, sentinel validation, deduplication, and canonical `(stack_id, cell_id, sample_ts_ms)` ordering.
- Layer 1: `ion_flux_align` — shifted centered dispersion scaling anchored to the invariant minimum of each active channel, zero-spread and empty-stack protection, and max-shifted exponential polarization weighting.
- Layer 2: `stack_shard_merge` — exact rational (`fractions.Fraction`) fixed-lattice quantization reducer guaranteeing exact associative/commutative merging across arbitrary partition schedules and exact subtraction on retraction.
- Layer 2: `fouling_quarantine` — robust median/MAD membrane resistance outlier detection, smooth attenuation vs. hard quarantine holds, max-shifted extreme conductivity score normalization, and strict revision gating.
- Layer 3: `voltage_accum` — exact additive microbatch gradient staging, Euclidean L2 norm clipping, polarity-reversal exponential learning-rate decay, and revision snapshot rollback.
- Layer 4: `membrane_wal_store` — SQLite WAL checkpoint ledger managing `membrane_revisions`, `stack_commits`, and `fouling_holds` with `BEGIN IMMEDIATE` optimistic concurrency, idempotent batch keys, retraction, and rollback.
- Layer 5: `desalt_verifier` — automated multi-schedule invariance suite, fault-replay suite, and `tracemalloc` bounded linear-memory probe.

## 3. Rollback & Retraction Consistency

When a commit fails mid-flight or an operator issues a rollback to `target_revision`, `ElectrodialysisPipeline` executes an atomic rollback across the SQLite WAL store (`membrane_wal_store`) and all three stateful downstream modules (`stack_shard_merge`, `fouling_quarantine`, and `voltage_accum`). Any staged microbatch gradients, newer fouling holds, and newer shard accumulations are discarded, restoring exact bit-level state at `target_revision`.

When a previously committed late or anomalous shard must be retracted without rolling back later healthy commits, the pipeline does **not** rely on subtracting the single shard and leaving the downstream accumulators at their old incremental state. The retraction performs an **exact aggregate replay** of every surviving `stack_commits` row in revision order:

1. `stack_shard_merge` rebuilds its rational accumulator and per-revision snapshots from the losslessly serialized per-batch shards (exact `Fraction` addition; the retracted shard is simply absent).
2. `voltage_accum` replays each surviving shard through the same microbatch-equal gradient step with the persisted `polarity_reversed` flag. Because the gradient is linear in the shard's exact sums and the microbatch parity proof guarantees one combined-shard step equals the chunked staging path, the rebuilt weights are bit-identical to a pipeline that never saw the bad batch. This also reconstructs the correct polarity-decay rhythm: a retracted reversal no longer decays the learning rate of later healthy cycles.
3. `fouling_quarantine` rebuilds its merged hard-hold map and revision history from the surviving revisions' persisted `fouling_holds` rows, applying the same quarantine/attenuation merge rule as live evaluation.
4. The WAL transition marks the key `retracted`, deactivates that revision's holds, and inserts the retraction marker revision carrying the rebuilt signature and weights; the marker revision id equals the in-memory terminal revision, so receipt, ledger, report, and weights never disagree.

This is the system's accuracy-vs-latency adjudication: a full raw recompute would re-run ingestion, alignment, and robust fouling statistics over the entire cell stream and require retaining raw payloads, whereas the replay touches only pre-aggregated exact shards (O(number of committed batches) rational operations plus ledger rows) and keeps the massive-batch throughput and peak-memory profile of the normal commit path. The direct `StackShardMergeService.apply_retraction` exact subtraction primitive remains available for the standalone verifier and single-shard cases.

## 4. Phase-2 Extension Opportunities

1. **Multi-stage brine temperature compensation**: Extend `FluxAlignmentConfig` and `IonFluxAlignService` to incorporate Arrhenius viscosity/conductivity corrections across brine temperature profiles.
2. **Persistent snapshot hydration on cold start**: Replay active `stack_commits` and `fouling_holds` from `membrane_wal_store` during `ElectrodialysisPipeline.__init__` so restarted processes reconstruct in-memory accumulators automatically.
3. **Adaptive polarity-reversal scheduling**: Derive recommended reversal intervals from multi-revision fouling resistance slopes persisted in `fouling_holds`.
