"""Command-line entry point for demo, bench, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Sequence

from boron_electrodialysis.desalt_verifier import DesaltVerifierService, generate_synthetic_readings
from boron_electrodialysis.http_api import create_http_server
from boron_electrodialysis.pipeline import ElectrodialysisPipeline


def _locate_sample_dir() -> Path:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "sample_data"
        if candidate.is_dir():
            return candidate
    return Path.cwd() / "sample_data"


def run_demo_command() -> dict[str, object]:
    """Execute end-to-end calibration across east and west brine stack samples."""
    sample_dir = _locate_sample_dir()
    east_path, west_path = sample_dir / "brine_stack_east.json", sample_dir / "brine_stack_west.json"
    pipeline = ElectrodialysisPipeline(db_path=":memory:")
    try:
        if east_path.is_file() and west_path.is_file():
            east_data = json.loads(east_path.read_text(encoding="utf-8"))
            west_data = json.loads(west_path.read_text(encoding="utf-8"))
        else:
            synth = [item.to_dict() for item in generate_synthetic_readings(12)]
            east_data = {"window_start_ms": 1_733_700_000_000, "window_cutoff_ms": 1_733_700_600_000, "polarity_reversed": False, "records": synth[:6]}
            west_data = {"window_start_ms": 1_733_700_000_000, "window_cutoff_ms": 1_733_700_600_000, "polarity_reversed": True, "records": synth[6:]}
        east_res = pipeline.commit_stack_batch(
            "demo-east-cycle-1", east_data["records"], int(east_data["window_start_ms"]),
            int(east_data["window_cutoff_ms"]), polarity_reversed=bool(east_data.get("polarity_reversed", False)), micro_chunk_size=2,
        )
        west_res = pipeline.commit_stack_batch(
            "demo-west-cycle-2", west_data["records"], int(west_data["window_start_ms"]),
            int(west_data["window_cutoff_ms"]), polarity_reversed=bool(west_data.get("polarity_reversed", True)), micro_chunk_size=2,
        )
        return {"command": "demo", "east_commit": east_res, "west_commit": west_res, "ledger_state": pipeline.get_revisions_state()}
    finally:
        pipeline.close()


def run_bench_command(items: int = 240, batches: int = 6) -> dict[str, object]:
    """Benchmark throughput, p95 latency, and peak memory across synthetic cycles."""
    if items <= 0 or batches <= 0:
        raise ValueError("items and batches must be positive integers")
    per_batch = max(1, items // batches)
    latencies_ms: list[float] = []
    total_cells = 0
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    pipeline = ElectrodialysisPipeline(db_path=":memory:")
    t0_all = time.perf_counter()
    try:
        for b_idx in range(batches):
            base_ts = 1_733_700_000_000 + (b_idx * 1_000_000)
            payload = [r.to_dict() for r in generate_synthetic_readings(per_batch, base_ts_ms=base_ts, seed=9804 + b_idx)]
            t_start = time.perf_counter()
            pipeline.commit_stack_batch(
                f"bench-cycle-{b_idx:03d}", payload, base_ts, base_ts + (per_batch * 1000) + 1000,
                polarity_reversed=(b_idx % 2 == 1), micro_chunk_size=max(1, per_batch // 4),
            )
            latencies_ms.append((time.perf_counter() - t_start) * 1000.0)
            total_cells += per_batch
    finally:
        pipeline.close()
    elapsed_sec = max(1e-9, time.perf_counter() - t0_all)
    _, peak_bytes = tracemalloc.get_traced_memory()
    if not was_tracing:
        tracemalloc.stop()
    ordered_lat = sorted(latencies_ms)
    p95_idx = min(len(ordered_lat) - 1, int(0.95 * (len(ordered_lat) - 1)))
    return {
        "command": "bench",
        "items": items,
        "batches": batches,
        "total_cells": total_cells,
        "elapsed_ms": round(elapsed_sec * 1000.0, 3),
        "throughput_cells_per_sec": round(total_cells / elapsed_sec, 2),
        "p95_ms": round(ordered_lat[p95_idx], 3),
        "peak_memory_kb": round(peak_bytes / 1024.0, 2),
    }


def run_fault_replay_command() -> dict[str, object]:
    """Run multi-schedule parity, stale/retraction fault replay, and memory probe."""
    verifier = DesaltVerifierService()
    faults = verifier.run_fault_replay_suite()
    mem_probe = verifier.probe_linear_memory(small_n=100, large_n=400)
    return {
        "command": "fault-replay",
        "all_passed": faults.all_passed and mem_probe.is_linear_bounded,
        "fault_replay": faults.to_dict(),
        "memory_probe": mem_probe.to_dict(),
    }


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser with demo, bench, fault-replay, and serve."""
    parser = argparse.ArgumentParser(prog="boron-electrodialysis", description="Electrodialysis brine boron calibration CLI")
    sub = parser.add_subparsers(dest="subcommand", required=True)
    sub.add_parser("demo", help="Run sample east/west brine stack calibration demo")
    bench_p = sub.add_parser("bench", help="Benchmark throughput and peak memory")
    bench_p.add_argument("--items", type=int, default=240, help="Total synthetic cells")
    bench_p.add_argument("--batches", type=int, default=6, help="Number of cycles")
    sub.add_parser("fault-replay", help="Run schedule parity, retraction/rollback fault replay, and memory probe")
    serve_p = sub.add_parser("serve", help="Start stdlib ThreadingHTTPServer")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=8080, help="Bind TCP port")
    serve_p.add_argument("--db", default=os.environ.get("BORON_ED_DB_PATH", ":memory:"), help="SQLite ledger path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit status."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    if args.subcommand == "demo":
        print(json.dumps(run_demo_command(), indent=2, sort_keys=True))
        return 0
    if args.subcommand == "bench":
        print(json.dumps(run_bench_command(items=args.items, batches=args.batches), indent=2, sort_keys=True))
        return 0
    if args.subcommand == "fault-replay":
        report = run_fault_replay_command()
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["all_passed"] else 1
    if args.subcommand == "serve":
        pipeline = ElectrodialysisPipeline(db_path=args.db)
        server = create_http_server(pipeline, host=args.host, port=args.port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
