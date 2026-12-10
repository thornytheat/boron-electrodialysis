"""Unit tests for HTTP routing, ThreadingHTTPServer smoke, and CLI subcommands."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import threading
import unittest
from urllib.request import urlopen

from boron_electrodialysis.cli import main as cli_main
from boron_electrodialysis.desalt_verifier import generate_synthetic_readings
from boron_electrodialysis.http_api import ElectrodialysisRouter, create_http_server
from boron_electrodialysis.pipeline import ElectrodialysisPipeline


def _payload(batch_key: str, seed: int = 9804, expected_rev: int | None = None) -> bytes:
    base_ts = 1_733_700_000_000
    rows = [r.to_dict() for r in generate_synthetic_readings(6, base_ts_ms=base_ts, seed=seed)]
    body: dict[str, object] = {
        "batch_key": batch_key,
        "window_start_ms": base_ts,
        "window_cutoff_ms": base_ts + 20_000,
        "micro_chunk_size": 2,
        "records": rows,
    }
    if expected_rev is not None:
        body["expected_revision"] = expected_rev
    return json.dumps(body).encode("utf-8")


class TestApiAndCli(unittest.TestCase):
    """Tests covering HTTP dispatcher, ephemeral server smoke, and CLI outputs."""

    def test_router_healthz_routes_and_not_found(self) -> None:
        pipeline = ElectrodialysisPipeline(":memory:")
        try:
            router = ElectrodialysisRouter(pipeline)
            code, health = router.dispatch("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")

            code_r, routes = router.dispatch("GET", "/routes")
            self.assertEqual(code_r, 200)
            paths = {item["path"] for item in routes["routes"]}
            self.assertIn("/api/v1/stacks/commit", paths)
            self.assertIn("/api/v1/stacks/rollback", paths)
            self.assertIn("/api/v1/stacks/retract", paths)

            code_404, _ = router.dispatch("GET", "/unknown")
            self.assertEqual(code_404, 404)
        finally:
            pipeline.close()

    def test_router_commit_idempotency_conflict_and_revisions(self) -> None:
        pipeline = ElectrodialysisPipeline(":memory:")
        try:
            router = ElectrodialysisRouter(pipeline)
            code1, res1 = router.dispatch(
                "POST", "/api/v1/stacks/commit", _payload("api-key-1", seed=10, expected_rev=0)
            )
            self.assertEqual(code1, 201)
            self.assertFalse(res1["idempotent_replay"])

            code_dup, res_dup = router.dispatch(
                "POST", "/api/v1/stacks/commit", _payload("api-key-1", seed=10, expected_rev=0)
            )
            self.assertEqual(code_dup, 200)
            self.assertTrue(res_dup["idempotent_replay"])

            code_conflict, _ = router.dispatch(
                "POST", "/api/v1/stacks/commit", _payload("api-key-2", seed=11, expected_rev=0)
            )
            self.assertEqual(code_conflict, 409)

            code_rev, state = router.dispatch("GET", "/api/v1/stacks/revisions")
            self.assertEqual(code_rev, 200)
            self.assertEqual(state["ledger"]["active_revision"], 1)
        finally:
            pipeline.close()

    def test_router_retract_and_rollback_isolate_pipeline_accumulators(self) -> None:
        pipeline = ElectrodialysisPipeline(":memory:")
        try:
            router = ElectrodialysisRouter(pipeline)
            _, r1 = router.dispatch(
                "POST", "/api/v1/stacks/commit", _payload("api-rb-1", seed=20, expected_rev=0)
            )
            _, r2 = router.dispatch(
                "POST", "/api/v1/stacks/commit", _payload("api-rb-2", seed=21, expected_rev=1)
            )
            self.assertEqual(r2["receipt"]["revision"], 2)

            code_ret, ret_res = router.dispatch(
                "POST",
                "/api/v1/stacks/retract",
                json.dumps({"batch_key": "api-rb-2", "reason": "sensor_drift"}).encode("utf-8"),
            )
            self.assertEqual(code_ret, 200)
            self.assertEqual(
                ret_res["report"]["exact_signature"],
                r1["report"]["exact_signature"],
            )

            code_rb, rb_res = router.dispatch(
                "POST",
                "/api/v1/stacks/rollback",
                json.dumps({"target_revision": 1}).encode("utf-8"),
            )
            self.assertEqual(code_rb, 200)
            self.assertEqual(rb_res["rollback"]["target_revision"], 1)
            self.assertEqual(rb_res["weights"]["weights"], r1["voltage_step"]["updated_weights"])
        finally:
            pipeline.close()

    def test_router_bad_json_returns_400(self) -> None:
        pipeline = ElectrodialysisPipeline(":memory:")
        try:
            router = ElectrodialysisRouter(pipeline)
            code, err = router.dispatch("POST", "/api/v1/stacks/commit", b"{bad-json")
            self.assertEqual(code, 400)
            self.assertIn("error", err)
        finally:
            pipeline.close()

    def test_ephemeral_http_server_smoke(self) -> None:
        pipeline = ElectrodialysisPipeline(":memory:")
        server = create_http_server(pipeline, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            pipeline.close()

    def test_cli_demo_and_bench_valid_json(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_out = json.loads(buf_demo.getvalue())
        self.assertEqual(demo_out["command"], "demo")
        self.assertEqual(demo_out["ledger_state"]["ledger"]["active_revision"], 2)

        buf_bench = io.StringIO()
        with redirect_stdout(buf_bench):
            rc_bench = cli_main(["bench", "--items", "60", "--batches", "3"])
        self.assertEqual(rc_bench, 0)
        bench_out = json.loads(buf_bench.getvalue())
        self.assertEqual(bench_out["total_cells"], 60)
        self.assertGreater(bench_out["throughput_cells_per_sec"], 0.0)
        self.assertGreaterEqual(bench_out["peak_memory_kb"], 0.0)

    def test_cli_fault_replay_exits_zero(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["fault-replay"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out["all_passed"])


if __name__ == "__main__":
    unittest.main()
