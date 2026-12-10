"""Stdlib ThreadingHTTPServer API for electrodialysis stack calibration."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import urlsplit

from boron_electrodialysis.fouling_quarantine import StaleRevisionError
from boron_electrodialysis.membrane_wal_store import (
    RevisionConflictError,
    StoreError,
)
from boron_electrodialysis.pipeline import ElectrodialysisPipeline

ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service liveness probe"},
    {"method": "GET", "path": "/routes", "description": "List available HTTP endpoints"},
    {
        "method": "GET",
        "path": "/api/v1/stacks/revisions",
        "description": "Inspect active WAL revisions, report, and calibrated weights",
    },
    {
        "method": "POST",
        "path": "/api/v1/stacks/commit",
        "description": "Ingest, align, quarantine, merge, and commit a stack payload",
    },
    {
        "method": "POST",
        "path": "/api/v1/stacks/rollback",
        "description": "Roll back WAL ledger and isolate downstream accumulators",
    },
    {
        "method": "POST",
        "path": "/api/v1/stacks/retract",
        "description": "Retract a committed batch key via exact rational subtraction",
    },
)


class ElectrodialysisRouter:
    """Pure in-process HTTP request dispatcher backing ThreadingHTTPServer."""

    def __init__(self, pipeline: ElectrodialysisPipeline) -> None:
        self._pipeline = pipeline

    @property
    def pipeline(self) -> ElectrodialysisPipeline:
        """Return backing calibration pipeline."""
        return self._pipeline

    def _parse_json_body(self, raw_body: bytes) -> dict[str, Any]:
        if not raw_body:
            return {}
        try:
            parsed = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid JSON payload: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def dispatch(
        self,
        method: str,
        path: str,
        raw_body: bytes = b"",
    ) -> tuple[int, dict[str, object]]:
        """Dispatch an HTTP request and return (status_code, json_dict)."""
        route = urlsplit(path).path.rstrip("/") or "/"
        verb = method.upper()

        if verb == "GET" and route == "/healthz":
            return HTTPStatus.OK, {
                "status": "ok",
                "active_revision": self._pipeline.store.get_active_revision(),
            }

        if verb == "GET" and route == "/routes":
            return HTTPStatus.OK, {"routes": list(ROUTE_CATALOG)}

        if verb == "GET" and route == "/api/v1/stacks/revisions":
            return HTTPStatus.OK, self._pipeline.get_revisions_state()

        if verb == "POST" and route == "/api/v1/stacks/commit":
            try:
                payload = self._parse_json_body(raw_body)
                batch_key = str(payload["batch_key"])
                records = payload["records"]
                if not isinstance(records, list):
                    raise ValueError("records must be a JSON array")
                window_start_ms = int(payload["window_start_ms"])
                window_cutoff_ms = int(payload["window_cutoff_ms"])
                expected_rev = (
                    None
                    if payload.get("expected_revision") is None
                    else int(payload["expected_revision"])
                )
                polarity_reversed = bool(payload.get("polarity_reversed", False))
                micro_chunk = (
                    None
                    if payload.get("micro_chunk_size") is None
                    else int(payload["micro_chunk_size"])
                )
                result = self._pipeline.commit_stack_batch(
                    batch_key=batch_key,
                    raw_records=records,
                    window_start_ms=window_start_ms,
                    window_cutoff_ms=window_cutoff_ms,
                    expected_revision=expected_rev,
                    polarity_reversed=polarity_reversed,
                    micro_chunk_size=micro_chunk,
                )
                status = (
                    HTTPStatus.OK
                    if result.get("idempotent_replay")
                    else HTTPStatus.CREATED
                )
                return status, result
            except (KeyError, TypeError, ValueError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
            except (RevisionConflictError, StaleRevisionError, StoreError) as exc:
                return HTTPStatus.CONFLICT, {"error": str(exc)}

        if verb == "POST" and route == "/api/v1/stacks/rollback":
            try:
                payload = self._parse_json_body(raw_body)
                target_rev = int(payload["target_revision"])
                result = self._pipeline.rollback_revision(target_rev)
                return HTTPStatus.OK, result
            except (KeyError, TypeError, ValueError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
            except StoreError as exc:
                return HTTPStatus.CONFLICT, {"error": str(exc)}

        if verb == "POST" and route == "/api/v1/stacks/retract":
            try:
                payload = self._parse_json_body(raw_body)
                batch_key = str(payload["batch_key"])
                reason = str(payload.get("reason", "late_shard_retraction"))
                result = self._pipeline.retract_stack_batch(
                    batch_key=batch_key,
                    reason=reason,
                )
                return HTTPStatus.OK, result
            except (KeyError, TypeError, ValueError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
            except StoreError as exc:
                return HTTPStatus.CONFLICT, {"error": str(exc)}

        return HTTPStatus.NOT_FOUND, {
            "error": f"route not found: {verb} {route}",
        }


def create_http_server(
    pipeline: ElectrodialysisPipeline,
    host: str = "0.0.0.0",
    port: int = 8080,
) -> ThreadingHTTPServer:
    """Build a ThreadingHTTPServer bound to an ElectrodialysisRouter."""
    router = ElectrodialysisRouter(pipeline)

    class _Handler(BaseHTTPRequestHandler):
        def _write_json(self, status_code: int, payload: dict[str, object]) -> None:
            encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(int(status_code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            status, payload = router.dispatch("GET", self.path, b"")
            self._write_json(status, payload)

        def do_POST(self) -> None:  # noqa: N802
            content_len = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(content_len) if content_len > 0 else b""
            status, payload = router.dispatch("POST", self.path, body)
            self._write_json(status, payload)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), _Handler)
