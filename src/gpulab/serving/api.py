"""FastAPI boundary. It validates, hands requests to the same InferenceService the benchmark uses, and
translates outcomes. Run with a single uvicorn worker bound to loopback: the service owns the GPUs."""

import asyncio
import base64
import binascii
import math
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, Request as HttpRequest
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from gpulab.config import RunConfig
from gpulab.errors import LedgerError
from gpulab.observe.manifest import ManifestWriter
from gpulab.runtime.models import DTYPE_BYTES, ModelRegistry
from gpulab.serving.api_schemas import ErrorBody, InferRequest, InferResponse, OutputTensor
from gpulab.serving.policies import PolicyConfig, SoloCosts
from gpulab.serving.service import InferenceService, ServiceClosed
from gpulab.types import InputSpec, ModelKey, Request, TrafficClass

MAX_BODY_BYTES = 16 * 1024 * 1024

# (HTTP status, retryable) for each rejection or failure code the service can produce.
_OUTCOMES = {
    "unknown_model": (404, False), "invalid_input": (422, False), "queue_full": (429, True),
    "ingress_overflow": (429, True), "no_ready_placement": (503, True), "worker_failed": (503, True),
    "submit_failed": (500, False), "oom": (503, True), "deadline_expired": (504, True), "queue_timeout": (504, True),
    "missing_result": (500, False),
}


@dataclass
class AppState:
    svc: InferenceService
    cfg: RunConfig
    registry: ModelRegistry
    out_dir: Path
    manifest: ManifestWriter


def _error(status: int, code: str, message: str, request_id: str | None = None, retryable: bool = False):
    return JSONResponse(ErrorBody(request_id=request_id, code=code, message=message, retryable=retryable).model_dump(),
                        status_code=status)


def _finite(data: bytes, dtype: str) -> bool:
    mv = memoryview(data).cast("B").cast("f" if dtype == "float32" else "e")
    return math.isfinite(math.fsum(mv))  # NaN or Inf anywhere makes the sum non-finite


def create_app(cfg: RunConfig, registry: ModelRegistry, policy: PolicyConfig, out_dir: str | Path, backend: str,
               solo: SoloCosts | None = None, fake_spec=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=False)
        run_id = f"serve-{time.strftime('%Y%m%dT%H%M%S')}"
        manifest = ManifestWriter(out, run_id, cfg.execution_kind, {"mode": "serve", "policy": policy.name})
        manifest.start()
        svc = InferenceService(cfg, registry, policy, out, run_id, backend, solo, fake_spec, output_mode="tensor",
                               serve_mode=True)
        await asyncio.to_thread(svc.start)
        app.state.s = AppState(svc, cfg, registry, out, manifest)
        try:
            yield
        finally:
            unfinished = await asyncio.to_thread(svc.finish, 10.0)
            dropped = svc.journal.dropped_segments
            reason = "; ".join(r for r in (f"{len(unfinished)} requests unfinished at shutdown" if unfinished else "",
                                           f"{dropped} oldest journal segments deleted by retention cap" if dropped else "") if r)
            manifest.finalize("partial" if reason else "complete", svc.journal.segment_paths, reason or None)

    app = FastAPI(title="gpulab", lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "alive"}

    @app.get("/ready")
    async def ready():
        st = await asyncio.to_thread(app.state.s.svc.status)
        ok = bool(st["devices"]) and all(d["healthy"] for d in st["devices"].values())
        return JSONResponse({"ready": ok, "devices": st["devices"]}, status_code=200 if ok else 503)

    @app.get("/v1/models")
    async def models():
        st = await asyncio.to_thread(app.state.s.svc.status)
        out = []
        for mid in registry.ids():
            spec = registry.get_spec(mid)
            out.append({"model_id": mid, "revision": spec.revision, "precision": spec.precision,
                        "input": {"dtype": spec.input_dtype, "per_sample_shapes": spec.supported_shapes,
                                  "allowed_samples": spec.allowed_batches},
                        "output_kind": spec.output_kind,
                        "ready_on": [u for u, d in st["devices"].items() if d["healthy"] and mid in d["models"]]})
        return out

    @app.get("/v1/status")
    async def status():
        return await asyncio.to_thread(app.state.s.svc.status)

    @app.post("/v1/infer")
    async def infer(http: HttpRequest):
        st: AppState = app.state.s
        declared = http.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > MAX_BODY_BYTES:
            return _error(413, "body_too_large", f"body exceeds {MAX_BODY_BYTES} bytes")
        chunks, total = [], 0
        async for chunk in http.stream():  # enforce the cap on what is actually read, not only on the header
            total += len(chunk)
            if total > MAX_BODY_BYTES:
                return _error(413, "body_too_large", f"body exceeds {MAX_BODY_BYTES} bytes")
            chunks.append(chunk)
        try:
            body = InferRequest.model_validate_json(b"".join(chunks))
        except ValidationError as exc:
            return _error(422, "invalid_request", str(exc.errors(include_url=False, include_context=False))[:800])
        rid = body.request_id or uuid.uuid4().hex
        try:
            spec = registry.get_spec(body.model_id)
        except KeyError:
            return _error(404, "unknown_model", f"unknown model {body.model_id!r}", rid)

        if body.input.kind == "fixture":
            shape = (body.samples, *spec.supported_shapes[0])
            inp = InputSpec("fixture", shape, spec.input_dtype, body.input.fixture_id, body.input.seed)
        else:
            shape = tuple(body.input.shape)
            if body.input.dtype != spec.input_dtype:
                return _error(422, "invalid_input", f"dtype must be {spec.input_dtype}", rid)
            want = math.prod(shape) * DTYPE_BYTES[body.input.dtype]
            if want > cfg.max_request_bytes or len(body.input.data_b64) > (want + 2) // 3 * 4 + 8:
                return _error(422, "invalid_input", "tensor larger than allowed", rid)
            try:
                data = base64.b64decode(body.input.data_b64, validate=True)
            except (binascii.Error, ValueError):
                return _error(422, "invalid_input", "data_b64 is not valid base64", rid)
            if len(data) != want:
                return _error(422, "invalid_input", "data length does not match shape and dtype", rid)
            if not await asyncio.to_thread(_finite, data, body.input.dtype):
                return _error(422, "invalid_input", "tensor contains NaN or Inf", rid)
            inp = InputSpec("tensor", shape, body.input.dtype, data=data)

        now = st.svc.now_ns()
        deadline = None if body.deadline_ms is None else now + round(body.deadline_ms * 1e6)
        req = Request(st.svc.run_id, rid, ModelKey(spec.id, spec.revision, spec.precision, spec.backend),
                      TrafficClass(body.traffic_class), inp, body.samples, now, now, deadline)
        try:
            handle = st.svc.submit_request(req)
        except ServiceClosed:
            return _error(503, "shutting_down", "service is stopping", rid, True)
        try:
            res = await asyncio.wait_for(asyncio.wrap_future(handle.future), cfg.server.response_timeout_ms / 1000)
        except TimeoutError:
            st.svc.cancel(rid)  # queued work is cancelled; dispatched work keeps its slot until the worker finishes
            return _error(504, "response_timeout", "server wait budget exceeded", rid, True)
        except LedgerError as exc:
            return _error(409, "duplicate_request_id", str(exc), rid)
        except ServiceClosed:
            return _error(503, "shutting_down", "service stopped", rid, True)

        if res.status != "succeeded":
            code = res.error_code or res.status
            http_status, retry = _OUTCOMES.get(code, (500, False))
            return _error(http_status, code, f"request {res.status}", rid, retry)
        r = res.result
        out = OutputTensor(dtype=r.dtype, shape=list(r.shape), sha256=r.digest)
        if body.output_mode == "tensor" and r.output is not None:
            out.data_b64 = base64.b64encode(r.output).decode()
        ms = lambda a, b: None if a is None or b is None else (b - a) / 1e6  # noqa: E731
        return InferResponse(
            request_id=rid, status="succeeded", device=res.device_uuid, deadline_met=res.deadline_met, output=out,
            timing_ms={"queue": ms(res.admitted_ns, res.dispatch_ns), "service": ms(res.dispatch_ns, res.terminal_ns),
                       "total": ms(res.intended_ns, res.terminal_ns)})

    return app
