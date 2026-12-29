"""Worker process entry point. A worker process owns one CUDA context, its model instances and its slots, and
executes only what the controller reserved. It makes no scheduling decisions. Streams and serial modes run one
worker per physical GPU; contexts mode runs one worker per model per GPU, each with a single slot."""

import os
import threading
import time
from dataclasses import dataclass, field

from adaptive_inference_serving.runtime.models import ModelSpec
from adaptive_inference_serving.runtime.stages import StagingSpec
from adaptive_inference_serving.runtime.transport import (ACK, BURN, COMPLETE, ERROR, EXECUTE, HEARTBEAT, HOLD, LAUNCH, LOAD, PING, READY,
                                      STOP, STOPPED, UNLOAD, COMMANDS, envelope, validate_envelope)

_NOW = time.monotonic_ns


@dataclass(frozen=True)
class WorkerProcessSpec:
    visible_index: int
    models: list[ModelSpec]
    warm_sizes: dict[str, list[int]]
    slot_ids: tuple[int, ...]  # device-level slot ids this worker serves; batches name their slot by this id
    generation: int = 1
    backend: str = "torch"  # torch | fake
    heartbeat_ms: int = 2000
    fixture_mode: str = "host"
    output_mode: str = "digest"
    same_instance_overlap: bool = False
    reserve_fraction: float = 0.15
    reserve_min_bytes: int = 268435456
    idle_poll_s: float = 0.01
    busy_poll_s: float = 0.0005
    fake_spec: object | None = None
    expected_uuid: str | None = None
    stream_priorities: dict[str, int] = field(default_factory=dict)  # traffic class -> CUDA stream priority
    mps_thread_percentage: int | None = None  # SM share of this process under the CUDA MPS daemon (contexts mode)
    staging: StagingSpec | None = None  # run batches of these classes as stages that the controller can hold between


def apply_mps_share(spec: WorkerProcessSpec) -> None:
    """The MPS daemon reads this variable when the process creates its CUDA context, so it must be set before the backend is built."""
    if spec.mps_thread_percentage is not None:
        os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(spec.mps_thread_percentage)


def _make_backend(spec: WorkerProcessSpec):
    if spec.backend == "fake":
        from adaptive_inference_serving.runtime.fake_worker import FakeBackend

        return FakeBackend(spec.fake_spec)
    from adaptive_inference_serving.runtime.torch_backend import TorchBackend  # CUDA is imported only here, inside the child

    return TorchBackend(spec.fixture_mode, spec.output_mode, spec.same_instance_overlap)


class _Sender:
    """conn.send is not thread-safe and the heartbeat thread shares the connection with the main loop."""

    def __init__(self, conn) -> None:
        self._conn, self._lock = conn, threading.Lock()

    def send(self, msg: dict) -> None:
        with self._lock:
            self._conn.send(msg)


def worker_main(spec: WorkerProcessSpec, conn) -> None:
    gen = spec.generation
    out = _Sender(conn)
    stop_hb = threading.Event()
    state = {"active": 0, "loop_ns": _NOW()}

    def heartbeat() -> None:  # separate thread: proves the process is alive; loop_ns shows if the main loop is stuck
        while not stop_hb.wait(spec.heartbeat_ms / 1000):
            try:
                out.send(envelope(HEARTBEAT, gen, active=state["active"], loop_ns=state["loop_ns"], t_ns=_NOW()))
            except (OSError, ValueError):
                return

    backend = None
    try:
        apply_mps_share(spec)
        backend = _make_backend(spec)
        backend.prepare(spec.visible_index, spec.slot_ids, gen, spec.stream_priorities, spec.staging)
        infos = {}
        for m in spec.models:
            infos[m.id] = backend.load(m)
            backend.warm(m.key, spec.warm_sizes.get(m.id, [1]))
        uuid = backend.device_uuid
        if spec.expected_uuid and uuid.removeprefix("GPU-") != spec.expected_uuid.removeprefix("GPU-"):
            out.send(envelope(ERROR, gen, code="device_mismatch", message=f"got {uuid}, expected {spec.expected_uuid}",
                              fatal=True))
            return
        snap = backend.memory_snapshot()
        if hasattr(backend, "measure_footprint"):  # real GPU: refuse to start if the plan cannot fit with the reserve
            from adaptive_inference_serving.runtime.memory import check_residency

            fps = [backend.measure_footprint(m.key, spec.warm_sizes.get(m.id, [1])) for m in spec.models]
            # Everything on the device that this process does not hold counts as context, which includes the
            # CUDA contexts and cached memory of worker processes that started before it (contexts mode).
            context = max(snap.device_total_bytes - snap.device_free_bytes - snap.reserved_bytes, 0)
            plan = check_residency(fps, len(spec.slot_ids), snap.device_total_bytes, context, spec.reserve_fraction,
                                   spec.reserve_min_bytes)
            if not plan.ok:
                out.send(envelope(ERROR, gen, code="memory_infeasible", message=plan.reason, fatal=True))
                return
            snap = backend.memory_snapshot()
        out.send(envelope(READY, gen, device_uuid=uuid, pinned_ok=getattr(backend, "pinned_ok", None),
                          stream_priorities=getattr(backend, "stream_priorities", {}),
                          stage_plans=getattr(backend, "stage_plans", {}),
                          residency={k: v.weight_hash for k, v in infos.items()}, memory=snap))
        threading.Thread(target=heartbeat, daemon=True, name="heartbeat").start()

        active: dict[int, tuple[str, object]] = {}  # slot_id -> (batch_id, handle)
        stopping = False
        while True:
            state["loop_ns"], state["active"] = _NOW(), len(active)
            wait = spec.busy_poll_s if active else spec.idle_poll_s
            while conn.poll(wait):
                wait = 0.0
                msg = conn.recv()
                bad = validate_envelope(msg, COMMANDS)
                if bad or msg["gen"] != gen:
                    out.send(envelope(ERROR, gen, code="bad_command", message=bad or f"stale generation {msg['gen']}"))
                    continue
                kind, cid, bid, p = msg["kind"], msg["command_id"], msg["batch_id"], msg["payload"]
                if kind == EXECUTE:
                    batch, sid = p["batch"], p["slot_id"]
                    try:
                        handle = backend.submit(batch, sid)
                    except Exception as exc:  # noqa: BLE001 - reported with the batch id; slot stays free
                        fatal = type(exc).__name__ == "OutOfMemoryError"
                        out.send(envelope(ERROR, gen, cid, bid, code="oom" if fatal else "submit_failed",
                                          message=str(exc), fatal=fatal))
                        if fatal:
                            return
                        continue
                    active[sid] = (bid, handle)
                    out.send(envelope(ACK, gen, cid, bid, slot_id=sid))
                    out.send(envelope(LAUNCH, gen, cid, bid, slot_id=sid, t_ns=_NOW()))
                elif kind == BURN:  # raise GPU clocks before a measured window; refused while work is in flight
                    if active:
                        out.send(envelope(ERROR, gen, cid, bid, code="burn_while_busy", message="batches in flight"))
                    else:
                        burn = getattr(backend, "burn", None)
                        done = burn(p["seconds"]) if burn else 0
                        out.send(envelope(ACK, gen, cid, burned_iterations=done))
                elif kind == HOLD:  # fire and forget: the controller re-sends its state until it is delivered
                    set_hold = getattr(backend, "set_hold", None)
                    if set_hold is not None:
                        set_hold(bool(p["hold"]))
                elif kind == PING:
                    out.send(envelope(HEARTBEAT, gen, cid, active=len(active), loop_ns=_NOW(), t_ns=_NOW()))
                elif kind in (LOAD, UNLOAD):
                    try:
                        if kind == LOAD:
                            info = backend.load(p["spec"])
                            backend.warm(p["spec"].key, p.get("sizes", [1]))
                            out.send(envelope(ACK, gen, cid, weight_hash=info.weight_hash))
                        else:
                            backend.unload(p["model_key"])
                            out.send(envelope(ACK, gen, cid))
                    except Exception as exc:  # noqa: BLE001
                        out.send(envelope(ERROR, gen, cid, code="lifecycle_failed", message=str(exc)))
                elif kind == STOP:
                    stopping = True
            advance = getattr(backend, "advance", None)
            for sid in list(active):
                bid, handle = active[sid]
                if advance is not None:
                    advance(handle)  # a staged batch launches its next stage here unless it is held
                comp = backend.poll(handle)
                if comp is not None:
                    del active[sid]
                    out.send(envelope(COMPLETE, gen, 0, bid, completion=comp))
            if stopping and not active:
                out.send(envelope(STOPPED, gen))
                return
    except Exception as exc:  # noqa: BLE001
        try:
            out.send(envelope(ERROR, gen, code="worker_crashed", message=f"{type(exc).__name__}: {exc}", fatal=True))
        except (OSError, ValueError):
            pass
    finally:
        stop_hb.set()
        if backend is not None:
            try:
                backend.close()
            except Exception:  # noqa: BLE001 - shutting down regardless
                pass
