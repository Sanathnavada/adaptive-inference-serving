"""Deterministic arrival traces. The schedule is fixed before the run and identical across policies."""

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from adaptive_inference_serving.config import ScenarioConfig

NS = 1_000_000_000


@dataclass(frozen=True, slots=True)
class Arrival:
    offset_ns: int
    request_id: str
    model_id: str
    samples: int
    traffic_class: str
    deadline_ms: float | None
    fixture_seed: int
    phase: int  # index of the traffic stream that produced it


def _stream_offsets(distribution: str, rate: float, start_s: float, end_s: float, rng: random.Random,
                    cv: float = 1.0) -> list[int]:
    """Absolute offsets in ns within [start, end). Periodic uses k/rate so it never drifts. Gamma gaps keep the mean 1/rate
    and set the spread by `cv` (shape 1/cv^2, scale cv^2/rate)."""
    out: list[int] = []
    if distribution == "periodic":
        k = 0
        while (t := start_s + k / rate) < end_s:
            out.append(round(t * NS))
            k += 1
    else:
        t = start_s
        while True:
            t += rng.gammavariate(1.0 / (cv * cv), cv * cv / rate) if distribution == "gamma" else rng.expovariate(rate)
            if t >= end_s:
                break
            out.append(round(t * NS))
    return out


def generate_trace(scenario: ScenarioConfig, seed: int) -> tuple[Arrival, ...]:
    """Each stream gets its own RNG derived from (seed, stream index), so adding a stream never
    changes the others. Merge order is (offset, stream, ordinal); request ids follow that order."""
    raw: list[tuple[int, int, int, object]] = []
    for i, t in enumerate(scenario.traffic):
        if t.closed_loop:
            continue  # offered live on completions, not scheduled; the stream index is kept so other streams do not shift
        rng = random.Random(f"{seed}:{i}")
        end = scenario.duration_s if t.phase_end_s is None else t.phase_end_s
        for k, off in enumerate(_stream_offsets(t.distribution, t.rate_per_s, t.phase_start_s, end, rng, t.cv)):
            raw.append((off, i, k, t))
    raw.sort(key=lambda r: (r[0], r[1], r[2]))
    return tuple(
        Arrival(
            offset_ns=off, request_id=f"r-{n:06d}", model_id=t.model_id, samples=t.request_samples,
            traffic_class=t.traffic_class, deadline_ms=t.deadline_ms, fixture_seed=t.fixture_seed + n, phase=i,
        )
        for n, (off, i, _k, t) in enumerate(raw)
    )


def trace_lines(trace: tuple[Arrival, ...]) -> list[str]:
    return [json.dumps(asdict(a), sort_keys=True, separators=(",", ":")) for a in trace]


def trace_hash(trace: tuple[Arrival, ...]) -> str:
    return hashlib.sha256("\n".join(trace_lines(trace)).encode()).hexdigest()


def write_trace(trace: tuple[Arrival, ...], path: str | Path) -> str:
    Path(path).write_text("\n".join(trace_lines(trace)) + ("\n" if trace else ""))
    return trace_hash(trace)


def read_trace(path: str | Path) -> tuple[Arrival, ...]:
    return tuple(Arrival(**json.loads(line)) for line in Path(path).read_text().splitlines() if line)
