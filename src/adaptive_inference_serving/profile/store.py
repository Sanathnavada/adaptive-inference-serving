"""Immutable profile store: one JSON file per device and mode set, with a content hash. A lookup returns an
Estimate or a Missing with the reason. Nothing is interpolated: an unmeasured size, partner or mode is Missing."""

import hashlib
import json
import math
import subprocess
from dataclasses import asdict
from pathlib import Path

from adaptive_inference_serving.errors import ProfileError
from adaptive_inference_serving.profile.keys import (SCHEMA_VERSION, DeviceFingerprint, Estimate, Missing, ProfileKey, ProfileRecord)


def priority_label(priorities: dict) -> str:
    """The stream-priority part of a profile key: "default" unless some class has a non-zero priority."""
    if not priorities or all(v == 0 for v in priorities.values()):
        return "default"
    return ",".join(f"{k}={priorities[k]}" for k in sorted(priorities))


def read_device_fingerprint(device_uuid: str, execution_kind: str, torch_version: str) -> DeviceFingerprint:
    if execution_kind != "real_cuda":
        return DeviceFingerprint("cpu_fake", "fake", "0", "0", "none")
    try:
        text = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,driver_version,compute_cap",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=15, check=True).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise ProfileError(f"cannot read the device fingerprint from nvidia-smi: {exc}") from exc
    for line in text.strip().splitlines():
        uuid, name, driver, capability = (f.strip() for f in line.split(","))
        if uuid.removeprefix("GPU-") == device_uuid.removeprefix("GPU-"):
            return DeviceFingerprint(name, device_uuid.removeprefix("GPU-"), capability, driver, torch_version)
    raise ProfileError(f"device {device_uuid} is not reported by nvidia-smi")


def serial_worst_case(victim: Estimate | Missing, partner: Estimate | Missing) -> Estimate | Missing:
    """A serial device runs one batch at a time, so a victim that arrives just after the partner's batch started
    waits for all of it and then runs itself. Both costs are solo measurements; the sum is a conservative bound."""
    if not isinstance(victim, Estimate):
        return victim
    if not isinstance(partner, Estimate):
        return partner
    confidence = "high" if victim.confidence == partner.confidence == "high" else "low"
    return Estimate(f"serial_worst_case({victim.record_id},{partner.record_id})", 0, victim.p95_ns + partner.p95_ns,
                    victim.overhead_ns + partner.overhead_ns, min(victim.n, partner.n),
                    min(victim.repeat_count, partner.repeat_count), confidence, "serialized")


class StoreCostModel:
    """The CostModel the scheduler uses: one store viewed at one mode, input placement and stream priority."""

    def __init__(self, store: "ProfileStore", mode: str, placement: str, priority: str) -> None:
        self._store, self._mode, self._placement, self._priority = store, mode, placement, priority

    def solo(self, model_id: str, samples: int) -> Estimate | Missing:
        return self._store.lookup_solo(self._mode, model_id, samples, self._placement, self._priority)

    def pair(self, victim: str, victim_samples: int, partner: str, partner_samples: int) -> Estimate | Missing:
        if self._mode == "serial":
            return serial_worst_case(self.solo(victim, victim_samples), self.solo(partner, partner_samples))
        return self._store.lookup_pair(self._mode, victim, victim_samples, partner, partner_samples,
                                       self._placement, self._priority)

    def sizes(self, model_id: str) -> tuple[int, ...]:
        return self._store.solo_sizes(self._mode, model_id, self._placement, self._priority)


def _record_from_json(raw: dict) -> ProfileRecord:
    key = ProfileKey(**raw["key"])
    fields = {k: v for k, v in raw.items() if k != "key"}
    fields["run_ids"] = tuple(fields["run_ids"])
    return ProfileRecord(key, **fields)


def _content_hash(fingerprint: dict, records: list[dict]) -> str:
    body = json.dumps({"schema_version": SCHEMA_VERSION, "fingerprint": fingerprint, "records": records},
                      sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


def write_store(path: str | Path, fingerprint: DeviceFingerprint, records: list[ProfileRecord],
                provenance: dict) -> Path:
    """Write a new store. Refuses to overwrite: a changed profile is a new file."""
    path = Path(path)
    ids = [r.id() for r in records]
    if len(ids) != len(set(ids)):
        raise ProfileError(f"duplicate profile keys: {sorted({i for i in ids if ids.count(i) > 1})[:3]}")
    for r in records:
        for name in ("service_p50_ns", "service_p95_ns", "overhead_p50_ns", "samples_per_s"):
            if not math.isfinite(getattr(r, name)) or getattr(r, name) < 0:
                raise ProfileError(f"{r.id()}: {name} is not a finite non-negative number")
    raw = [{**asdict(r), "key": asdict(r.key), "run_ids": list(r.run_ids)} for r in records]
    doc = {"schema_version": SCHEMA_VERSION, "fingerprint": asdict(fingerprint), "provenance": provenance,
           "records": raw, "content_hash": _content_hash(asdict(fingerprint), raw)}
    with open(path, "x", encoding="utf-8") as f:
        f.write(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return path


class ProfileStore:
    def __init__(self, fingerprint: DeviceFingerprint, records: list[ProfileRecord], content_hash: str,
                 provenance: dict) -> None:
        self.fingerprint, self.content_hash, self.provenance = fingerprint, content_hash, provenance
        self._by_key = {r.key: r for r in records}

    @classmethod
    def load(cls, path: str | Path, expected: DeviceFingerprint) -> "ProfileStore":
        """Load a store and refuse it if it was measured on a different device, driver or torch build."""
        store = cls.inspect(path)
        reason = store.fingerprint.mismatch(expected)
        if reason:
            raise ProfileError(f"{path}: profile is for a different device ({reason}); re-run `adaptive-inference-serving profile`")
        return store

    @classmethod
    def load_for_device(cls, path: str | Path, expected: DeviceFingerprint) -> "ProfileStore":
        """`path` is one store file or a folder of store files (one per card). Returns the store measured on
        `expected`; when none matches, the error names every store that was refused and why."""
        root = Path(path)
        if not root.is_dir():
            return cls.load(root, expected)
        refused = []
        for candidate in sorted(root.glob("*.json")):
            try:
                return cls.load(candidate, expected)
            except ProfileError as exc:
                refused.append(str(exc))
        detail = " | ".join(refused) if refused else "the folder has no .json files"
        raise ProfileError(f"{root}: no store in this folder was measured on this device ({detail})")

    @classmethod
    def inspect(cls, path: str | Path) -> "ProfileStore":
        """Load and integrity-check a store without comparing it to a device. For reports and offline analysis only;
        anything that makes scheduling decisions must use `load`."""
        try:
            doc = json.loads(Path(path).read_text())
        except (OSError, ValueError) as exc:
            raise ProfileError(f"cannot read profile store {path}: {exc}") from exc
        if doc.get("schema_version") != SCHEMA_VERSION:
            raise ProfileError(f"{path}: schema_version {doc.get('schema_version')!r}, expected {SCHEMA_VERSION}")
        if _content_hash(doc["fingerprint"], doc["records"]) != doc["content_hash"]:
            raise ProfileError(f"{path}: content hash mismatch; the store was edited after it was written")
        fingerprint = DeviceFingerprint(**doc["fingerprint"])
        return cls(fingerprint, [_record_from_json(r) for r in doc["records"]], doc["content_hash"],
                   doc.get("provenance", {}))

    def cost_model(self, mode: str, placement: str, priority: str = "default") -> StoreCostModel:
        return StoreCostModel(self, mode, placement, priority)

    def conditions(self) -> list[tuple[str, str, str]]:
        """Every (mode, input placement, stream priority) this store has records for."""
        return sorted({(k.mode, k.input_placement, k.stream_priority) for k in self._by_key})

    def solo_sizes(self, mode: str, model_id: str, placement: str, priority: str = "default") -> tuple[int, ...]:
        return tuple(sorted({k.victim_samples for k in self._by_key if k.mode == mode and k.victim == model_id
                             and k.partner is None and k.input_placement == placement
                             and k.stream_priority == priority}))

    def records(self) -> list[ProfileRecord]:
        return sorted(self._by_key.values(), key=lambda r: r.id())

    def _lookup(self, key: ProfileKey) -> Estimate | Missing:
        r = self._by_key.get(key)
        if r is None:
            return Missing(f"no_record:{key.id()}")
        return Estimate(r.id(), r.service_p50_ns, r.service_p95_ns, r.overhead_p50_ns, r.n, r.repeat_count,
                        r.confidence, r.overlap_status)

    def lookup_solo(self, mode: str, model: str, samples: int, input_placement: str,
                    stream_priority: str = "default") -> Estimate | Missing:
        return self._lookup(ProfileKey(mode, model, samples, None, None, input_placement, stream_priority))

    def lookup_pair(self, mode: str, victim: str, victim_samples: int, partner: str, partner_samples: int,
                    input_placement: str, stream_priority: str = "default") -> Estimate | Missing:
        return self._lookup(ProfileKey(mode, victim, victim_samples, partner, partner_samples, input_placement,
                                       stream_priority))

    def coverage(self, mode: str, models: dict[str, list[int]], input_placement: str,
                 stream_priority: str = "default") -> dict:
        """Which solo and ordered-pair cells exist for `models` ({model: [sizes]}), and which are missing or low
        confidence. Reported, never filled in."""
        solo_missing, pair_missing, low = [], [], []
        for m, sizes in models.items():
            for s in sizes:
                e = self.lookup_solo(mode, m, s, input_placement, stream_priority)
                if isinstance(e, Missing):
                    solo_missing.append(e.reason)
                elif e.confidence != "high":
                    low.append(e.record_id)
                for m2, sizes2 in models.items():
                    if m2 == m:
                        continue
                    for s2 in sizes2:
                        p = self.lookup_pair(mode, m, s, m2, s2, input_placement, stream_priority)
                        if isinstance(p, Missing):
                            pair_missing.append(p.reason)
                        elif p.confidence != "high":
                            low.append(p.record_id)
        return {"solo_missing": solo_missing, "pair_missing": pair_missing, "low_confidence": low}
