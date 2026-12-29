"""Run manifest, written atomically. `status` is running until finalize, so a crash leaves evidence marked
partial instead of a plausible-looking complete run."""

import datetime
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

from adaptive_inference_serving.config import to_plain

SCHEMA_VERSION = 1


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def code_identity() -> dict:
    status = _git("status", "--porcelain")
    diff = _git("diff", "HEAD")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(status) if status is not None else None,
        "diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else None,
    }


class ManifestWriter:
    def __init__(self, run_dir: str | Path, run_id: str, execution_kind: str, fields: dict) -> None:
        self._path = Path(run_dir) / "manifest.json"
        self._doc = {
            "schema_version": SCHEMA_VERSION, "run_id": run_id, "execution_kind": execution_kind, "status": "running",
            "started_utc": datetime.datetime.now(datetime.UTC).isoformat(),
            "host": {"platform": platform.platform(), "python": platform.python_version(), "cpu_count": os.cpu_count()},
            "code": code_identity(), "artifacts": {}, "limitations": [], "invalidation_reason": None,
            **to_plain(fields),
        }

    def _write(self) -> None:
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._doc, indent=2, sort_keys=True, allow_nan=False) + "\n")
        os.replace(tmp, self._path)

    def start(self) -> None:
        self._write()

    def finalize(self, status: str, artifacts: list[str | Path] = (), reason: str | None = None) -> None:
        assert status in {"complete", "invalid", "partial"}
        self._doc["status"] = status
        self._doc["invalidation_reason"] = reason
        self._doc["artifacts"] = {Path(a).name: sha256_file(a) for a in artifacts}
        self._write()
