"""Pack run directories into one archive with SHA-256 checksums, and verify or unpack one safely (P6.4, P7.4).

Used to bring results back from a rented host: `pack` writes the files plus a `SHA256SUMS` listing, `verify` recomputes
every digest from the archive, and `unpack` refuses anything but plain files and directories under the target
directory. Nothing here reads a run's meaning; `adaptive-inference-serving validate` does that after unpacking."""

import hashlib
import io
import tarfile
from pathlib import Path

from adaptive_inference_serving.errors import ValidationError

CHECKSUM_FILE = "SHA256SUMS"
_CHUNK = 1 << 20


def _digest(stream) -> str:
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(_CHUNK), b""):
        h.update(chunk)
    return h.hexdigest()


def pack(roots: list[Path], out: Path, base: Path | None = None) -> dict[str, str]:
    """Write `out` (a .tar.gz) holding every regular file under `roots`, named relative to `base`; returns path -> digest.
    Symlinks are refused rather than followed so an archive never reaches outside what the caller named."""
    out = Path(out)
    if out.exists():
        raise ValidationError(f"{out} already exists; archives are never overwritten")
    base = Path(base) if base else Path.cwd()
    files: list[tuple[Path, str]] = []
    for root in map(Path, roots):
        for p in sorted([root] if root.is_file() else root.rglob("*")):
            if p.is_symlink():
                raise ValidationError(f"{p} is a symlink; copy the data instead")
            if p.is_file():
                rel = p.resolve().relative_to(base.resolve()).as_posix()
                files.append((p, rel))
    if not files:
        raise ValidationError("nothing to pack: no files under " + ", ".join(map(str, roots)))
    names = [rel for _p, rel in files]
    if len(set(names)) != len(names):
        raise ValidationError("the same file was named twice")
    digests: dict[str, str] = {}
    with tarfile.open(out, "w:gz") as tar:
        for p, rel in files:
            with open(p, "rb") as f:
                digests[rel] = _digest(f)
            tar.add(p, arcname=rel, recursive=False)
        sums = "".join(f"{d}  {rel}\n" for rel, d in sorted(digests.items())).encode()
        info = tarfile.TarInfo(CHECKSUM_FILE)
        info.size = len(sums)
        tar.addfile(info, io.BytesIO(sums))
    return digests


def _safe_names(tar: tarfile.TarFile) -> list[tarfile.TarInfo]:
    members = tar.getmembers()
    for m in members:
        parts = Path(m.name).parts
        if m.name.startswith("/") or ".." in parts or not (m.isfile() or m.isdir()):
            raise ValidationError(f"unsafe archive member {m.name!r}: only plain files and directories are accepted")
    return members


def verify(archive: Path) -> dict[str, str]:
    """Recompute every digest inside the archive; raise on a mismatch, a missing or an unlisted file."""
    with tarfile.open(archive, "r:gz") as tar:
        members = _safe_names(tar)
        listed = tar.extractfile(CHECKSUM_FILE)
        if listed is None:
            raise ValidationError(f"{archive} has no {CHECKSUM_FILE}")
        expected = {}
        for line in listed.read().decode().splitlines():
            digest, _sep, name = line.partition("  ")
            expected[name] = digest
        seen = set()
        for m in members:
            if not m.isfile() or m.name == CHECKSUM_FILE:
                continue
            f = tar.extractfile(m)
            if m.name not in expected:
                raise ValidationError(f"{m.name} is in the archive but not in {CHECKSUM_FILE}")
            if _digest(f) != expected[m.name]:
                raise ValidationError(f"checksum mismatch for {m.name}")
            seen.add(m.name)
    missing = sorted(set(expected) - seen)
    if missing:
        raise ValidationError(f"listed but absent from the archive: {missing[:5]}")
    return expected


def unpack(archive: Path, target: Path) -> dict[str, str]:
    """Verify, then extract into a new directory `target`."""
    target = Path(target)
    if target.exists() and any(target.iterdir()):
        raise ValidationError(f"{target} is not empty")
    digests = verify(archive)
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(target, members=[m for m in _safe_names(tar) if m.name != CHECKSUM_FILE], filter="data")
    return digests
