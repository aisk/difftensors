"""Model identities (file sha256 + per-tensor sha256) and their on-disk cache."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .parallel import ordered_map
from .safetensors_io import SafetensorsFile


@dataclass(frozen=True)
class Identity:
    """Identity of a (restored) safetensors file."""

    sha256: str  # sha256 of the whole file, same as the hash shown on Civitai
    size: int
    tensors: dict[str, str]  # tensor name -> sha256 of its data


def hash_safetensors(path: str | Path, threads: int | None = None) -> Identity:
    """Compute the file hash and all tensor hashes in a single pass."""
    with SafetensorsFile(path) as f:
        file_sha = hashlib.sha256(f.prefix())
        tensors = {}
        pos = 0

        def read_and_hash(t):
            data = f.read(t)
            return t, data, hashlib.sha256(data).hexdigest()

        for t, data, digest in ordered_map(read_and_hash, f.tensors_by_offset(), threads):
            if t.begin < pos:
                raise ValueError(f"{f.path}: overlapping tensor {t.name!r}")
            if t.begin > pos:
                file_sha.update(f.read_data(pos, t.begin))
            file_sha.update(data)
            tensors[t.name] = digest
            pos = t.end
        if pos < f.data_size:
            file_sha.update(f.read_data(pos, f.data_size))
        return Identity(sha256=file_sha.hexdigest(), size=f.size, tensors=tensors)


def default_cache_path() -> Path:
    env = os.environ.get("DIFFTENSORS_CACHE")
    if env:
        return Path(env)
    return Path.home() / ".cache" / "difftensors" / "hashes.json"


class HashCache:
    """JSON cache of safetensors identities keyed by (absolute path, size, mtime)."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_cache_path()
        self._entries: dict | None = None

    def _load(self) -> dict:
        if self._entries is None:
            try:
                self._entries = json.loads(self.path.read_text("utf-8"))
            except (OSError, ValueError):
                self._entries = {}
        return self._entries

    @staticmethod
    def _key(path: str | Path) -> str:
        return str(Path(path).resolve())

    def get(self, path: str | Path) -> Identity | None:
        st = os.stat(path)
        entry = self._load().get(self._key(path))
        if entry and entry["size"] == st.st_size and entry["mtime_ns"] == st.st_mtime_ns:
            return Identity(sha256=entry["sha256"], size=entry["size"], tensors=entry["tensors"])
        return None

    def put(self, path: str | Path, identity: Identity) -> None:
        st = os.stat(path)
        if st.st_size != identity.size:
            raise ValueError(f"{path}: size does not match identity")
        self._entries = None  # reload to merge entries written by other processes
        entries = self._load()
        entries[self._key(path)] = {
            "size": identity.size,
            "mtime_ns": st.st_mtime_ns,
            "sha256": identity.sha256,
            "tensors": identity.tensors,
        }
        self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fp:
                json.dump(self._entries, fp)
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def identity(self, path: str | Path) -> Identity:
        """Return the cached identity, hashing the file if needed."""
        identity = self.get(path)
        if identity is None:
            identity = hash_safetensors(path)
            self.put(path, identity)
        return identity
