"""Models as nodes in a diff tree, and resolution of a diff's parent."""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from .errors import ParentMismatchError, ParentNotFoundError
from .format import SUFFIX, DiffFile, delta_decode, is_difftensors
from .hashing import HashCache, Identity
from .quant import dequantize
from .safetensors_io import SafetensorsFile, TensorInfo, sorted_by_offset

MODEL_SUFFIXES = (".safetensors", SUFFIX)

# How a parent was matched: whole file sha256, or per-tensor sha256 fallback.
MATCH_SHA256 = "sha256"
MATCH_TENSORS = "tensors"


@dataclass(frozen=True)
class ChainLink:
    path: Path
    kind: str  # "safetensors" or "difftensors"
    match: str | None  # how this file was matched as parent of the next link; None for the leaf


class Node:
    """A model that can provide the raw bytes of each of its tensors."""

    path: Path
    header_bytes: bytes
    metadata: dict[str, str] | None
    tensors: dict[str, TensorInfo]
    match: str | None

    def read(self, name: str) -> bytes:
        raise NotImplementedError

    def identity(self) -> Identity:
        raise NotImplementedError

    def expected_sha256(self, name: str) -> str | None:
        return None

    def chain(self) -> list[ChainLink]:
        raise NotImplementedError

    def tensors_by_offset(self) -> list[TensorInfo]:
        return sorted_by_offset(self.tensors)

    def close(self) -> None:
        raise NotImplementedError

    def __enter__(self) -> Node:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class SafetensorsNode(Node):
    def __init__(self, path: Path, cache: HashCache, match: str | None = None) -> None:
        self.path = path
        self.file = SafetensorsFile(path)
        self.header_bytes = self.file.header_bytes
        self.metadata = self.file.metadata
        self.tensors = self.file.tensors
        self.match = match
        self._cache = cache

    def read(self, name: str) -> bytes:
        return self.file.read(self.tensors[name])

    def identity(self) -> Identity:
        return self._cache.identity(self.path)

    def chain(self) -> list[ChainLink]:
        return [ChainLink(self.path, "safetensors", self.match)]

    def close(self) -> None:
        self.file.close()


class DiffNode(Node):
    def __init__(self, diff: DiffFile, parent: Node, match: str | None = None) -> None:
        self.path = diff.path
        self.diff = diff
        self.parent = parent
        self.header_bytes = diff.header_bytes
        self.metadata = diff.metadata
        self.tensors = diff.tensors
        self.match = match

    def read(self, name: str) -> bytes:
        entry = self.diff.entries[name]
        info = self.tensors[name]
        if entry.mode == "raw":
            return self.diff.decode(entry, info)
        if name not in self.parent.tensors:
            raise ParentMismatchError(f"{self.parent.path} has no tensor {name!r}")
        base = self.parent.read(name)
        if entry.mode == "same":
            return base
        payload = self.diff.decode(entry, info)
        if entry.mode == "quant":
            return dequantize(payload, base, info.dtype, entry.step, entry.qbits).tobytes()
        return delta_decode(payload, base, info.itemsize)

    def identity(self) -> Identity:
        return self.diff.identity()

    def expected_sha256(self, name: str) -> str | None:
        return self.diff.entries[name].sha256

    def chain(self) -> list[ChainLink]:
        return [*self.parent.chain(), ChainLink(self.path, "difftensors", self.match)]

    def close(self) -> None:
        try:
            self.diff.close()
        finally:
            self.parent.close()


def env_search_paths() -> list[Path]:
    env = os.environ.get("DIFFTENSORS_PATH", "")
    return [Path(p) for p in env.split(os.pathsep) if p]


def _is_model(p: Path) -> bool:
    return p.suffix.lower() in MODEL_SUFFIXES and p.is_file()


def _candidates(diff_path: Path, parent_name: str, search_paths: Iterable[Path]) -> Iterator[Path]:
    """Files that may be the parent, most likely first.

    1. a file named like the recorded parent, in the diff's directory or a search path
    2. any model in the diff's directory
    3. any model under the search paths (recursive)
    """
    own_dir = diff_path.parent
    search_paths = list(search_paths)
    seen = {diff_path.resolve()}

    def fresh(paths: Iterable[Path]) -> Iterator[Path]:
        for p in paths:
            try:
                key = p.resolve()
                if key in seen or not _is_model(p):
                    continue
            except OSError:
                continue
            seen.add(key)
            yield p

    yield from fresh(d / parent_name for d in [own_dir, *search_paths])
    yield from fresh(sorted(own_dir.iterdir()))
    for d in search_paths:
        if d.is_dir():
            yield from fresh(sorted(d.rglob("*")))


def _could_match(path: Path, diff: DiffFile, needed: dict[str, str]) -> bool:
    """Cheap header-only check before hashing a whole safetensors file."""
    with SafetensorsFile(path) as f:
        if f.size == diff.parent.size:
            return True
        if not needed:
            return False
        for name in needed:
            t = f.tensors.get(name)
            if t is None or t.nbytes != diff.tensors[name].nbytes:
                return False
        return True


def match_parent(
    path: Path, diff: DiffFile, cache: HashCache, exclude: frozenset[str] = frozenset()
) -> str | None:
    """Return how ``path`` matches the parent of ``diff``, or None if it does not."""
    needed = diff.needed_parent_tensors()
    try:
        if is_difftensors(path):
            with DiffFile(path) as d:
                identity = d.identity()
        else:
            if not _could_match(path, diff, needed):
                return None
            identity = cache.identity(path)
    except (OSError, ValueError, KeyError):
        return None

    if identity.sha256 in exclude:  # would create a cycle
        return None
    if identity.sha256 == diff.parent.sha256:
        return MATCH_SHA256
    if needed and all(identity.tensors.get(n) == h for n, h in needed.items()):
        return MATCH_TENSORS
    return None


def find_parent(
    diff: DiffFile,
    search_paths: Iterable[Path],
    cache: HashCache,
    exclude: frozenset[str] = frozenset(),
) -> tuple[Path, str]:
    checked = 0
    for candidate in _candidates(diff.path, diff.parent.name, search_paths):
        checked += 1
        match = match_parent(candidate, diff, cache, exclude)
        if match is not None:
            return candidate, match
    raise ParentNotFoundError(
        f"cannot find the parent of {diff.path.name}: expected {diff.parent.name!r} "
        f"(sha256 {diff.parent.sha256}), checked {checked} candidate file(s)"
    )


def open_node(
    path: str | Path,
    *,
    cache: HashCache,
    search_paths: Iterable[str | Path] | None = None,
    base: str | Path | None = None,
    _match: str | None = None,
    _visited: frozenset[str] = frozenset(),
) -> Node:
    """Open a .safetensors or .difftensors file, resolving the whole parent chain.

    ``base`` overrides the lookup of the direct parent of a diff; it must still match.
    """
    path = Path(path)
    if not is_difftensors(path):
        return SafetensorsNode(path, cache, _match)

    dirs = list(dict.fromkeys([Path(p) for p in (search_paths or [])] + env_search_paths()))
    diff = DiffFile(path)
    try:
        visited = _visited | {diff.target_sha256}
        if base is not None:
            parent_path = Path(base)
            match = match_parent(parent_path, diff, cache, visited)
            if match is None:
                raise ParentMismatchError(
                    f"{parent_path} is not the parent of {path.name}: expected "
                    f"{diff.parent.name!r} (sha256 {diff.parent.sha256})"
                )
        else:
            parent_path, match = find_parent(diff, dirs, cache, visited)
        parent = open_node(
            parent_path, cache=cache, search_paths=dirs, _match=match, _visited=visited
        )
    except BaseException:
        diff.close()
        raise
    return DiffNode(diff, parent, _match)
