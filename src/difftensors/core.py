"""Creating diffs and restoring full safetensors files from them."""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .errors import IntegrityError
from .format import (
    DEFAULT_LEVEL,
    MAGIC,
    SUFFIX,
    DiffEntry,
    ParentRef,
    build_index,
    encode_chunk,
    write_footer,
    xor_bytes,
)
from .hashing import HashCache, Identity
from .nodes import DiffNode, SafetensorsNode, open_node


@dataclass
class DiffStats:
    same: int = 0
    xor: int = 0
    raw: int = 0
    target_size: int = 0
    diff_size: int = 0
    raw_names: list[str] = field(default_factory=list)


def create_diff(
    base: str | Path,
    target: str | Path,
    output: str | Path | None = None,
    *,
    level: int = DEFAULT_LEVEL,
    search_paths: Iterable[str | Path] | None = None,
    cache: HashCache | None = None,
) -> DiffStats:
    """Write a diff turning ``base`` into ``target``.

    Both may be .safetensors or .difftensors files. ``output`` defaults to the
    target path with a .difftensors suffix.
    """
    cache = cache or HashCache()
    base, target = Path(base), Path(target)
    output = Path(output) if output is not None else target.with_suffix(SUFFIX)
    if output.resolve() in (base.resolve(), target.resolve()):
        raise ValueError("output would overwrite an input file")

    stats = DiffStats()
    entries: list[DiffEntry] = []
    tensor_hashes: dict[str, str] = {}
    target_sha = hashlib.sha256()

    with (
        open_node(base, cache=cache, search_paths=search_paths) as bn,
        open_node(target, cache=cache, search_paths=search_paths) as tn,
    ):
        if isinstance(tn, SafetensorsNode):
            tn.file.check_contiguous()
        base_identity = bn.identity()
        parent = ParentRef(name=base.name, sha256=base_identity.sha256, size=base_identity.size)

        prefix = struct.pack("<Q", len(tn.header_bytes)) + tn.header_bytes
        target_sha.update(prefix)
        stats.target_size = len(prefix)

        try:
            with open(output, "wb") as out:
                out.write(MAGIC)
                offset = len(MAGIC)
                for t in tn.tensors_by_offset():
                    data = tn.read(t.name)
                    target_sha.update(data)
                    stats.target_size += len(data)
                    digest = hashlib.sha256(data).hexdigest()
                    tensor_hashes[t.name] = digest

                    b = bn.tensors.get(t.name)
                    if b is not None and b.dtype == t.dtype and b.shape == t.shape:
                        base_digest = base_identity.tensors[t.name]
                        if base_digest == digest:
                            stats.same += 1
                            entries.append(DiffEntry(t.name, "same", digest))
                            continue
                        mode, payload = "xor", xor_bytes(data, bn.read(t.name))
                        stats.xor += 1
                    else:
                        mode, payload, base_digest = "raw", data, None
                        stats.raw += 1
                        stats.raw_names.append(t.name)

                    chunk = encode_chunk(payload, t.itemsize, level)
                    out.write(chunk)
                    entries.append(
                        DiffEntry(t.name, mode, digest, base_digest, offset, len(chunk))
                    )
                    offset += len(chunk)

                index = build_index(
                    parent, tn.header_bytes, stats.target_size, target_sha.hexdigest(), entries
                )
                write_footer(out, index)
                stats.diff_size = out.tell()
        except BaseException:
            output.unlink(missing_ok=True)
            raise

    if isinstance(tn, SafetensorsNode):
        # The target was fully hashed anyway; cache it so it can be found as a parent cheaply.
        cache.put(target, Identity(target_sha.hexdigest(), stats.target_size, tensor_hashes))
    return stats


def apply_diff(
    diff: str | Path,
    output: str | Path | None = None,
    *,
    base: str | Path | None = None,
    search_paths: Iterable[str | Path] | None = None,
    cache: HashCache | None = None,
) -> Path:
    """Restore the full safetensors file described by ``diff``.

    The parent chain is located automatically unless ``base`` is given. The
    result is verified against the recorded sha256. ``output`` defaults to the
    diff path with a .safetensors suffix.
    """
    cache = cache or HashCache()
    diff = Path(diff)
    output = Path(output) if output is not None else diff.with_suffix(".safetensors")
    if output.resolve() == diff.resolve():
        raise ValueError("output would overwrite the diff")

    with open_node(diff, cache=cache, search_paths=search_paths, base=base) as node:
        if not isinstance(node, DiffNode):
            raise ValueError(f"{diff} is not a difftensors file")
        expected = node.identity()
        sha = hashlib.sha256()
        try:
            with open(output, "wb") as out:
                prefix = struct.pack("<Q", len(node.header_bytes)) + node.header_bytes
                out.write(prefix)
                sha.update(prefix)
                for t in node.tensors_by_offset():
                    data = node.read(t.name)
                    if len(data) != t.nbytes:
                        raise IntegrityError(f"size mismatch for tensor {t.name!r}")
                    out.write(data)
                    sha.update(data)
            if sha.hexdigest() != expected.sha256:
                raise IntegrityError(f"sha256 mismatch for {output}")
        except BaseException:
            output.unlink(missing_ok=True)
            raise

    cache.put(output, expected)
    return output
