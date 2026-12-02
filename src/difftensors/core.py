"""Creating diffs and restoring full safetensors files from them."""

from __future__ import annotations

import hashlib
import math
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
    delta_encode,
    encode_chunk,
    write_footer,
)
from .hashing import HashCache, Identity
from .nodes import DiffNode, SafetensorsNode, open_node
from .parallel import ordered_map
from .quant import DEFAULT_LOSSY, REFS, SCHEME, quantize
from .safetensors_io import TensorInfo


@dataclass
class DiffStats:
    same: int = 0
    sub: int = 0
    quant: int = 0
    raw: int = 0
    target_size: int = 0
    diff_size: int = 0
    raw_names: list[str] = field(default_factory=list)
    # Distortion of lossily stored tensors (float64 sums over all of them).
    err_sq: float = 0.0  # sum((restored - target)^2)
    delta_sq: float = 0.0  # sum((target - parent)^2)
    weight_sq: float = 0.0  # sum(target^2)
    worst_name: str | None = None  # tensor with the largest per-tensor delta_error
    worst_delta_error: float = 0.0

    @property
    def delta_error(self) -> float:
        """Relative RMS error w.r.t. the fine-tune delta (1.0 == reverting to the parent)."""
        return math.sqrt(self.err_sq / self.delta_sq) if self.delta_sq else 0.0

    @property
    def weight_error(self) -> float:
        """Relative RMS error w.r.t. the target weights."""
        return math.sqrt(self.err_sq / self.weight_sq) if self.weight_sq else 0.0

    def add_distortion(self, name: str, err_sq: float, delta_sq: float, weight_sq: float) -> None:
        self.err_sq += err_sq
        self.delta_sq += delta_sq
        self.weight_sq += weight_sq
        e = math.sqrt(err_sq / delta_sq) if delta_sq else 0.0
        if self.worst_name is None or e > self.worst_delta_error:
            self.worst_name, self.worst_delta_error = name, e


@dataclass
class _Encoded:
    info: TensorInfo
    data: bytes  # restored tensor data, for the whole-file hash
    digest: str
    mode: str
    base_digest: str | None = None
    chunk: bytes | None = None
    source: bytes | None = None  # original target data, if it differs from ``data``
    step: float | None = None
    qbits: int | None = None
    distortion: tuple[float, float, float] | None = None  # err_sq, delta_sq, weight_sq


def create_diff(
    base: str | Path,
    target: str | Path,
    output: str | Path | None = None,
    *,
    level: int = DEFAULT_LEVEL,
    threads: int | None = None,
    search_paths: Iterable[str | Path] | None = None,
    cache: HashCache | None = None,
    lossy: float | None = DEFAULT_LOSSY,
    lossy_ref: str = "delta",
) -> DiffStats:
    """Write a diff turning ``base`` into ``target``.

    Both may be .safetensors or .difftensors files. ``output`` defaults to the
    target path with a .difftensors suffix. ``threads`` defaults to the CPU count.

    By default the delta of large F16/F32 tensors is quantized with step
    ``lossy * rms(delta)`` (or ``lossy * rms(parent)`` with ``lossy_ref="weight"``),
    and the diff restores a deterministic, verified reconstruction instead of
    the exact target. ``lossy=None`` makes a lossless diff that restores the
    target byte for byte.
    """
    if lossy is not None and not (math.isfinite(lossy) and lossy > 0):
        raise ValueError("lossy must be a positive number")
    if lossy_ref not in REFS:
        raise ValueError(f"lossy_ref must be one of {REFS}")
    cache = cache or HashCache()
    base, target = Path(base), Path(target)
    output = Path(output) if output is not None else target.with_suffix(SUFFIX)
    if output.resolve() in (base.resolve(), target.resolve()):
        raise ValueError("output would overwrite an input file")

    stats = DiffStats()
    entries: list[DiffEntry] = []
    tensor_hashes: dict[str, str] = {}
    target_sha = hashlib.sha256()
    source_sha = hashlib.sha256()  # original target file; differs from target_sha if lossy

    with (
        open_node(base, cache=cache, search_paths=search_paths) as bn,
        open_node(target, cache=cache, search_paths=search_paths) as tn,
    ):
        if isinstance(tn, SafetensorsNode):
            tn.file.check_contiguous()
        base_identity = bn.identity()
        parent = ParentRef(name=base.name, sha256=base_identity.sha256, size=base_identity.size)

        def encode(t: TensorInfo) -> _Encoded:
            data = tn.read(t.name)
            digest = hashlib.sha256(data).hexdigest()
            b = bn.tensors.get(t.name)
            if b is None or b.dtype != t.dtype or b.shape != t.shape:
                return _Encoded(t, data, digest, "raw", None, encode_chunk(data, t.itemsize, level))
            base_digest = base_identity.tensors[t.name]
            if base_digest == digest:
                return _Encoded(t, data, digest, "same")
            base_data = bn.read(t.name)
            if lossy is not None:
                qz = quantize(data, base_data, t.dtype, t.shape, lossy, lossy_ref)
                if qz is not None:
                    distortion = (qz.err_sq, qz.delta_sq, qz.weight_sq)
                    if qz.rec == base_data:  # e.g. every q == 0
                        return _Encoded(
                            t, base_data, base_digest, "same", source=data, distortion=distortion
                        )
                    return _Encoded(
                        t,
                        qz.rec,
                        hashlib.sha256(qz.rec).hexdigest(),
                        "quant",
                        base_digest,
                        encode_chunk(qz.payload, qz.qbits // 8, level),
                        source=data,
                        step=qz.step,
                        qbits=qz.qbits,
                        distortion=distortion,
                    )
            payload = delta_encode(data, base_data, t.itemsize)
            return _Encoded(
                t, data, digest, "sub", base_digest, encode_chunk(payload, t.itemsize, level)
            )

        prefix = struct.pack("<Q", len(tn.header_bytes)) + tn.header_bytes
        target_sha.update(prefix)
        source_sha.update(prefix)
        stats.target_size = len(prefix)

        try:
            with open(output, "wb") as out:
                out.write(MAGIC)
                offset = len(MAGIC)
                for e in ordered_map(encode, tn.tensors_by_offset(), threads):
                    name = e.info.name
                    target_sha.update(e.data)
                    if lossy is not None:
                        source_sha.update(e.data if e.source is None else e.source)
                    if e.distortion is not None:
                        stats.add_distortion(name, *e.distortion)
                    stats.target_size += len(e.data)
                    tensor_hashes[name] = e.digest
                    setattr(stats, e.mode, getattr(stats, e.mode) + 1)
                    if e.mode == "raw":
                        stats.raw_names.append(name)
                    if e.chunk is None:
                        entries.append(DiffEntry(name, e.mode, e.digest))
                        continue
                    out.write(e.chunk)
                    entries.append(
                        DiffEntry(
                            name,
                            e.mode,
                            e.digest,
                            e.base_digest,
                            offset,
                            len(e.chunk),
                            e.step,
                            e.qbits,
                        )
                    )
                    offset += len(e.chunk)

                lossy_info = None
                if lossy is not None:
                    lossy_info = {
                        "scheme": SCHEME,
                        "s": lossy,
                        "ref": lossy_ref,
                        "source_sha256": source_sha.hexdigest(),
                    }
                index = build_index(
                    parent,
                    tn.header_bytes,
                    stats.target_size,
                    target_sha.hexdigest(),
                    entries,
                    lossy_info,
                )
                write_footer(out, index)
                stats.diff_size = out.tell()
        except BaseException:
            output.unlink(missing_ok=True)
            raise

    if lossy is None and isinstance(tn, SafetensorsNode):
        # The target was fully hashed anyway; cache it so it can be found as a parent cheaply.
        # Not when lossy: the recorded hashes are those of the reconstruction, not this file.
        cache.put(target, Identity(target_sha.hexdigest(), stats.target_size, tensor_hashes))
    return stats


def apply_diff(
    diff: str | Path,
    output: str | Path | None = None,
    *,
    base: str | Path | None = None,
    threads: int | None = None,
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
                tensors = node.tensors_by_offset()
                for t, data in zip(
                    tensors, ordered_map(lambda t: node.read(t.name), tensors, threads)
                ):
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
