"""The .difftensors file format.

Layout::

    MAGIC | chunk ... chunk | index (JSON, utf-8) | index length (u64 LE) | MAGIC

Each chunk is a zstd frame holding byte-shuffled tensor bytes: either
``zigzag(target - parent)`` (mode "sub", element-wise integer subtraction on
the raw bit patterns, read as a signed integer of the same width), the raw
target bytes (mode "raw"), or ``zigzag(q)`` for a quantized delta (lossy mode
"quant", see :mod:`difftensors.quant`). Tensors identical to the parent are
stored as mode "same" with no chunk.

The index records the parent (file sha256, plus per-tensor sha256 for every
tensor taken from it), and the target's original header and hashes, so the
target can be rebuilt byte-for-byte and used as the parent of other diffs.
"""

from __future__ import annotations

import json
import mmap
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    from compression import zstd
except ImportError:  # Python < 3.14
    from backports import zstd

from .hashing import Identity
from .safetensors_io import TensorInfo, parse_header

MAGIC = b"DIFFTNS1"
FORMAT_VERSION = 1
SUFFIX = ".difftensors"
DEFAULT_LEVEL = 3

MODES = ("same", "sub", "quant", "raw")


@dataclass(frozen=True)
class ParentRef:
    name: str  # file name hint used when searching
    sha256: str  # sha256 of the whole (restored) parent file
    size: int


@dataclass(frozen=True)
class DiffEntry:
    name: str
    mode: str
    sha256: str  # sha256 of the (restored) target tensor data
    base_sha256: str | None = None  # sha256 of the parent tensor data, for "sub"/"quant"
    offset: int | None = None
    length: int | None = None
    step: float | None = None  # quantization step (a float32 value), for "quant"
    qbits: int | None = None  # 8 or 16, for "quant"

    @property
    def parent_sha256(self) -> str | None:
        """Hash the parent tensor must have, or None if the parent is not used."""
        if self.mode == "same":
            return self.sha256
        if self.mode in ("sub", "quant"):
            return self.base_sha256
        return None

    def to_json(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


def shuffle(buf: bytes, itemsize: int) -> bytes:
    """Group the i-th byte of every element together, which compresses much better."""
    if itemsize <= 1 or len(buf) % itemsize:
        return buf
    return np.frombuffer(buf, np.uint8).reshape(-1, itemsize).T.tobytes()


def unshuffle(buf: bytes, itemsize: int) -> bytes:
    if itemsize <= 1 or len(buf) % itemsize:
        return buf
    return np.frombuffer(buf, np.uint8).reshape(itemsize, -1).T.tobytes()


_UINT = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}
_INT = {1: np.int8, 2: np.int16, 4: np.int32, 8: np.int64}


def _as_uint(buf: bytes, itemsize: int) -> np.ndarray:
    if len(buf) % itemsize:
        itemsize = 1
    return np.frombuffer(buf, _UINT.get(itemsize, np.uint8))


def zigzag(s: np.ndarray) -> np.ndarray:
    """Map signed integers 0, -1, 1, -2, ... to unsigned 0, 1, 2, 3, ...

    Small magnitudes of either sign get small codes, so the high bytes are zero.
    """
    bits = s.dtype.itemsize * 8
    u = s.view(_UINT[s.dtype.itemsize])
    sign = (s >> (bits - 1)).view(u.dtype)  # all ones for negative values
    return (u << 1) ^ sign


def unzigzag(u: np.ndarray) -> np.ndarray:
    """Inverse of :func:`zigzag`."""
    # (u & 1) * max is 0 or all ones, without overflowing.
    s = (u >> 1) ^ ((u & 1) * np.iinfo(u.dtype).max)
    return s.view(_INT[u.dtype.itemsize])


def delta_encode(a: bytes, b: bytes, itemsize: int) -> bytes:
    """zigzag(a - b) per element, with a - b taken modulo 2**bits and read as signed.

    Fine-tuned weights are close to the parent, so their bit patterns are
    close as integers too; the difference is small and compresses well.
    """
    if len(a) != len(b):
        raise ValueError("operands differ in length")
    ua = _as_uint(a, itemsize)
    d = ua - _as_uint(b, itemsize)
    return zigzag(d.view(_INT[ua.dtype.itemsize])).tobytes()


def delta_decode(payload: bytes, b: bytes, itemsize: int) -> bytes:
    """Inverse of :func:`delta_encode`: returns ``a`` given the payload and ``b``."""
    if len(payload) != len(b):
        raise ValueError("operands differ in length")
    u = _as_uint(payload, itemsize)
    return (unzigzag(u).view(u.dtype) + _as_uint(b, itemsize)).tobytes()


def encode_chunk(payload: bytes, itemsize: int, level: int) -> bytes:
    return zstd.compress(shuffle(payload, itemsize), level=level)


def decode_chunk(chunk: bytes, itemsize: int) -> bytes:
    return unshuffle(zstd.decompress(chunk), itemsize)


def is_difftensors(path: str | Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(len(MAGIC)) == MAGIC
    except OSError:
        return False


def build_index(
    parent: ParentRef,
    target_header: bytes,
    target_size: int,
    target_sha256: str,
    entries: list[DiffEntry],
    lossy: dict | None = None,
) -> bytes:
    index = {
        "format_version": FORMAT_VERSION,
        "parent": parent.__dict__,
        "target": {
            "header": target_header.decode("utf-8"),
            "size": target_size,
            "sha256": target_sha256,
        },
        "tensors": [e.to_json() for e in entries],
    }
    if lossy is not None:
        index["lossy"] = lossy
    return json.dumps(index, ensure_ascii=False).encode("utf-8")


def write_footer(out, index_bytes: bytes) -> None:
    out.write(index_bytes)
    out.write(struct.pack("<Q", len(index_bytes)))
    out.write(MAGIC)


class DiffFile:
    """Read access to a .difftensors file. Does not need the parent."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._mmap = None
        self._file = open(self.path, "rb")
        try:
            self._mmap = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            self._parse()
        except Exception:
            self.close()
            raise

    def _parse(self) -> None:
        mm = self._mmap
        n = len(MAGIC)
        if len(mm) < 2 * n + 8 or mm[:n] != MAGIC or mm[-n:] != MAGIC:
            raise ValueError(f"{self.path}: not a difftensors file")
        (index_len,) = struct.unpack("<Q", mm[-n - 8 : -n])
        index_start = len(mm) - n - 8 - index_len
        if index_start < n:
            raise ValueError(f"{self.path}: invalid index length")
        index = json.loads(mm[index_start : len(mm) - n - 8])
        if index.get("format_version") != FORMAT_VERSION:
            raise ValueError(
                f"{self.path}: unsupported format version {index.get('format_version')}"
            )

        self.parent = ParentRef(**index["parent"])
        target = index["target"]
        self.header_bytes: bytes = target["header"].encode("utf-8")
        self.target_size: int = target["size"]
        self.target_sha256: str = target["sha256"]
        # Lossy parameters and the sha256 of the original target; None if lossless.
        self.lossy: dict | None = index.get("lossy")
        self.metadata, self.tensors = parse_header(self.header_bytes)
        self.entries: dict[str, DiffEntry] = {}
        for raw in index["tensors"]:
            entry = DiffEntry(**raw)
            if entry.mode not in MODES:
                raise ValueError(f"{self.path}: unknown mode {entry.mode!r}")
            self.entries[entry.name] = entry
        if self.entries.keys() != self.tensors.keys():
            raise ValueError(f"{self.path}: index does not match target header")

    def identity(self) -> Identity:
        """Identity of the restored target."""
        return Identity(
            sha256=self.target_sha256,
            size=self.target_size,
            tensors={name: e.sha256 for name, e in self.entries.items()},
        )

    def needed_parent_tensors(self) -> dict[str, str]:
        """Tensor name -> sha256 the parent must provide."""
        needed = {}
        for name, e in self.entries.items():
            h = e.parent_sha256
            if h is not None:
                needed[name] = h
        return needed

    def decode(self, entry: DiffEntry, info: TensorInfo) -> bytes:
        """Decompressed payload of a "sub", "quant" or "raw" entry."""
        chunk = self._mmap[entry.offset : entry.offset + entry.length]
        itemsize = entry.qbits // 8 if entry.mode == "quant" else info.itemsize
        return decode_chunk(chunk, itemsize)

    def close(self) -> None:
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None
        self._file.close()

    def __enter__(self) -> DiffFile:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
