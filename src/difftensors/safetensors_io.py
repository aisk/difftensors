"""Minimal safetensors reader that works on raw bytes (no torch required)."""

from __future__ import annotations

import json
import mmap
import struct
from dataclasses import dataclass
from pathlib import Path

DTYPE_ITEMSIZE = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: str
    shape: tuple[int, ...]
    begin: int  # relative to the start of the data region
    end: int

    @property
    def itemsize(self) -> int:
        return DTYPE_ITEMSIZE.get(self.dtype, 1)

    @property
    def nbytes(self) -> int:
        return self.end - self.begin


def parse_header(header_bytes: bytes) -> tuple[dict[str, str] | None, dict[str, TensorInfo]]:
    header = json.loads(header_bytes)
    metadata = header.pop("__metadata__", None)
    tensors = {}
    for name, info in header.items():
        begin, end = info["data_offsets"]
        tensors[name] = TensorInfo(
            name=name, dtype=info["dtype"], shape=tuple(info["shape"]), begin=begin, end=end
        )
    return metadata, tensors


def sorted_by_offset(tensors: dict[str, TensorInfo]) -> list[TensorInfo]:
    return sorted(tensors.values(), key=lambda t: (t.begin, t.end))


class SafetensorsFile:
    """Memory-mapped safetensors file giving access to raw tensor bytes."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._mmap = None
        self._file = open(self.path, "rb")
        try:
            self._mmap = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            size = len(self._mmap)
            if size < 8:
                raise ValueError(f"{self.path}: file too small to be safetensors")
            (header_len,) = struct.unpack("<Q", self._mmap[:8])
            if 8 + header_len > size:
                raise ValueError(f"{self.path}: invalid header length")
            self.header_bytes: bytes = self._mmap[8 : 8 + header_len]
            self.data_start = 8 + header_len
            self.data_size = size - self.data_start
            self.metadata, self.tensors = parse_header(self.header_bytes)
        except Exception:
            self.close()
            raise

    @property
    def size(self) -> int:
        return self.data_start + self.data_size

    def read(self, info: TensorInfo) -> bytes:
        return self.read_data(info.begin, info.end)

    def read_data(self, begin: int, end: int) -> bytes:
        """Read a byte range relative to the start of the data region."""
        return self._mmap[self.data_start + begin : self.data_start + end]

    def prefix(self) -> bytes:
        """The length field plus the JSON header, i.e. everything before the data region."""
        return self._mmap[: self.data_start]

    def tensors_by_offset(self) -> list[TensorInfo]:
        return sorted_by_offset(self.tensors)

    def check_contiguous(self) -> None:
        """Ensure tensors tile the data region exactly, so it can be rebuilt byte-for-byte."""
        pos = 0
        for t in self.tensors_by_offset():
            if t.begin != pos or t.end < t.begin:
                raise ValueError(
                    f"{self.path}: unsupported layout, tensor {t.name!r} "
                    f"starts at {t.begin}, expected {pos}"
                )
            pos = t.end
        if pos != self.data_size:
            raise ValueError(
                f"{self.path}: unsupported layout, {self.data_size - pos} trailing bytes"
            )

    def close(self) -> None:
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None
        self._file.close()

    def __enter__(self) -> SafetensorsFile:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
