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


class SafetensorsFile:
    """Memory-mapped safetensors file giving access to raw tensor bytes."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._file = open(self.path, "rb")
        try:
            self._mmap = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        except Exception:
            self._file.close()
            raise
        size = len(self._mmap)
        if size < 8:
            self.close()
            raise ValueError(f"{self.path}: file too small to be safetensors")
        (header_len,) = struct.unpack("<Q", self._mmap[:8])
        if 8 + header_len > size:
            self.close()
            raise ValueError(f"{self.path}: invalid header length")
        self.header_bytes: bytes = self._mmap[8 : 8 + header_len]
        self.data_start = 8 + header_len
        self.data_size = size - self.data_start

        header = json.loads(self.header_bytes)
        self.metadata: dict[str, str] | None = header.pop("__metadata__", None)
        self.tensors: dict[str, TensorInfo] = {}
        for name, info in header.items():
            begin, end = info["data_offsets"]
            self.tensors[name] = TensorInfo(
                name=name,
                dtype=info["dtype"],
                shape=tuple(info["shape"]),
                begin=begin,
                end=end,
            )

    def read(self, info: TensorInfo) -> bytes:
        return self._mmap[self.data_start + info.begin : self.data_start + info.end]

    def tensors_by_offset(self) -> list[TensorInfo]:
        return sorted(self.tensors.values(), key=lambda t: (t.begin, t.end))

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
        if getattr(self, "_mmap", None) is not None:
            self._mmap.close()
            self._mmap = None
        self._file.close()

    def __enter__(self) -> SafetensorsFile:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
