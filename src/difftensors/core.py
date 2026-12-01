"""Lossless diff between two safetensors files.

Diff file layout::

    MAGIC | chunk ... chunk | index (JSON, utf-8) | index length (u64 LE) | MAGIC

Each chunk is a zstd frame holding byte-shuffled tensor bytes: either
``target XOR base`` (mode "xor") or the raw target bytes (mode "raw").
Tensors identical to the base are stored as mode "same" with no chunk.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from compression import zstd
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .safetensors_io import SafetensorsFile, TensorInfo

MAGIC = b"DIFFTNS1"
FORMAT_VERSION = 1
DEFAULT_LEVEL = 3


@dataclass
class DiffStats:
    same: int = 0
    xor: int = 0
    raw: int = 0
    target_size: int = 0
    diff_size: int = 0
    raw_names: list[str] = field(default_factory=list)


def _shuffle(buf: bytes, itemsize: int) -> bytes:
    """Group the i-th byte of every element together, which compresses much better."""
    if itemsize <= 1 or len(buf) % itemsize:
        return buf
    return np.frombuffer(buf, np.uint8).reshape(-1, itemsize).T.tobytes()


def _unshuffle(buf: bytes, itemsize: int) -> bytes:
    if itemsize <= 1 or len(buf) % itemsize:
        return buf
    return np.frombuffer(buf, np.uint8).reshape(itemsize, -1).T.tobytes()


def _xor(a: bytes, b: bytes) -> np.ndarray:
    return np.bitwise_xor(np.frombuffer(a, np.uint8), np.frombuffer(b, np.uint8))


def _compatible(t: TensorInfo, b: TensorInfo | None) -> bool:
    return b is not None and b.dtype == t.dtype and b.shape == t.shape


def create_diff(
    base: str | Path,
    target: str | Path,
    output: str | Path,
    level: int = DEFAULT_LEVEL,
) -> DiffStats:
    """Write a diff that turns ``base`` into ``target`` when applied with :func:`apply_diff`."""
    stats = DiffStats()
    entries = []
    target_sha = hashlib.sha256()

    with SafetensorsFile(base) as bf, SafetensorsFile(target) as tf, open(output, "wb") as out:
        tf.check_contiguous()
        header_prefix = struct.pack("<Q", len(tf.header_bytes)) + tf.header_bytes
        target_sha.update(header_prefix)
        stats.target_size = len(header_prefix) + tf.data_size

        out.write(MAGIC)
        offset = len(MAGIC)
        for t in tf.tensors_by_offset():
            data = tf.read(t)
            target_sha.update(data)
            b = bf.tensors.get(t.name)
            if _compatible(t, b):
                diff = _xor(data, bf.read(b))
                if not diff.any():
                    stats.same += 1
                    entries.append({"name": t.name, "mode": "same"})
                    continue
                mode, payload = "xor", diff.tobytes()
                stats.xor += 1
            else:
                mode, payload = "raw", data
                stats.raw += 1
                stats.raw_names.append(t.name)

            chunk = zstd.compress(_shuffle(payload, t.itemsize), level=level)
            out.write(chunk)
            entries.append(
                {"name": t.name, "mode": mode, "offset": offset, "length": len(chunk)}
            )
            offset += len(chunk)

        index = {
            "format_version": FORMAT_VERSION,
            "target_header": tf.header_bytes.decode("utf-8"),
            "target_size": stats.target_size,
            "target_sha256": target_sha.hexdigest(),
            "tensors": entries,
        }
        index_bytes = json.dumps(index, ensure_ascii=False).encode("utf-8")
        out.write(index_bytes)
        out.write(struct.pack("<Q", len(index_bytes)))
        out.write(MAGIC)
        stats.diff_size = out.tell()

    return stats


def _read_index(f) -> dict:
    f.seek(0, os.SEEK_END)
    size = f.tell()
    if size < 2 * len(MAGIC) + 8:
        raise ValueError("not a difftensors file")
    f.seek(size - len(MAGIC) - 8)
    (index_len,) = struct.unpack("<Q", f.read(8))
    if f.read(len(MAGIC)) != MAGIC:
        raise ValueError("not a difftensors file")
    f.seek(0)
    if f.read(len(MAGIC)) != MAGIC:
        raise ValueError("not a difftensors file")
    f.seek(size - len(MAGIC) - 8 - index_len)
    index = json.loads(f.read(index_len))
    if index.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"unsupported format version {index.get('format_version')}")
    return index


def apply_diff(base: str | Path, diff: str | Path, output: str | Path) -> None:
    """Rebuild the target file from ``base`` and a diff; verifies the result by sha256."""
    output = Path(output)
    with SafetensorsFile(base) as bf, open(diff, "rb") as df:
        index = _read_index(df)
        header_bytes = index["target_header"].encode("utf-8")
        header = json.loads(header_bytes)
        header.pop("__metadata__", None)

        sha = hashlib.sha256()
        try:
            with open(output, "wb") as out:
                prefix = struct.pack("<Q", len(header_bytes)) + header_bytes
                out.write(prefix)
                sha.update(prefix)
                for entry in index["tensors"]:
                    name, mode = entry["name"], entry["mode"]
                    info = header[name]
                    t = TensorInfo(
                        name=name,
                        dtype=info["dtype"],
                        shape=tuple(info["shape"]),
                        begin=info["data_offsets"][0],
                        end=info["data_offsets"][1],
                    )
                    if mode != "raw":
                        b = bf.tensors.get(name)
                        if not _compatible(t, b):
                            raise ValueError(f"base is missing compatible tensor {name!r}")
                        base_data = bf.read(b)

                    if mode == "same":
                        data = base_data
                    else:
                        df.seek(entry["offset"])
                        payload = _unshuffle(
                            zstd.decompress(df.read(entry["length"])), t.itemsize
                        )
                        if mode == "xor":
                            data = _xor(payload, base_data).tobytes()
                        elif mode == "raw":
                            data = payload
                        else:
                            raise ValueError(f"unknown mode {mode!r} for {name!r}")

                    if len(data) != t.end - t.begin:
                        raise ValueError(f"size mismatch for tensor {name!r}")
                    out.write(data)
                    sha.update(data)

            if sha.hexdigest() != index["target_sha256"]:
                raise ValueError("sha256 mismatch: wrong base model or corrupted diff")
        except BaseException:
            output.unlink(missing_ok=True)
            raise
