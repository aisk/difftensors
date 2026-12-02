"""Lossy mode "quant": uniform quantization of the delta to the parent.

The delta ``d = target - parent`` is quantized as ``q = rint(d / step)`` with
``step = s * rms(d)`` (or ``s * rms(parent)``), and stored as ``zigzag(q)`` in
int8 or int16. The restored tensor is ``parent + q * step`` rounded to the
tensor dtype. Encoder and decoder both reconstruct with :func:`dequantize`,
which uses only element-wise IEEE operations, so the result is bitwise
reproducible and its sha256 can be recorded and verified like any other.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .format import unzigzag, zigzag

SCHEME = "uniform"
REFS = ("delta", "weight")
MIN_NUMEL = 4096
DEFAULT_LOSSY = 0.25  # step scale used by a bare --lossy

# safetensors dtype -> (storage dtype, compute dtype)
_FLOAT = {"F16": (np.float16, np.float32), "F32": (np.float32, np.float64)}
# qbits -> (signed, unsigned) storage of q
_QINT = {8: (np.int8, np.uint8), 16: (np.int16, np.uint16)}


@dataclass
class Quantized:
    payload: bytes  # zigzag(q), before shuffling and compression
    qbits: int
    step: float  # exactly representable as float32
    rec: bytes  # restored tensor data
    err_sq: float  # sum((rec - target)^2)
    delta_sq: float  # sum((target - parent)^2)
    weight_sq: float  # sum(target^2)


def dequantize(payload: bytes, base: bytes, dtype: str, step: float, qbits: int) -> np.ndarray:
    """Restore a tensor from its quant payload and the parent data.

    Shared by encoder and decoder. Only element-wise operations are used
    (no sum/mean/dot, whose rounding depends on evaluation order).
    """
    storage, compute = _FLOAT[dtype]
    q = unzigzag(np.frombuffer(payload, _QINT[qbits][1]))
    b = np.frombuffer(base, storage).astype(compute)
    step_c = compute(np.float32(step))
    with np.errstate(over="ignore", invalid="ignore"):
        return (b + q.astype(compute) * step_c).astype(storage)


def _rms(x: np.ndarray) -> float:
    return math.sqrt(float(np.mean(np.square(x, dtype=np.float64))))


def quantize(
    target: bytes, base: bytes, dtype: str, shape: tuple[int, ...], s: float, ref: str
) -> Quantized | None:
    """Quantize ``target - base``, or return None if the tensor must stay lossless."""
    if dtype not in _FLOAT or len(shape) < 2 or math.prod(shape) < MIN_NUMEL:
        return None
    storage, compute = _FLOAT[dtype]
    t = np.frombuffer(target, storage).astype(compute)
    b = np.frombuffer(base, storage).astype(compute)
    if not (np.isfinite(t).all() and np.isfinite(b).all()):
        return None
    d = t - b

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        step = np.float32(s * _rms(d if ref == "delta" else b))
        if not np.isfinite(step) or step == 0:
            return None
        q = np.rint(d / compute(step))
    peak = np.abs(q).max()
    if peak <= 127:
        qbits = 8
    elif peak <= 32767:
        qbits = 16
    else:  # also catches NaN
        return None

    payload = zigzag(q.astype(_QINT[qbits][0])).tobytes()
    rec = dequantize(payload, base, dtype, float(step), qbits)
    if not np.isfinite(rec).all():
        return None

    t64 = t.astype(np.float64)
    err = rec.astype(np.float64) - t64
    d64 = t64 - b.astype(np.float64)
    return Quantized(
        payload=payload,
        qbits=qbits,
        step=float(step),
        rec=rec.tobytes(),
        err_sq=float(np.dot(err, err)),
        delta_sq=float(np.dot(d64, d64)),
        weight_sq=float(np.dot(t64, t64)),
    )
