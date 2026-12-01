"""Turn raw tensor bytes into numpy arrays or torch tensors."""

from __future__ import annotations

from typing import Any

import numpy as np

from .safetensors_io import TensorInfo

_NP_DTYPES = {
    "BOOL": np.bool_,
    "U8": np.uint8,
    "I8": np.int8,
    "U16": np.uint16,
    "I16": np.int16,
    "F16": np.float16,
    "U32": np.uint32,
    "I32": np.int32,
    "F32": np.float32,
    "U64": np.uint64,
    "I64": np.int64,
    "F64": np.float64,
}

FRAMEWORKS = {"pt": "pt", "torch": "pt", "np": "np", "numpy": "np"}


def to_numpy(data: bytes, info: TensorInfo) -> np.ndarray:
    dtype = _NP_DTYPES.get(info.dtype)
    if dtype is None:
        raise TypeError(f"dtype {info.dtype} is not supported by numpy, use framework='pt'")
    return np.frombuffer(bytearray(data), dtype=dtype).reshape(info.shape)


def to_torch(data: bytes, info: TensorInfo, device: Any = "cpu") -> Any:
    import torch

    dtypes = {
        "BOOL": torch.bool,
        "U8": torch.uint8,
        "I8": torch.int8,
        "F8_E4M3": torch.float8_e4m3fn,
        "F8_E5M2": torch.float8_e5m2,
        "U16": torch.uint16,
        "I16": torch.int16,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "U32": torch.uint32,
        "I32": torch.int32,
        "F32": torch.float32,
        "U64": torch.uint64,
        "I64": torch.int64,
        "F64": torch.float64,
    }
    dtype = dtypes.get(info.dtype)
    if dtype is None:
        raise TypeError(f"unsupported dtype {info.dtype}")
    if data:
        t = torch.frombuffer(bytearray(data), dtype=torch.uint8)
    else:
        t = torch.empty(0, dtype=torch.uint8)
    t = t.view(dtype).reshape(info.shape)
    if str(device) != "cpu":
        t = t.to(device)
    return t
