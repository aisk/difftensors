import json
import struct

import numpy as np
import pytest


def write_safetensors(path, tensors, metadata=None):
    """tensors: dict name -> (dtype_str, np.ndarray)"""
    header = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    blobs = []
    offset = 0
    for name, (dtype, arr) in tensors.items():
        data = arr.tobytes()
        header[name] = {
            "dtype": dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(data)],
        }
        blobs.append(data)
        offset += len(data)
    header_bytes = json.dumps(header).encode()
    header_bytes += b" " * (-len(header_bytes) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for b in blobs:
            f.write(b)


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    monkeypatch.setenv("DIFFTENSORS_CACHE", str(tmp_path / "cache" / "hashes.json"))
    monkeypatch.delenv("DIFFTENSORS_PATH", raising=False)


def make_models(rng):
    w1 = rng.standard_normal((64, 32)).astype(np.float16)
    w2 = rng.standard_normal((128,)).astype(np.float32)
    bf = rng.integers(0, 2**16, (16, 16), dtype=np.uint16)  # bf16 bit patterns
    vae = rng.standard_normal((32, 8)).astype(np.float16)
    base = {
        "unet.w1": ("F16", w1),
        "unet.w2": ("F32", w2),
        "unet.bf": ("BF16", bf),
        "vae.w": ("F16", vae),
        "removed": ("F16", w1[:4]),
        "dtype_changed": ("F32", w2),
    }
    target = {
        "vae.w": ("F16", vae),  # identical
        "unet.w1": ("F16", (w1 + np.float16(0.01) * w1).astype(np.float16)),
        "unet.w2": ("F32", w2 * np.float32(1.001)),
        "unet.bf": ("BF16", bf ^ np.uint16(1)),
        "new": ("F16", rng.standard_normal((10,)).astype(np.float16)),
        "dtype_changed": ("F16", w2.astype(np.float16)),
        "empty": ("F32", np.zeros((0, 3), np.float32)),
    }
    return base, target


@pytest.fixture
def models(tmp_path):
    base, target = make_models(np.random.default_rng(0))
    d = tmp_path / "models"
    d.mkdir()
    base_path, target_path = d / "base.safetensors", d / "target.safetensors"
    write_safetensors(base_path, base)
    write_safetensors(target_path, target, metadata={"name": "finetune ✓"})
    return base_path, target_path, base, target
