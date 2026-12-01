import hashlib
import json
import struct

import numpy as np
import pytest

from difftensors import apply_diff, create_diff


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


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def models(tmp_path):
    rng = np.random.default_rng(0)
    w1 = rng.standard_normal((64, 32)).astype(np.float16)
    w2 = rng.standard_normal((128,)).astype(np.float32)
    bf = rng.integers(0, 2**16, (16, 16), dtype=np.uint16)  # stand-in for bf16 bits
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
    base_path, target_path = tmp_path / "base.safetensors", tmp_path / "target.safetensors"
    write_safetensors(base_path, base)
    write_safetensors(target_path, target, metadata={"name": "finetune ✓"})
    return base_path, target_path


def test_roundtrip(models, tmp_path):
    base_path, target_path = models
    diff_path = tmp_path / "x.stdiff"
    out_path = tmp_path / "restored.safetensors"

    stats = create_diff(base_path, target_path, diff_path)
    assert stats.same == 1
    assert stats.xor == 3
    assert sorted(stats.raw_names) == ["dtype_changed", "empty", "new"]

    apply_diff(base_path, diff_path, out_path)
    assert sha(out_path) == sha(target_path)


def test_wrong_base_fails(models, tmp_path):
    base_path, target_path = models
    diff_path = tmp_path / "x.stdiff"
    out_path = tmp_path / "restored.safetensors"
    create_diff(base_path, target_path, diff_path)

    other = tmp_path / "other.safetensors"
    data = bytearray(base_path.read_bytes())
    (header_len,) = struct.unpack("<Q", data[:8])
    data[8 + header_len] ^= 0xFF  # first byte of "unet.w1", used via xor
    other.write_bytes(bytes(data))

    with pytest.raises(ValueError):
        apply_diff(other, diff_path, out_path)
    assert not out_path.exists()


def test_cli(models, tmp_path, capsys):
    from difftensors import main

    base_path, target_path = models
    diff_path = tmp_path / "x.stdiff"
    out_path = tmp_path / "restored.safetensors"
    main(["diff", str(base_path), str(target_path), "-o", str(diff_path)])
    main(["apply", str(base_path), str(diff_path), "-o", str(out_path)])
    assert sha(out_path) == sha(target_path)
    assert "sha256 verified" in capsys.readouterr().out
