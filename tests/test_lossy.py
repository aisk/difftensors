import hashlib
import math

import numpy as np
import pytest
from conftest import write_safetensors

from difftensors import DEFAULT_LOSSY, HashCache, apply_diff, create_diff, main, resolve_chain
from difftensors.format import DiffFile
from difftensors.safetensors_io import SafetensorsFile

QUANT = ("f16.big", "f32.big", "f32.outlier")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_all(path):
    with SafetensorsFile(path) as f:
        return {name: (t.dtype, f.read(t)) for name, t in f.tensors.items()}


def make_lossy_models(rng):
    def normal(shape, dtype, scale=0.05):
        return (rng.standard_normal(shape) * scale).astype(dtype)

    base = {
        "f16.big": ("F16", normal((128, 64), np.float16)),
        "f32.big": ("F32", normal((64, 128), np.float32)),
        "f32.outlier": ("F32", normal((64, 128), np.float32)),
        "f16.small": ("F16", normal((16, 16), np.float16)),
        "f16.vec": ("F16", normal((8192,), np.float16)),
        "bf.big": ("BF16", rng.integers(0, 2**16, (128, 64), dtype=np.uint16)),
        "f16.inf": ("F16", normal((128, 64), np.float16)),
        "same": ("F32", normal((64, 64), np.float32)),
    }
    target = {}
    for name, (dtype, arr) in base.items():
        if dtype == "BF16":
            target[name] = (dtype, arr ^ np.uint16(1))
        elif name == "same":
            target[name] = (dtype, arr)
        else:
            noise = rng.standard_normal(arr.shape) * 1e-3
            target[name] = (dtype, (arr + noise).astype(arr.dtype))
    outlier = target["f32.outlier"][1].copy()
    outlier[0, 0] += 1.0  # ~1000x the noise level -> needs int16
    target["f32.outlier"] = ("F32", outlier)
    inf = target["f16.inf"][1].copy()
    inf[3, 3] = np.inf
    target["f16.inf"] = ("F16", inf)
    return base, target


@pytest.fixture
def lossy_models(tmp_path):
    base, target = make_lossy_models(np.random.default_rng(1))
    d = tmp_path / "models"
    d.mkdir()
    base_path, target_path = d / "base.safetensors", d / "target.safetensors"
    write_safetensors(base_path, base)
    write_safetensors(target_path, target, metadata={"name": "lossy"})
    return base_path, target_path, base, target


def delta_error(rec, t, b):
    rec, t, b = (x.astype(np.float64) for x in (rec, t, b))
    return math.sqrt(np.sum((rec - t) ** 2) / np.sum((t - b) ** 2))


def test_lossy_roundtrip(lossy_models, tmp_path):
    base_path, target_path, base, target = lossy_models
    single = tmp_path / "single.difftensors"
    multi = tmp_path / "multi.difftensors"
    stats = create_diff(base_path, target_path, single, threads=1, lossy=0.25)
    create_diff(base_path, target_path, multi, threads=4, lossy=0.25)
    assert single.read_bytes() == multi.read_bytes()

    assert stats.quant == len(QUANT)
    assert stats.same == 1
    assert stats.sub == 4  # small, 1-D, BF16, non-finite
    assert stats.raw == 0
    assert 0 < stats.delta_error <= 0.1
    assert 0 < stats.weight_error < stats.delta_error
    assert stats.worst_name in QUANT
    assert stats.target_size == target_path.stat().st_size

    with DiffFile(single) as d:
        assert d.lossy == {
            "scheme": "uniform",
            "s": 0.25,
            "ref": "delta",
            "source_sha256": sha(target_path),
        }
        assert d.target_sha256 != sha(target_path)
        modes = {name: e.mode for name, e in d.entries.items()}
        assert {n for n, m in modes.items() if m == "quant"} == set(QUANT)
        for name in QUANT:
            e = d.entries[name]
            assert float(np.float32(e.step)) == e.step
            assert e.parent_sha256 == e.base_sha256
            assert e.qbits == (16 if name == "f32.outlier" else 8)

    # The original target must not be cached under the reconstruction's identity.
    assert HashCache().get(target_path) is None

    out1 = apply_diff(single, tmp_path / "r1.safetensors", base=base_path)
    out2 = apply_diff(multi, tmp_path / "r2.safetensors", base=base_path, threads=4)
    assert out1.read_bytes() == out2.read_bytes()
    assert out1.stat().st_size == target_path.stat().st_size

    restored = read_all(out1)
    assert restored.keys() == target.keys()
    for name, (dtype, arr) in target.items():
        rdtype, data = restored[name]
        assert rdtype == dtype
        if name in QUANT:
            rec = np.frombuffer(data, arr.dtype).reshape(arr.shape)
            assert delta_error(rec, arr, base[name][1]) <= 0.1
        else:
            assert data == arr.tobytes(), name


def test_lossy_weight_ref_can_revert_to_same(lossy_models, tmp_path):
    base_path, target_path, base, _ = lossy_models
    diff = tmp_path / "w.difftensors"
    # A step much larger than the delta: every q is 0 and the parent is reused.
    stats = create_diff(base_path, target_path, diff, lossy=100.0, lossy_ref="weight")
    assert stats.quant == 0
    assert stats.same == 1 + len(QUANT)
    assert stats.delta_error == pytest.approx(1.0, rel=1e-3)
    with DiffFile(diff) as d:
        assert d.lossy["ref"] == "weight"
        for name in QUANT:
            assert d.entries[name].mode == "same"
    out = apply_diff(diff, tmp_path / "r.safetensors", base=base_path)
    restored = read_all(out)
    for name in QUANT:
        assert restored[name][1] == base[name][1].tobytes()


def test_lossless_child_of_lossy_parent(lossy_models, tmp_path):
    base_path, target_path, _, _ = lossy_models
    d = base_path.parent
    lossy_diff = target_path.with_suffix(".difftensors")
    create_diff(base_path, target_path, lossy=0.25)
    restored = apply_diff(lossy_diff, d / "restored.safetensors")

    # A child fine-tuned from the lossy reconstruction: one tensor changed.
    child = {}
    with SafetensorsFile(restored) as f:
        for t in f.tensors_by_offset():
            child[t.name] = (t.dtype, _as_array(f.read(t), t))
    arr = child["f32.big"][1].view(np.float32)
    noise = np.random.default_rng(2).standard_normal(arr.shape).astype(np.float32) * 1e-3
    child["f32.big"] = ("F32", arr + noise)
    child_path = d / "child.safetensors"
    write_safetensors(child_path, child)
    child_ref = child_path.read_bytes()

    child_diff = d / "child.difftensors"
    stats = create_diff(lossy_diff, child_path, child_diff, lossy=None)
    assert stats.sub == 1 and stats.raw == 0 and stats.quant == 0
    second = d / "child2.difftensors"
    create_diff(restored, child_path, second, lossy=None)

    target_path.unlink()
    child_path.unlink()
    restored.unlink()

    assert [link.path for link in resolve_chain(child_diff)] == [
        base_path,
        lossy_diff,
        child_diff,
    ]
    # The parent recorded as restored.safetensors is found as the lossy diff by sha256.
    chain = resolve_chain(second)
    assert [link.path for link in chain] == [base_path, lossy_diff, second]
    assert chain[1].match == "sha256"
    for diff in (child_diff, second):
        out = apply_diff(diff, tmp_path / f"{diff.stem}.safetensors")
        assert out.read_bytes() == child_ref


def _as_array(data, info):
    # Keep the exact bytes, with a shape matching the header.
    dtype = {2: np.uint16, 4: np.uint32}[info.itemsize]
    return np.frombuffer(data, dtype).reshape(info.shape)


def test_cli_lossy(lossy_models, tmp_path, capsys):
    base_path, target_path, _, _ = lossy_models
    diff_path = tmp_path / "x.difftensors"
    out_path = tmp_path / "restored.safetensors"
    main(["diff", str(base_path), str(target_path), "-o", str(diff_path), "--lossy", "0.25"])
    main(["apply", str(diff_path), "-o", str(out_path), "-b", str(base_path)])
    output = capsys.readouterr().out
    assert f"{len(QUANT)} quant" in output
    assert "delta error" in output
    assert "worst tensor" in output
    assert "sha256 verified" in output
    with DiffFile(diff_path) as d:
        assert d.lossy["s"] == 0.25 and d.lossy["ref"] == "delta"

    main(
        [
            "diff",
            str(base_path),
            str(target_path),
            "-o",
            str(diff_path),
            "--lossy",
            "0.5",
            "--lossy-ref",
            "weight",
        ]
    )
    with DiffFile(diff_path) as d:
        assert d.lossy["ref"] == "weight"

    # Lossy with the default step scale unless --lossless is given.
    main(["diff", str(base_path), str(target_path), "-o", str(diff_path)])
    with DiffFile(diff_path) as d:
        assert d.lossy["s"] == DEFAULT_LOSSY
    main(["diff", str(base_path), str(target_path), "-o", str(diff_path), "--lossless"])
    with DiffFile(diff_path) as d:
        assert d.lossy is None
    with pytest.raises(SystemExit):
        main(["diff", str(base_path), str(target_path), "--lossy", "0.5", "--lossless"])


def test_lossy_rejects_bad_arguments(lossy_models, tmp_path):
    base_path, target_path, _, _ = lossy_models
    with pytest.raises(ValueError):
        create_diff(base_path, target_path, tmp_path / "a.difftensors", lossy=0.0)
    with pytest.raises(ValueError):
        create_diff(
            base_path, target_path, tmp_path / "a.difftensors", lossy=0.25, lossy_ref="bogus"
        )
