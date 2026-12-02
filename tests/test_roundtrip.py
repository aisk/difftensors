import hashlib
import shutil

import numpy as np
import pytest
from conftest import write_safetensors

from difftensors import (
    ParentMismatchError,
    ParentNotFoundError,
    apply_diff,
    create_diff,
    load_file,
    main,
    resolve_chain,
    safe_open,
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_roundtrip_finds_parent_by_name(models, tmp_path):
    base_path, target_path, _, _ = models
    diff_path = target_path.with_suffix(".difftensors")

    stats = create_diff(base_path, target_path, lossy=None)
    assert stats.same == 1
    assert stats.sub == 3
    assert sorted(stats.raw_names) == ["dtype_changed", "empty", "new"]

    out = apply_diff(diff_path, tmp_path / "restored.safetensors")
    assert sha(out) == sha(target_path)
    chain = resolve_chain(diff_path)
    assert [link.path for link in chain] == [base_path, diff_path]
    assert [link.match for link in chain] == ["sha256", None]


def test_parent_renamed_found_by_sha256(models, tmp_path):
    base_path, target_path, _, _ = models
    diff_path = target_path.with_suffix(".difftensors")
    create_diff(base_path, target_path, lossy=None)
    renamed = base_path.with_name("renamed.safetensors")
    base_path.rename(renamed)

    chain = resolve_chain(diff_path)
    assert chain[0].path == renamed
    assert chain[0].match == "sha256"
    out = apply_diff(diff_path, tmp_path / "restored.safetensors")
    assert sha(out) == sha(target_path)


def test_parent_resaved_found_by_tensors(models, tmp_path):
    base_path, target_path, base, _ = models
    diff_path = target_path.with_suffix(".difftensors")
    create_diff(base_path, target_path, lossy=None)

    # Same tensor data, but different metadata, order and an unused tensor dropped.
    resaved = dict(reversed(base.items()))
    del resaved["removed"]
    write_safetensors(base_path, resaved, metadata={"converted": "yes"})

    chain = resolve_chain(diff_path)
    assert chain[0].match == "tensors"
    out = apply_diff(diff_path, tmp_path / "restored.safetensors")
    assert sha(out) == sha(target_path)


def test_parent_in_search_path(models, tmp_path, monkeypatch):
    base_path, target_path, _, _ = models
    diff_path = target_path.with_suffix(".difftensors")
    create_diff(base_path, target_path, lossy=None)
    elsewhere = tmp_path / "elsewhere" / "nested"
    elsewhere.mkdir(parents=True)
    shutil.move(base_path, elsewhere / "other_name.safetensors")

    with pytest.raises(ParentNotFoundError):
        resolve_chain(diff_path)
    assert resolve_chain(diff_path, search_paths=[tmp_path / "elsewhere"])[0].match == "sha256"
    monkeypatch.setenv("DIFFTENSORS_PATH", str(tmp_path / "elsewhere"))
    assert resolve_chain(diff_path)[0].path == elsewhere / "other_name.safetensors"


def test_wrong_parent(models, tmp_path):
    base_path, target_path, base, _ = models
    diff_path = target_path.with_suffix(".difftensors")
    create_diff(base_path, target_path, lossy=None)

    changed = dict(base)
    w1 = base["unet.w1"][1].copy()
    w1[0, 0] += 1
    changed["unet.w1"] = ("F16", w1)
    write_safetensors(base_path, changed)
    target_path.unlink()  # the target itself must not be mistaken for the parent

    with pytest.raises(ParentNotFoundError):
        apply_diff(diff_path, tmp_path / "restored.safetensors")
    with pytest.raises(ParentMismatchError):
        apply_diff(diff_path, tmp_path / "restored.safetensors", base=base_path)
    assert not (tmp_path / "restored.safetensors").exists()


def test_multi_level_chain(models, tmp_path):
    base_path, target_path, _, target = models
    d = base_path.parent
    a_diff = target_path.with_suffix(".difftensors")
    create_diff(base_path, target_path, lossy=None)

    # Second level: diff against the first diff, not against a safetensors file.
    child = dict(target)
    child["unet.w2"] = ("F32", target["unet.w2"][1] * np.float32(1.5))
    child_path = d / "child.safetensors"
    write_safetensors(child_path, child)
    child_diff = d / "child.difftensors"
    stats = create_diff(a_diff, child_path, lossy=None)
    assert stats.sub == 1 and stats.raw == 0

    # Keep only the root base and the two diffs.
    child_ref = child_path.read_bytes()
    target_path.unlink()
    child_path.unlink()

    chain = resolve_chain(child_diff)
    assert [link.path for link in chain] == [base_path, a_diff, child_diff]

    out = apply_diff(child_diff, tmp_path / "child_restored.safetensors")
    assert out.read_bytes() == child_ref

    with safe_open(child_diff, framework="np") as f:
        assert f.keys() == sorted(child)
        np.testing.assert_array_equal(f.get_tensor("unet.w2"), child["unet.w2"][1])
        np.testing.assert_array_equal(f.get_tensor("vae.w"), child["vae.w"][1])
        with pytest.raises(TypeError):
            f.get_tensor("unet.bf")  # bf16 needs torch


def test_load_file_torch(models):
    torch = pytest.importorskip("torch")
    base_path, target_path, _, target = models
    diff_path = target_path.with_suffix(".difftensors")
    create_diff(base_path, target_path, lossy=None)

    sd = load_file(diff_path)
    ref = load_file(target_path)  # plain safetensors passes through
    assert sd.keys() == ref.keys() == target.keys()
    for name, (_, arr) in target.items():
        a, b = sd[name], ref[name]
        assert a.dtype == b.dtype
        assert torch.equal(a.flatten().view(torch.uint8), b.flatten().view(torch.uint8))  # NaN-safe
        assert tuple(sd[name].shape) == arr.shape
    assert sd["unet.bf"].dtype == torch.bfloat16
    np.testing.assert_array_equal(
        sd["unet.bf"].view(torch.int16).numpy().view(np.uint16), target["unet.bf"][1]
    )
    with safe_open(diff_path) as f:
        assert f.metadata() == {"name": "finetune ✓"}


def test_corrupted_chunk_detected(models, tmp_path):
    base_path, target_path, _, _ = models
    diff_path = target_path.with_suffix(".difftensors")
    create_diff(base_path, target_path, lossy=None)
    with safe_open(diff_path, framework="np") as f:
        entry = f._node.diff.entries["unet.w1"]
    data = bytearray(diff_path.read_bytes())
    data[entry.offset + entry.length // 2] ^= 0xFF
    diff_path.write_bytes(bytes(data))

    with pytest.raises(Exception):
        apply_diff(diff_path, tmp_path / "restored.safetensors")
    with safe_open(diff_path, framework="np") as f, pytest.raises(Exception) as exc:
        f.get_tensor("unet.w1")
    assert exc.type is not KeyError


def test_cli(models, tmp_path, capsys):
    base_path, target_path, _, _ = models
    diff_path = tmp_path / "x.difftensors"
    out_path = tmp_path / "restored.safetensors"
    main(["diff", str(base_path), str(target_path), "-o", str(diff_path), "--lossless"])
    main(["chain", str(diff_path), "-s", str(base_path.parent)])
    main(["apply", str(diff_path), "-o", str(out_path), "-b", str(base_path)])
    assert sha(out_path) == sha(target_path)
    output = capsys.readouterr().out
    assert "matched by sha256" in output
    assert "sha256 verified" in output


@pytest.mark.parametrize("threads", [1, 4])
def test_threads_give_identical_output(models, tmp_path, threads):
    base_path, target_path, _, _ = models
    single = tmp_path / "single.difftensors"
    multi = tmp_path / f"multi{threads}.difftensors"
    create_diff(base_path, target_path, single, threads=1, lossy=None)
    create_diff(base_path, target_path, multi, threads=threads, lossy=None)
    assert single.read_bytes() == multi.read_bytes()
    out = apply_diff(multi, tmp_path / "restored.safetensors", base=base_path, threads=threads)
    assert sha(out) == sha(target_path)


@pytest.mark.parametrize("itemsize", [1, 2, 4, 8])
def test_delta_zigzag_wraps_around(itemsize):
    from difftensors.format import _UINT, delta_decode, delta_encode

    u = _UINT[itemsize]
    top = np.iinfo(u).max
    a = np.array([0, 1, top, top // 2 + 1, 5, 0, top, 7], u)
    b = np.array([1, top, 0, top // 2, 5, top, 0, 9], u)
    payload = delta_encode(a.tobytes(), b.tobytes(), itemsize)
    assert delta_decode(payload, b.tobytes(), itemsize) == a.tobytes()
    # a - b as signed: -1, 2, -1, 1, 0, 1, -1, -2 -> zigzag 1, 4, 1, 2, 0, 2, 1, 3
    np.testing.assert_array_equal(np.frombuffer(payload, u), [1, 4, 1, 2, 0, 2, 1, 3])

    # Random data, including odd lengths that fall back to bytes.
    rng = np.random.default_rng(itemsize)
    for n in (64 * itemsize, 64 * itemsize + 1):
        x = rng.integers(0, 256, n, dtype=np.uint8).tobytes()
        y = rng.integers(0, 256, n, dtype=np.uint8).tobytes()
        assert delta_decode(delta_encode(x, y, itemsize), y, itemsize) == x


def test_zigzag_extremes():
    from difftensors.format import _INT, unzigzag, zigzag

    for itemsize, i in _INT.items():
        info = np.iinfo(i)
        s = np.array([0, -1, 1, -2, 2, info.min, info.max], i)
        z = zigzag(s)
        assert z.dtype.itemsize == itemsize
        assert list(z[:5]) == [0, 1, 2, 3, 4]
        np.testing.assert_array_equal(unzigzag(z), s)
